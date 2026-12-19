#include "media/video/gpu/linux/cuda_frames.hpp"
#include "media/video/gpu/linux/ffmpeg_frames.hpp"

#include "api/make_ref_counted.h"
#include "libyuv/convert.h"
#include "utils/log.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <string_view>
#include <utility>

namespace driscord::media::detail {
    namespace {
        constexpr std::string_view kStorage = "Driscord CUDA NV12";

        uint64_t next_pool_revision() {
            static std::atomic<uint64_t> revision{0};
            return revision.fetch_add(1, std::memory_order_relaxed) + 1;
        }

        PixelRect nv12_crop(const PixelRect& source, int width, int height) {
            const int x = std::clamp(source.x & ~1, 0, width - 2);
            const int y = std::clamp(source.y & ~1, 0, height - 2);
            return {x, y, std::clamp(source.width, 1, width - x), std::clamp(source.height, 1, height - y)};
        }

        bool download(const CudaFunctions& cu,
                      CUdeviceptr source,
                      size_t source_pitch,
                      uint8_t* target,
                      int target_stride,
                      size_t width_bytes,
                      size_t rows) {
            CUDA_MEMCPY2D copy{};
            copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
            copy.srcDevice = source;
            copy.srcPitch = source_pitch;
            copy.dstMemoryType = CU_MEMORYTYPE_HOST;
            copy.dstHost = target;
            copy.dstPitch = static_cast<size_t>(target_stride);
            copy.WidthInBytes = width_bytes;
            copy.Height = rows;
            return cu.cuMemcpy2D(&copy) == CUDA_SUCCESS;
        }
    } // namespace

    CudaNv12Pool::CudaNv12Pool(std::shared_ptr<const CudaDriver> driver, int ordinal, int width, int height)
        : driver_(std::move(driver))
        , ordinal_(ordinal)
        , width_(width)
        , height_(height)
        , revision_(next_pool_revision()) {}

    std::expected<std::shared_ptr<CudaNv12Pool>, std::string>
    CudaNv12Pool::create(std::shared_ptr<const CudaDriver> driver, int ordinal, int width, int height, size_t slots) {
        if (!driver || !driver->cu || width < 2 || height < 2 || width % 2 || height % 2 || slots == 0)
            return std::unexpected("invalid CUDA NV12 pool");
        std::shared_ptr<CudaNv12Pool> pool(new CudaNv12Pool(std::move(driver), ordinal, width, height));
        const auto& cu = *pool->driver_->cu;
        CUcontext context{};
        if (cu.cuDeviceGet(&pool->device_, ordinal) != CUDA_SUCCESS ||
            !retain_primary_context(cu, pool->device_, context))
            return std::unexpected("CUDA primary context unavailable");
        pool->context_ = context;
        CudaContextScope scope(cu, context);
        if (!scope.pushed())
            return std::unexpected("CUDA primary context cannot be made current");
        pool->slots_.reserve(slots);
        for (size_t index = 0; index < slots; ++index) {
            CudaNv12Slot slot{
                .index = index,
            };
            if (cu.cuMemAllocPitch(&slot.nv12,
                                   &slot.pitch,
                                   static_cast<size_t>(width),
                                   static_cast<size_t>(height) * 3 / 2,
                                   16) != CUDA_SUCCESS)
                return std::unexpected("CUDA NV12 slot allocation failed");
            pool->slots_.push_back(slot);
            ++pool->metrics_.allocations;
            ++pool->metrics_.live_buffers;
            pool->metrics_.live_bytes_estimate += slot.pitch * static_cast<size_t>(height) * 3 / 2;
            pool->metrics_.peak_buffers = pool->metrics_.live_buffers;
            pool->metrics_.peak_bytes_estimate = pool->metrics_.live_bytes_estimate;
        }
        pool->busy_ = std::make_unique<bool[]>(slots);
        LOG_INFO() << "CUDA frame pool opened pool_id=" << pool->revision_ << " width=" << width << " height=" << height
                   << " live_buffers=" << pool->metrics_.live_buffers
                   << " live_bytes_estimate=" << pool->metrics_.live_bytes_estimate;
        return pool;
    }

    CudaNv12Pool::~CudaNv12Pool() {
        if (!context_)
            return;
        const auto& cu = *driver_->cu;
        {
            CudaContextScope scope(cu, context_);
            if (scope.pushed()) {
                for (const auto& slot : slots_) {
                    if (cu.cuMemFree(slot.nv12) == CUDA_SUCCESS) {
                        --metrics_.live_buffers;
                        metrics_.live_bytes_estimate -= slot.pitch * static_cast<size_t>(height_) * 3 / 2;
                    }
                }
            }
        }
        cu.cuDevicePrimaryCtxRelease(device_);
        log_metrics(true);
    }

    CudaNv12Pool::Metrics CudaNv12Pool::metrics() {
        std::scoped_lock lock(mutex_);
        return metrics_;
    }

    void CudaNv12Pool::log_metrics(bool final) {
        const auto now = utils::MetricsClock::now();
        Metrics snapshot;
        utils::MetricsClock::time_point reported;
        {
            std::scoped_lock lock(mutex_);
            if (!final && now - metrics_reported_ < std::chrono::seconds(10))
                return;
            snapshot = metrics_;
            reported = metrics_reported_;
            metrics_reported_ = now;
        }
        LOG_INFO() << "CUDA frame pool summary pool_id=" << revision_ << " final=" << final << " sample_interval_ms="
                   << std::chrono::duration_cast<std::chrono::milliseconds>(now - reported).count()
                   << " allocations=" << snapshot.allocations << " live_buffers=" << snapshot.live_buffers
                   << " live_bytes_estimate=" << snapshot.live_bytes_estimate
                   << " peak_buffers=" << snapshot.peak_buffers
                   << " peak_bytes_estimate=" << snapshot.peak_bytes_estimate
                   << " occupied_slots=" << snapshot.occupied_slots
                   << " peak_occupied_slots=" << snapshot.peak_occupied_slots
                   << " no_free_slot=" << snapshot.no_free_slot;
    }

    std::shared_ptr<const CudaNv12Slot> CudaNv12Pool::acquire() {
        std::unique_lock lock(mutex_);
        const auto index = next_free_slot(std::span<const bool>(busy_.get(), slots_.size()), cursor_);
        if (!index) {
            ++metrics_.no_free_slot;
            lock.unlock();
            log_metrics();
            return nullptr;
        }
        busy_[*index] = true;
        ++metrics_.occupied_slots;
        metrics_.peak_occupied_slots = std::max(metrics_.peak_occupied_slots, metrics_.occupied_slots);
        cursor_ = (*index + 1) % slots_.size();
        lock.unlock();
        log_metrics();
        return {&slots_[*index], [pool = shared_from_this(), index = *index](const CudaNv12Slot*) {
                    {
                        std::scoped_lock lock(pool->mutex_);
                        pool->busy_[index] = false;
                        --pool->metrics_.occupied_slots;
                    }
                    pool->log_metrics();
                }};
    }

    const CudaDriver& CudaNv12Pool::driver() const { return *driver_; }

    CUcontext CudaNv12Pool::context() const { return context_; }

    int CudaNv12Pool::ordinal() const { return ordinal_; }

    int CudaNv12Pool::width() const { return width_; }

    int CudaNv12Pool::height() const { return height_; }

    uint64_t CudaNv12Pool::revision() const { return revision_; }

    webrtc::scoped_refptr<webrtc::NV12BufferInterface> CudaNv12Pool::read_nv12(const CudaNv12Slot& slot,
                                                                               const TextureView& view) {
        const auto [x, y, width, height] = nv12_crop(view.source, width_, height_);
        if (view.width <= 0 || view.height <= 0)
            return nullptr;
        std::scoped_lock lock(readback_mutex_);
        auto downloaded = downloads_.CreateNV12Buffer(width, height);
        if (!downloaded)
            return nullptr;
        const auto& cu = *driver_->cu;
        {
            CudaContextScope scope(cu, context_);
            const size_t chroma_bytes = static_cast<size_t>((width + 1) / 2) * 2;
            const CUdeviceptr luma = slot.nv12 + static_cast<size_t>(y) * slot.pitch + static_cast<size_t>(x);
            const CUdeviceptr chroma = slot.nv12 + slot.pitch * static_cast<size_t>(height_) +
                                       static_cast<size_t>(y / 2) * slot.pitch + static_cast<size_t>(x);
            // Full-height even crops keep Y and UV consecutive in both pitched buffers.
            const bool joined = height == height_ && width % 2 == 0 &&
                                downloaded->StrideY() == downloaded->StrideUV() &&
                                downloaded->MutableDataUV() ==
                                    downloaded->MutableDataY() + static_cast<size_t>(height) * downloaded->StrideY();
            const auto uv_rows = static_cast<size_t>((height + 1) / 2);
            if (!scope.pushed() ||
                !download(cu,
                          luma,
                          slot.pitch,
                          downloaded->MutableDataY(),
                          downloaded->StrideY(),
                          static_cast<size_t>(width),
                          static_cast<size_t>(height) + (joined ? uv_rows : 0)) ||
                (!joined && !download(cu,
                                      chroma,
                                      slot.pitch,
                                      downloaded->MutableDataUV(),
                                      downloaded->StrideUV(),
                                      chroma_bytes,
                                      uv_rows))) {
                LOG_WARNING() << "CUDA readback: NV12 download failed";
                return nullptr;
            }
        }
        if (view.width == width && view.height == height)
            return downloaded;
        auto scaled = scaled_.CreateNV12Buffer(view.width, view.height);
        if (!scaled)
            return nullptr;
        scaled->CropAndScaleFrom(*downloaded, 0, 0, width, height);
        return scaled;
    }

    webrtc::scoped_refptr<webrtc::I420BufferInterface> CudaNv12Pool::to_i420(const webrtc::NV12BufferInterface& nv12) {
        std::scoped_lock lock(readback_mutex_);
        auto i420 = i420_.CreateI420Buffer(nv12.width(), nv12.height());
        if (!i420 || libyuv::NV12ToI420(nv12.DataY(),
                                        nv12.StrideY(),
                                        nv12.DataUV(),
                                        nv12.StrideUV(),
                                        i420->MutableDataY(),
                                        i420->StrideY(),
                                        i420->MutableDataU(),
                                        i420->StrideU(),
                                        i420->MutableDataV(),
                                        i420->StrideV(),
                                        nv12.width(),
                                        nv12.height()) != 0)
            return nullptr;
        return i420;
    }

    CudaFrameBuffer::CudaFrameBuffer(std::shared_ptr<CudaNv12Pool> pool,
                                     std::shared_ptr<const CudaNv12Slot> slot,
                                     TextureView view)
        : pool_(std::move(pool))
        , slot_(std::move(slot))
        , view_(view) {}

    const CudaFrameBuffer* CudaFrameBuffer::from(const webrtc::VideoFrameBuffer& buffer) {
        return buffer.type() == Type::kNative && buffer.storage_representation() == kStorage
                   ? static_cast<const CudaFrameBuffer*>(&buffer)
                   : nullptr;
    }

    webrtc::VideoFrameBuffer::Type CudaFrameBuffer::type() const { return Type::kNative; }

    int CudaFrameBuffer::width() const { return view_.width; }

    int CudaFrameBuffer::height() const { return view_.height; }

    std::string CudaFrameBuffer::storage_representation() const { return std::string(kStorage); }

    const std::shared_ptr<CudaNv12Pool>& CudaFrameBuffer::pool() const { return pool_; }

    const CudaNv12Slot& CudaFrameBuffer::slot() const { return *slot_; }

    const TextureView& CudaFrameBuffer::view() const { return view_; }

    bool CudaFrameBuffer::whole() const {
        return view_ == TextureView{{0, 0, pool_->width(), pool_->height()}, pool_->width(), pool_->height()};
    }

    GpuVideoFrameView CudaFrameBuffer::gpu_view(int64_t timestamp_us) const {
        const auto crop = nv12_crop(view_.source, pool_->width(), pool_->height());
        const size_t pitch = slot_->pitch;
        const CUdeviceptr luma = slot_->nv12 + static_cast<size_t>(crop.y) * pitch + static_cast<size_t>(crop.x);
        const CUdeviceptr chroma = slot_->nv12 + pitch * static_cast<size_t>(pool_->height()) +
                                   static_cast<size_t>(crop.y / 2) * pitch + static_cast<size_t>(crop.x);
        return {
            .frame = std::make_shared<CudaFrame>(pool_->driver_,
                                                 pool_->context(),
                                                 std::array<CudaPlane, 2>{{{luma, pitch}, {chroma, pitch}}},
                                                 slot_,
                                                 pool_->gpu_view_readback_),
            .width = crop.width,
            .height = crop.height,
            .encoded_width = crop.width,
            .encoded_height = crop.height,
            .timestamp_us = timestamp_us,
            .color = VideoColor::Bt709Limited,
        };
    }

    webrtc::scoped_refptr<webrtc::NV12BufferInterface> CudaFrameBuffer::mapped_nv12() {
        std::call_once(nv12_once_, [this] { nv12_ = pool_->read_nv12(*slot_, view_); });
        return nv12_;
    }

    webrtc::scoped_refptr<webrtc::I420BufferInterface> CudaFrameBuffer::ToI420() {
        std::call_once(i420_once_, [this] {
            if (auto nv12 = mapped_nv12())
                i420_ = pool_->to_i420(*nv12);
        });
        return i420_;
    }

    webrtc::scoped_refptr<webrtc::VideoFrameBuffer> CudaFrameBuffer::GetMappedFrameBuffer(std::span<Type> types) {
        const auto accepts = [types](Type type) { return std::ranges::find(types, type) != types.end(); };
        if (accepts(Type::kNV12)) {
            if (auto nv12 = mapped_nv12())
                return nv12;
        }
        if (accepts(Type::kI420))
            return ToI420();
        return nullptr;
    }

    webrtc::scoped_refptr<webrtc::VideoFrameBuffer> CudaFrameBuffer::CropAndScale(int offset_x,
                                                                                  int offset_y,
                                                                                  int crop_width,
                                                                                  int crop_height,
                                                                                  int scaled_width,
                                                                                  int scaled_height) {
        const auto next =
            crop_and_scale(view_, {offset_x, offset_y, crop_width, crop_height}, scaled_width, scaled_height);
        if (!next)
            return nullptr;
        return webrtc::make_ref_counted<CudaFrameBuffer>(pool_, slot_, *next);
    }

    std::optional<std::filesystem::path> cuda_render_node(const CudaDriver& driver, int ordinal) {
        CUdevice device{};
        std::array<char, 32> bus{};
        if (!driver.cu || !driver.cu->cuDeviceGetPCIBusId || driver.cu->cuDeviceGet(&device, ordinal) != CUDA_SUCCESS ||
            driver.cu->cuDeviceGetPCIBusId(bus.data(), static_cast<int>(bus.size()), device) != CUDA_SUCCESS)
            return std::nullopt;
        return render_node_of_pci(bus.data());
    }

} // namespace driscord::media::detail
