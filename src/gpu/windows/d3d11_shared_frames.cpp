#include "media/video/gpu/windows/d3d11_shared_frames.hpp"

#include "media/media_config.hpp"
#include "media/video/codecs/ffmpeg_decoder.hpp"
#include "media/video/codecs/hardware_encoding.hpp"
#include "media/video/gpu/frame_reader.hpp"
#include "media/video/gpu/readback_buffers.hpp"
#include "media/video/gpu/windows/d3d11_device.hpp"
#include "media/video/gpu/windows/d3d11_frame_buffer.hpp"
#include "utils/log.hpp"
#include "utils/metrics.hpp"

extern "C" {
#include <libavutil/hwcontext_d3d11va.h>
}

#include <d3d11_4.h>
#include <dxgi1_2.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace driscord::media::detail {
    using Microsoft::WRL::ComPtr;

    namespace {
        constexpr GUID kAv1Profile0{0xb8be4ccb, 0xcf53, 0x46ba, {0x8d, 0x59, 0xd6, 0xb8, 0xa6, 0xda, 0x5d, 0x2a}};
        constexpr GUID kH264NoFilmGrain{0x1b81be68, 0xa0c7, 0x11d3, {0xb9, 0x84, 0x00, 0xc0, 0x4f, 0x2e, 0x73, 0xc5}};
        constexpr GUID kH264FilmGrain{0x1b81be69, 0xa0c7, 0x11d3, {0xb9, 0x84, 0x00, 0xc0, 0x4f, 0x2e, 0x73, 0xc5}};
        constexpr UINT kSharedMisc = D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE;

        using TraceClock = utils::MetricsClock;

        bool screen_trace_enabled() {
            wchar_t value[2]{};
            return GetEnvironmentVariableW(L"DRISCORD_SCREEN_TRACE", value, 2) == 1 && value[0] == L'1';
        }

        struct PreviewTrace {
            const bool enabled = screen_trace_enabled();
            TraceClock::time_point reported = enabled ? TraceClock::now() : TraceClock::time_point{};
            uint64_t acquire_misses = 0;
            size_t pending_readers_peak = 0;

            void report(UINT bind) {
                if (!enabled)
                    return;
                const auto now = TraceClock::now();
                if (now - reported < kScreenTraceInterval)
                    return;
                LOG_INFO() << "Screen trace preview thread=" << GetCurrentThreadId() << " bind=" << bind
                           << " window_ms="
                           << std::chrono::duration_cast<std::chrono::milliseconds>(now - reported).count()
                           << " acquire_miss=" << acquire_misses
                           << " reader_fence_pending_peak=" << pending_readers_peak;
                reported = now;
                acquire_misses = 0;
                pending_readers_peak = 0;
            }
        };

        PreviewTrace& preview_trace() {
            thread_local PreviewTrace trace;
            return trace;
        }

        int even(int value) { return (value + 1) & ~1; }

        uint64_t next_reader_id() {
            static std::atomic<uint64_t> id{0};
            return ++id;
        }

        struct ReaderFence {
            explicit ReaderFence(ComPtr<ID3D11Fence> fence)
                : fence(std::move(fence))
                , id(next_reader_id()) {}
            ReaderFence(const ReaderFence&) = delete;
            ReaderFence& operator=(const ReaderFence&) = delete;

            const ComPtr<ID3D11Fence> fence;
            const uint64_t id;
        };

        struct OpenedRead {
            ID3D11Texture2D* texture = nullptr;
            ID3D11Fence* fence = nullptr;
        };

        class D3d11Frame;
    } // namespace

    class D3d11SharedFrames final : public std::enable_shared_from_this<D3d11SharedFrames> {
    public:
        struct Target {
            size_t slot = 0;
            ID3D11Texture2D* texture = nullptr;
        };

        D3d11SharedFrames(ComPtr<ID3D11Device> device,
                          ComPtr<ID3D11DeviceContext4> context,
                          ComPtr<ID3D11Fence> fence,
                          HANDLE fence_handle,
                          UINT bind);
        ~D3d11SharedFrames();
        D3d11SharedFrames(const D3d11SharedFrames&) = delete;
        D3d11SharedFrames& operator=(const D3d11SharedFrames&) = delete;

        [[nodiscard]] static std::shared_ptr<D3d11SharedFrames> create(ComPtr<ID3D11Device> device, UINT bind);
        [[nodiscard]] ID3D11Device& device() const;
        [[nodiscard]] std::recursive_mutex& device_lock();
        [[nodiscard]] int64_t luid() const;
        [[nodiscard]] std::optional<Target> acquire(int width, int height);
        [[nodiscard]] std::shared_ptr<const GpuFrame> publish(const Target& target);
        [[nodiscard]] std::shared_ptr<const GpuFrame> write(ID3D11Texture2D& source, UINT slice, int width, int height);
        void release(size_t slot);
        void log_metrics(bool final = false);
        [[nodiscard]] std::optional<OpenedRead> open(const D3d11Frame& frame,
                                                     ID3D11Device1& device,
                                                     ID3D11Device5& device5,
                                                     const std::shared_ptr<ReaderFence>& reader);
        void mark_read(size_t slot, const std::shared_ptr<ReaderFence>& reader, uint64_t value);
        [[nodiscard]] std::optional<DecodedVideoFrameView> read_back(const D3d11Frame& frame,
                                                                     const GpuVideoFrameView& view);

    private:
        enum class SlotState
        {
            Free,
            Leased
        };
        struct Mark {
            std::shared_ptr<ReaderFence> reader;
            uint64_t id = 0;
            uint64_t value = 0;
        };
        template<class Object>
        struct Opened {
            std::weak_ptr<ReaderFence> reader;
            uint64_t id = 0;
            ComPtr<Object> object;
        };
        struct Slot {
            ComPtr<ID3D11Texture2D> texture;
            HANDLE handle = nullptr;
            int width = 0;
            int height = 0;
            uint64_t written = 0;
            SlotState state = SlotState::Free;
            std::vector<Mark> marks;
            std::vector<Opened<ID3D11Texture2D>> opened;
        };

        [[nodiscard]] std::optional<size_t> find_slot(int width, int height, std::vector<Slot>& retired);
        [[nodiscard]] bool prepare(Slot& slot, int width, int height);
        [[nodiscard]] bool readers_ready(const std::vector<Mark>& marks);

        const uint64_t metrics_id_ = next_reader_id();
        TraceClock::time_point metrics_reported_ = TraceClock::now();
        struct Metrics {
            uint64_t allocations = 0;
            uint64_t no_free_slot = 0;
            size_t live_buffers = 0;
            size_t live_bytes_estimate = 0;
            size_t peak_buffers = 0;
            size_t peak_bytes_estimate = 0;
            size_t occupied_slots = 0;
            size_t peak_occupied_slots = 0;
            size_t slots_waiting_readers = 0;
            size_t peak_slots_waiting_readers = 0;
        } metrics_;

        const ComPtr<ID3D11Device> device_;
        const ComPtr<ID3D11DeviceContext4> context_;
        const ComPtr<ID3D11Fence> fence_;
        const HANDLE fence_handle_;
        const int64_t luid_;
        const UINT bind_;
        std::recursive_mutex device_lock_;
        uint64_t fence_value_ = 0;
        ComPtr<ID3D11Texture2D> staging_;
        ReadbackBuffers readback_;
        int current_width_ = 0;
        int current_height_ = 0;
        std::mutex slots_mutex_;
        std::vector<Slot> slots_;
        std::vector<Opened<ID3D11Fence>> decoded_fences_;
    };

    namespace {
        class D3d11Frame final : public GpuFrame {
        public:
            D3d11Frame(std::shared_ptr<D3d11SharedFrames> owner,
                       size_t index,
                       ComPtr<ID3D11Texture2D> slot_texture,
                       HANDLE shared_handle,
                       uint64_t written);
            ~D3d11Frame() override;
            D3d11Frame(const D3d11Frame&) = delete;
            D3d11Frame& operator=(const D3d11Frame&) = delete;

            [[nodiscard]] std::optional<DecodedVideoFrameView> read_back(const GpuVideoFrameView& view) const override;

            const std::shared_ptr<D3d11SharedFrames> frames;
            const size_t slot;
            const ComPtr<ID3D11Texture2D> texture;
            const HANDLE handle;
            const uint64_t value;
        };

        D3d11Frame::D3d11Frame(std::shared_ptr<D3d11SharedFrames> owner,
                               size_t index,
                               ComPtr<ID3D11Texture2D> slot_texture,
                               HANDLE shared_handle,
                               uint64_t written)
            : GpuFrame(GpuFrameBackend::D3d11)
            , frames(std::move(owner))
            , slot(index)
            , texture(std::move(slot_texture))
            , handle(shared_handle)
            , value(written) {}

        D3d11Frame::~D3d11Frame() { frames->release(slot); }

        std::optional<DecodedVideoFrameView> D3d11Frame::read_back(const GpuVideoFrameView& view) const {
            return frames->read_back(*this, view);
        }

        bool shares_nv12(ID3D11Device& device, UINT bind) {
            ComPtr<ID3D11Device5> device5;
            ComPtr<ID3D11DeviceContext> context;
            device.GetImmediateContext(&context);
            ComPtr<ID3D11DeviceContext4> context4;
            ComPtr<ID3D11Fence> fence;
            if (FAILED(device.QueryInterface(IID_PPV_ARGS(&device5))) || FAILED(context.As(&context4)) ||
                FAILED(device5->CreateFence(0, D3D11_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fence))))
                return false;
            return create_nv12_texture(device, 2, 2, D3D11_USAGE_DEFAULT, bind, 0, kSharedMisc).has_value();
        }

        bool samples_nv12(ID3D11Device& device) {
            auto texture = create_nv12_texture(device, 2, 2, D3D11_USAGE_DEFAULT, D3D11_BIND_SHADER_RESOURCE, 0);
            if (!texture)
                return false;
            D3D11_SHADER_RESOURCE_VIEW_DESC desc{};
            desc.Format = DXGI_FORMAT_R8_UNORM;
            desc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
            desc.Texture2D.MipLevels = 1;
            ComPtr<ID3D11ShaderResourceView> view;
            return SUCCEEDED(device.CreateShaderResourceView(texture->Get(), &desc, &view));
        }

        bool adapter_decodes(ID3D11VideoDevice& video, std::span<const GUID> profiles) {
            const UINT count = video.GetVideoDecoderProfileCount();
            for (UINT index = 0; index < count; ++index) {
                GUID profile{};
                if (FAILED(video.GetVideoDecoderProfile(index, &profile)) ||
                    std::ranges::none_of(profiles, [&](const GUID& wanted) { return IsEqualGUID(wanted, profile); }))
                    continue;
                BOOL nv12 = FALSE;
                if (FAILED(video.CheckVideoDecoderFormat(&profile, DXGI_FORMAT_NV12, &nv12)) || !nv12)
                    continue;
                const D3D11_VIDEO_DECODER_DESC desc{profile, 1920, 1080, DXGI_FORMAT_NV12};
                UINT configs = 0;
                if (SUCCEEDED(video.GetVideoDecoderConfigCount(&desc, &configs)) && configs > 0)
                    return true;
            }
            return false;
        }

    } // namespace

    D3d11SharedFrames::D3d11SharedFrames(ComPtr<ID3D11Device> device,
                                         ComPtr<ID3D11DeviceContext4> context,
                                         ComPtr<ID3D11Fence> fence,
                                         HANDLE fence_handle,
                                         UINT bind)
        : device_(std::move(device))
        , context_(std::move(context))
        , fence_(std::move(fence))
        , fence_handle_(fence_handle)
        , luid_(device_luid(*device_.Get()))
        , bind_(bind) {
        slots_.reserve(kDecodedTextureRing);
    }

    D3d11SharedFrames::~D3d11SharedFrames() {
        for (const auto& slot : slots_) {
            if (slot.handle)
                CloseHandle(slot.handle);
        }
        CloseHandle(fence_handle_);
        slots_.clear();
        metrics_.live_buffers = 0;
        metrics_.live_bytes_estimate = 0;
        metrics_.slots_waiting_readers = 0;
        log_metrics(true);
    }

    void D3d11SharedFrames::log_metrics(bool final) {
        const auto now = TraceClock::now();
        Metrics snapshot;
        TraceClock::time_point reported;
        {
            std::scoped_lock lock(slots_mutex_);
            if (!final && now - metrics_reported_ < std::chrono::seconds(10))
                return;
            snapshot = metrics_;
            reported = metrics_reported_;
            metrics_reported_ = now;
        }
        LOG_INFO() << "D3D11 frame pool summary pool_id=" << metrics_id_ << " bind=" << bind_ << " final=" << final
                   << " sample_interval_ms="
                   << std::chrono::duration_cast<std::chrono::milliseconds>(now - reported).count()
                   << " allocations=" << snapshot.allocations << " live_buffers=" << snapshot.live_buffers
                   << " live_bytes_estimate=" << snapshot.live_bytes_estimate
                   << " peak_buffers=" << snapshot.peak_buffers
                   << " peak_bytes_estimate=" << snapshot.peak_bytes_estimate
                   << " leased_slots=" << snapshot.occupied_slots
                   << " peak_leased_slots=" << snapshot.peak_occupied_slots
                   << " slots_waiting_readers_last_scan=" << snapshot.slots_waiting_readers
                   << " peak_slots_waiting_readers=" << snapshot.peak_slots_waiting_readers
                   << " no_free_slot=" << snapshot.no_free_slot;
    }

    std::shared_ptr<D3d11SharedFrames> D3d11SharedFrames::create(ComPtr<ID3D11Device> device, UINT bind) {
        if (!device || !shares_nv12(*device.Get(), bind))
            return nullptr;
        ComPtr<ID3D11Device5> device5;
        ComPtr<ID3D11DeviceContext> context;
        device->GetImmediateContext(&context);
        ComPtr<ID3D11DeviceContext4> context4;
        ComPtr<ID3D11Fence> fence;
        HANDLE handle = nullptr;
        if (FAILED(device.As(&device5)) || FAILED(context.As(&context4)) ||
            FAILED(device5->CreateFence(0, D3D11_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fence))) ||
            FAILED(fence->CreateSharedHandle(nullptr, GENERIC_ALL, nullptr, &handle)))
            return nullptr;
        return std::make_shared<D3d11SharedFrames>(std::move(device),
                                                   std::move(context4),
                                                   std::move(fence),
                                                   handle,
                                                   bind);
    }

    ID3D11Device& D3d11SharedFrames::device() const { return *device_.Get(); }

    std::recursive_mutex& D3d11SharedFrames::device_lock() { return device_lock_; }

    int64_t D3d11SharedFrames::luid() const { return luid_; }

    std::optional<size_t> D3d11SharedFrames::find_slot(int width, int height, std::vector<Slot>& retired) {
        std::optional<size_t> same;
        std::optional<size_t> other;
        size_t waiting_readers = 0;
        for (size_t index = 0; index < slots_.size(); ++index) {
            auto& slot = slots_[index];
            if (slot.state != SlotState::Free)
                continue;
            if (!readers_ready(slot.marks)) {
                ++waiting_readers;
                continue;
            }
            if (bind_ == D3D11_BIND_SHADER_RESOURCE && slot.texture && (slot.width != width || slot.height != height)) {
                if (retired.empty())
                    retired.reserve(slots_.size());
                retired.push_back(std::exchange(slot, {}));
                const auto& obsolete = retired.back();
                --metrics_.live_buffers;
                metrics_.live_bytes_estimate -= static_cast<size_t>(obsolete.width) * obsolete.height * 3 / 2;
            }
            auto& best = slot.texture && slot.width == width && slot.height == height ? same : other;
            if (!best || slot.written < slots_[*best].written)
                best = index;
        }
        metrics_.slots_waiting_readers = waiting_readers;
        metrics_.peak_slots_waiting_readers = std::max(metrics_.peak_slots_waiting_readers, waiting_readers);
        if (same || other)
            return same ? same : other;
        if (slots_.size() < kDecodedTextureRing) {
            slots_.emplace_back();
            return slots_.size() - 1;
        }
        return std::nullopt;
    }

    bool D3d11SharedFrames::prepare(Slot& slot, int width, int height) {
        if (slot.texture && slot.width == width && slot.height == height)
            return true;
        if (slot.handle)
            CloseHandle(std::exchange(slot.handle, nullptr));
        {
            std::scoped_lock lock(slots_mutex_);
            if (slot.texture) {
                --metrics_.live_buffers;
                metrics_.live_bytes_estimate -= static_cast<size_t>(slot.width) * slot.height * 3 / 2;
            }
        }
        slot.texture.Reset();
        slot.opened.clear();
        slot.width = 0;
        slot.height = 0;
        auto texture = create_nv12_texture(*device_.Get(), width, height, D3D11_USAGE_DEFAULT, bind_, 0, kSharedMisc);
        ComPtr<IDXGIResource1> resource;
        HANDLE handle = nullptr;
        if (!texture || FAILED(texture->As(&resource)) ||
            FAILED(resource->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ, nullptr, &handle)))
            return false;
        slot.texture = std::move(*texture);
        slot.handle = handle;
        slot.width = width;
        slot.height = height;
        {
            std::scoped_lock lock(slots_mutex_);
            ++metrics_.allocations;
            ++metrics_.live_buffers;
            metrics_.live_bytes_estimate += static_cast<size_t>(width) * height * 3 / 2;
            metrics_.peak_buffers = std::max(metrics_.peak_buffers, metrics_.live_buffers);
            metrics_.peak_bytes_estimate = std::max(metrics_.peak_bytes_estimate, metrics_.live_bytes_estimate);
        }
        return true;
    }

    bool D3d11SharedFrames::readers_ready(const std::vector<Mark>& marks) {
        auto& trace = preview_trace();
        size_t pending = 0;
        for (const auto& mark : marks) {
            const auto completed = mark.reader && mark.reader->fence ? mark.reader->fence->GetCompletedValue()
                                                                     : std::numeric_limits<uint64_t>::max();
            if (completed == std::numeric_limits<uint64_t>::max() || completed < mark.value)
                ++pending;
        }
        if (trace.enabled) {
            trace.pending_readers_peak = std::max(trace.pending_readers_peak, pending);
        }
        return pending == 0;
    }

    std::optional<D3d11SharedFrames::Target> D3d11SharedFrames::acquire(int width, int height) {
        auto& trace = preview_trace();
        const int texture_width = even(width);
        const int texture_height = even(height);
        size_t index = 0;
        std::vector<Mark> marks;
        std::vector<Opened<ID3D11Texture2D>> stale;
        std::vector<Slot> retired;
        {
            std::scoped_lock lock(slots_mutex_);
            const auto chosen = find_slot(texture_width, texture_height, retired);
            if (!chosen) {
                ++metrics_.no_free_slot;
                if (trace.enabled)
                    ++trace.acquire_misses;
                return std::nullopt;
            }
            index = *chosen;
            auto& slot = slots_[index];
            slot.state = SlotState::Leased;
            ++metrics_.occupied_slots;
            metrics_.peak_occupied_slots = std::max(metrics_.peak_occupied_slots, metrics_.occupied_slots);
            marks = std::exchange(slot.marks, {});
            if (slot.width != texture_width || slot.height != texture_height)
                stale = std::exchange(slot.opened, {});
        }
        for (const auto& obsolete : retired) CloseHandle(obsolete.handle);
        retired.clear();
        marks.clear();
        std::scoped_lock device(device_lock_);
        auto& slot = slots_[index];
        // The new lease cannot acquire reader marks until publication.
        slot.marks = std::move(marks);
        if (!prepare(slot, texture_width, texture_height)) {
            release(index);
            return std::nullopt;
        }
        if (current_width_ != texture_width || current_height_ != texture_height) {
            current_width_ = texture_width;
            current_height_ = texture_height;
            staging_.Reset();
            readback_.clear();
        }
        return Target{index, slot.texture.Get()};
    }

    std::shared_ptr<const GpuFrame> D3d11SharedFrames::publish(const Target& target) {
        std::scoped_lock device(device_lock_);
        auto& slot = slots_[target.slot];
        context_->Signal(fence_.Get(), ++fence_value_);
        context_->Flush();
        slot.written = fence_value_;
        return std::make_shared<D3d11Frame>(shared_from_this(), target.slot, slot.texture, slot.handle, fence_value_);
    }

    std::shared_ptr<const GpuFrame>
    D3d11SharedFrames::write(ID3D11Texture2D& source, UINT slice, int width, int height) {
        std::shared_ptr<const GpuFrame> result;
        {
            std::scoped_lock device(device_lock_);
            if (const auto target = acquire(width, height)) {
                const D3D11_BOX box{0, 0, 0, static_cast<UINT>(even(width)), static_cast<UINT>(even(height)), 1};
                context_->CopySubresourceRegion(target->texture, 0, 0, 0, 0, &source, slice, &box);
                result = publish(*target);
            }
        }
        log_metrics();
        return result;
    }

    void D3d11SharedFrames::release(size_t slot) {
        {
            std::scoped_lock lock(slots_mutex_);
            slots_[slot].state = SlotState::Free;
            --metrics_.occupied_slots;
        }
    }

    std::optional<OpenedRead> D3d11SharedFrames::open(const D3d11Frame& frame,
                                                      ID3D11Device1& device,
                                                      ID3D11Device5& device5,
                                                      const std::shared_ptr<ReaderFence>& reader) {
        const auto expired = [](const auto& opened) { return opened.reader.expired(); };
        OpenedRead result;
        {
            std::scoped_lock lock(slots_mutex_);
            auto& textures = slots_[frame.slot].opened;
            if (const auto found = std::ranges::find(textures, reader->id, &Opened<ID3D11Texture2D>::id);
                found != textures.end())
                result.texture = found->object.Get();
            if (const auto found = std::ranges::find(decoded_fences_, reader->id, &Opened<ID3D11Fence>::id);
                found != decoded_fences_.end())
                result.fence = found->object.Get();
        }
        if (result.texture && result.fence)
            return result;
        ComPtr<ID3D11Texture2D> texture;
        ComPtr<ID3D11Fence> fence;
        if ((!result.texture && FAILED(device.OpenSharedResource1(frame.handle, IID_PPV_ARGS(&texture)))) ||
            (!result.fence && FAILED(device5.OpenSharedFence(fence_handle_, IID_PPV_ARGS(&fence)))))
            return std::nullopt;
        std::scoped_lock lock(slots_mutex_);
        if (texture) {
            auto& textures = slots_[frame.slot].opened;
            std::erase_if(textures, expired);
            result.texture = texture.Get();
            textures.push_back({reader, reader->id, std::move(texture)});
        }
        if (fence) {
            std::erase_if(decoded_fences_, expired);
            result.fence = fence.Get();
            decoded_fences_.push_back({reader, reader->id, std::move(fence)});
        }
        return result;
    }

    void D3d11SharedFrames::mark_read(size_t slot, const std::shared_ptr<ReaderFence>& reader, uint64_t value) {
        std::scoped_lock lock(slots_mutex_);
        auto& marks = slots_[slot].marks;
        const auto found = std::ranges::find(marks, reader->id, &Mark::id);
        if (found == marks.end())
            marks.push_back({reader, reader->id, value});
        else
            found->value = std::max(found->value, value);
    }

    std::optional<DecodedVideoFrameView> D3d11SharedFrames::read_back(const D3d11Frame& frame,
                                                                      const GpuVideoFrameView& view) {
        std::scoped_lock device(device_lock_);
        D3D11_TEXTURE2D_DESC desc{};
        frame.texture->GetDesc(&desc);
        const int width = static_cast<int>(desc.Width);
        const int height = static_cast<int>(desc.Height);
        // A retained frame can still be read after the stream changes size.
        const bool cacheable = width == current_width_ && height == current_height_;
        ComPtr<ID3D11Texture2D> staging = cacheable ? staging_ : nullptr;
        if (!staging) {
            auto created =
                create_nv12_texture(*device_.Get(), width, height, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ);
            if (!created)
                return std::nullopt;
            staging = std::move(*created);
            if (cacheable)
                staging_ = staging;
        }
        const size_t stride = desc.Width;
        const size_t rows = desc.Height + desc.Height / 2;
        auto pixels =
            cacheable ? readback_.acquire(stride * rows) : std::make_shared_for_overwrite<uint8_t[]>(stride * rows);
        context_->CopyResource(staging.Get(), frame.texture.Get());
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(context_->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped)))
            return std::nullopt;
        for (size_t row = 0; row < rows; ++row)
            std::memcpy(pixels.get() + row * stride,
                        static_cast<const uint8_t*>(mapped.pData) + row * mapped.RowPitch,
                        stride);
        context_->Unmap(staging.Get(), 0);
        return DecodedVideoFrameView{
            .y = pixels.get(),
            .u = pixels.get() + stride * desc.Height,
            .y_stride = width,
            .u_stride = width,
            .width = width,
            .height = height,
            .encoded_width = view.encoded_width,
            .encoded_height = view.encoded_height,
            .timestamp_us = view.timestamp_us,
            .color = view.color,
            .format = DecodedVideoFormat::Nv12,
            .keep_alive = std::move(pixels),
        };
    }

    namespace {
        class D3d11DecodeFrames final : public FfmpegFrames {
        public:
            explicit D3d11DecodeFrames(std::shared_ptr<D3d11SharedFrames> shared);
            [[nodiscard]] const char* name() const override;
            [[nodiscard]] AVBufferRef* device(const FfmpegApi& api) override;
            [[nodiscard]] AVPixelFormat format() const override;
            [[nodiscard]] std::shared_ptr<const GpuFrame> take(const AVFrame& frame) override;

        private:
            const std::shared_ptr<D3d11SharedFrames> shared_;
        };

        D3d11DecodeFrames::D3d11DecodeFrames(std::shared_ptr<D3d11SharedFrames> shared)
            : shared_(std::move(shared)) {}

        const char* D3d11DecodeFrames::name() const { return "D3D11VA"; }

        AVBufferRef* D3d11DecodeFrames::device(const FfmpegApi& api) {
            auto* reference = api.av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_D3D11VA);
            if (!reference)
                return nullptr;
            auto* context = reinterpret_cast<AVHWDeviceContext*>(reference->data);
            auto* d3d11 = static_cast<AVD3D11VADeviceContext*>(context->hwctx);
            d3d11->device = &shared_->device();
            d3d11->device->AddRef();
            d3d11->lock = [](void* lock) { static_cast<std::recursive_mutex*>(lock)->lock(); };
            d3d11->unlock = [](void* lock) { static_cast<std::recursive_mutex*>(lock)->unlock(); };
            d3d11->lock_ctx = &shared_->device_lock();
            if (api.av_hwdevice_ctx_init(reference) < 0)
                api.av_buffer_unref(&reference);
            return reference;
        }

        AVPixelFormat D3d11DecodeFrames::format() const { return AV_PIX_FMT_D3D11; }

        std::shared_ptr<const GpuFrame> D3d11DecodeFrames::take(const AVFrame& frame) {
            auto decoded = shared_->write(*reinterpret_cast<ID3D11Texture2D*>(frame.data[0]),
                                          static_cast<UINT>(reinterpret_cast<intptr_t>(frame.data[1])),
                                          frame.width,
                                          frame.height);
            preview_trace().report(D3D11_BIND_SHADER_RESOURCE);
            return decoded;
        }

    } // namespace

    std::unique_ptr<FfmpegFrames> create_decode_frames(std::shared_ptr<const FfmpegApi>, int64_t render_adapter) {
        auto shared = D3d11SharedFrames::create(create_d3d_device(render_adapter), D3D11_BIND_SHADER_RESOURCE);
        if (!shared)
            return nullptr;
        return std::make_unique<D3d11DecodeFrames>(std::move(shared));
    }

    DecodeSupport hardware_decode_support(int64_t adapter_luid) {
        const auto api = load_ffmpeg_api();
        if (!api) {
            LOG_INFO() << "D3D11VA decoding unavailable: FFmpeg " << LIBAVCODEC_VERSION_MAJOR << "/"
                       << LIBAVUTIL_VERSION_MAJOR << " libraries are missing or incompatible";
            return {};
        }
        const auto device = create_d3d_device(adapter_luid);
        ComPtr<ID3D11VideoDevice> video;
        if (!device || FAILED(device.As(&video))) {
            LOG_INFO() << "D3D11VA decoding unavailable: no video device on adapter " << adapter_luid;
            return {};
        }
        if (!shares_nv12(*device.Get(), D3D11_BIND_SHADER_RESOURCE)) {
            LOG_INFO() << "D3D11VA decoding unavailable: no shared fences or shared NV12 textures on adapter "
                       << adapter_luid;
            return {};
        }
        constexpr std::array<GUID, 1> av1{kAv1Profile0};
        constexpr std::array<GUID, 2> h264{kH264NoFilmGrain, kH264FilmGrain};
        const DecodeSupport support{
            .av1 = find_hardware_decoder(*api, VideoCodec::Av1, AV_PIX_FMT_D3D11) && adapter_decodes(*video.Get(), av1),
            .h264 =
                find_hardware_decoder(*api, VideoCodec::H264, AV_PIX_FMT_D3D11) && adapter_decodes(*video.Get(), h264),
        };
        LOG_INFO() << "D3D11VA decoding on adapter " << device_luid(*device.Get()) << ": AV1=" << support.av1
                   << " H.264=" << support.h264;
        return support;
    }

    std::shared_ptr<D3d11SharedFrames> create_render_frames(ID3D11Device& device) {
        return D3d11SharedFrames::create(ComPtr<ID3D11Device>(&device),
                                         D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET);
    }

    std::expected<std::shared_ptr<const GpuFrame>, HRESULT>
    render_frame(D3d11SharedFrames& frames,
                 int width,
                 int height,
                 const std::function<HRESULT(ID3D11Texture2D& target)>& draw) {
        std::expected<std::shared_ptr<const GpuFrame>, HRESULT> rendered;
        {
            std::scoped_lock device(frames.device_lock());
            const auto target = frames.acquire(width, height);
            if (target) {
                if (const HRESULT drawn = draw(*target->texture); FAILED(drawn)) {
                    frames.release(target->slot);
                    rendered = std::unexpected(drawn);
                } else {
                    rendered = frames.publish(*target);
                }
            }
        }
        frames.log_metrics();
        preview_trace().report(D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET);
        return rendered;
    }

} // namespace driscord::media::detail

namespace driscord::media {
    using Microsoft::WRL::ComPtr;

    struct GpuFrameReader::Impl {
        ComPtr<ID3D11Device1> device;
        ComPtr<ID3D11Device5> device5;
        ComPtr<ID3D11DeviceContext4> context;
        ComPtr<ID3D11Fence> fence;
        std::shared_ptr<detail::ReaderFence> shared;
        int64_t luid = 0;
        uint64_t value = 0;
    };

    namespace {
        class D3d11Read final : public GpuFrameRead {
        public:
            D3d11Read(std::shared_ptr<GpuFrameReader::Impl> reader,
                      std::shared_ptr<const detail::D3d11Frame> frame,
                      ID3D11Texture2D* texture);
            ~D3d11Read() override;
            D3d11Read(const D3d11Read&) = delete;
            D3d11Read& operator=(const D3d11Read&) = delete;

            [[nodiscard]] PlaneTextures textures() const override;

        private:
            const std::shared_ptr<GpuFrameReader::Impl> reader_;
            const std::shared_ptr<const detail::D3d11Frame> frame_;
            ID3D11Texture2D* const texture_;
        };

        D3d11Read::D3d11Read(std::shared_ptr<GpuFrameReader::Impl> reader,
                             std::shared_ptr<const detail::D3d11Frame> frame,
                             ID3D11Texture2D* texture)
            : reader_(std::move(reader))
            , frame_(std::move(frame))
            , texture_(texture) {}

        D3d11Read::~D3d11Read() {
            reader_->context->Signal(reader_->fence.Get(), ++reader_->value);
            reader_->context->Flush();
            frame_->frames->mark_read(frame_->slot, reader_->shared, reader_->value);
        }

        PlaneTextures D3d11Read::textures() const {
            const auto texture = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(texture_));
            return {texture, texture};
        }
    } // namespace

    GpuFrameReader::GpuFrameReader(std::shared_ptr<Impl> impl)
        : impl_(std::move(impl)) {}

    GpuFrameReader::~GpuFrameReader() = default;

    std::unique_ptr<GpuFrameReader> GpuFrameReader::create(ID3D11Device* device, ID3D11DeviceContext* context) {
        if (!device || !context || !detail::samples_nv12(*device))
            return nullptr;
        auto impl = std::make_shared<Impl>();
        if (FAILED(device->QueryInterface(IID_PPV_ARGS(&impl->device))) ||
            FAILED(device->QueryInterface(IID_PPV_ARGS(&impl->device5))) ||
            FAILED(context->QueryInterface(IID_PPV_ARGS(&impl->context))) ||
            FAILED(impl->device5->CreateFence(0, D3D11_FENCE_FLAG_NONE, IID_PPV_ARGS(&impl->fence))))
            return nullptr;
        impl->shared = std::make_shared<detail::ReaderFence>(impl->fence);
        impl->luid = detail::device_luid(*device);
        return std::make_unique<GpuFrameReader>(std::move(impl));
    }

    std::unique_ptr<GpuFrameRead> GpuFrameReader::read(const GpuVideoFrameView& frame) {
        if (!frame.frame || frame.frame->backend() != GpuFrameBackend::D3d11)
            return nullptr;
        auto decoded = std::static_pointer_cast<const detail::D3d11Frame>(frame.frame);
        if (decoded->frames->luid() != impl_->luid)
            return nullptr;
        const auto opened = decoded->frames->open(*decoded, *impl_->device.Get(), *impl_->device5.Get(), impl_->shared);
        if (!opened)
            return nullptr;
        impl_->context->Wait(opened->fence, decoded->value);
        return std::make_unique<D3d11Read>(impl_, std::move(decoded), opened->texture);
    }

} // namespace driscord::media
