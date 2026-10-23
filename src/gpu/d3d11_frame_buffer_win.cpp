#include "media/video/gpu/d3d11_frame_buffer_win.hpp"

#include "media/media_config.hpp"
#include "media/video/gpu/d3d11_shared_frames_win.hpp"
#include "utils/log.hpp"

#include "api/make_ref_counted.h"
#include "rtc_base/logging.h"
#include "third_party/libyuv/include/libyuv/convert.h"
#include "third_party/libyuv/include/libyuv/convert_from_argb.h"

#include <mferror.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <format>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace driscord::media::detail {
    using Microsoft::WRL::ComPtr;

    namespace {
        constexpr DXGI_FORMAT kBgra = DXGI_FORMAT_B8G8R8A8_UNORM;
        constexpr DXGI_FORMAT kNv12 = DXGI_FORMAT_NV12;
        constexpr std::string_view kStorage = "D3D11";

        using TraceClock = std::chrono::steady_clock;

        bool screen_trace_enabled() {
            wchar_t value[2]{};
            return GetEnvironmentVariableW(L"DRISCORD_SCREEN_TRACE", value, 2) == 1 && value[0] == L'1';
        }

        struct CpuTiming {
            uint64_t calls = 0;
            int64_t total_us = 0;
            int64_t max_us = 0;

            void add(TraceClock::duration elapsed) {
                const auto us = std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
                ++calls;
                total_us += us;
                max_us = std::max(max_us, us);
            }

            int64_t average_us() const { return calls ? total_us / static_cast<int64_t>(calls) : 0; }
        };

        struct D3d11Trace {
            const bool enabled = screen_trace_enabled();
            TraceClock::time_point reported = enabled ? TraceClock::now() : TraceClock::time_point{};
            CpuTiming convert;
            CpuTiming blt;
            CpuTiming flush;
            CpuTiming preview_blt;
            CpuTiming preview_flush;
            uint64_t acquire_calls = 0;
            uint64_t acquire_misses = 0;
            size_t capture_busy = 0;
            size_t capture_busy_peak = 0;
            size_t external_active = 0;
            size_t external_peak = 0;
            int64_t external_oldest_us = 0;

            TraceClock::time_point start() const { return enabled ? TraceClock::now() : TraceClock::time_point{}; }

            void record(CpuTiming& timing, TraceClock::time_point started) {
                if (enabled)
                    timing.add(TraceClock::now() - started);
            }

            void report() {
                if (!enabled)
                    return;
                const auto now = TraceClock::now();
                if (now - reported < kScreenTraceInterval)
                    return;
                LOG_INFO() << "Screen trace D3D11 thread=" << GetCurrentThreadId() << " window_ms="
                           << std::chrono::duration_cast<std::chrono::milliseconds>(now - reported).count()
                           << " convert_n=" << convert.calls << " convert_avg_us=" << convert.average_us()
                           << " convert_max_us=" << convert.max_us << " blt_n=" << blt.calls
                           << " blt_avg_us=" << blt.average_us() << " blt_max_us=" << blt.max_us
                           << " flush_n=" << flush.calls << " flush_avg_us=" << flush.average_us()
                           << " flush_max_us=" << flush.max_us << " preview_blt_n=" << preview_blt.calls
                           << " preview_blt_avg_us=" << preview_blt.average_us()
                           << " preview_blt_max_us=" << preview_blt.max_us << " preview_flush_n=" << preview_flush.calls
                           << " preview_flush_avg_us=" << preview_flush.average_us()
                           << " preview_flush_max_us=" << preview_flush.max_us << " acquire_n=" << acquire_calls
                           << " acquire_miss=" << acquire_misses << " capture_busy=" << capture_busy
                           << " capture_busy_peak=" << capture_busy_peak << " external_active=" << external_active
                           << " external_peak=" << external_peak << " external_oldest_max_us=" << external_oldest_us;
                reported = now;
                convert = {};
                blt = {};
                flush = {};
                preview_blt = {};
                preview_flush = {};
                acquire_calls = 0;
                acquire_misses = 0;
                capture_busy_peak = capture_busy;
                external_peak = external_active;
                external_oldest_us = 0;
            }
        };

        D3d11Trace& screen_trace() {
            thread_local D3d11Trace trace;
            return trace;
        }

        int even(int value) { return (value + 1) & ~1; }

        std::unexpected<HRESULT> failed(HRESULT status) { return std::unexpected(status); }

        std::string hex(HRESULT status) { return std::format("0x{:08X}", static_cast<unsigned long>(status)); }

        uint64_t next_pool_revision() {
            static std::atomic<uint64_t> revision{0};
            return revision.fetch_add(1, std::memory_order_relaxed) + 1;
        }

        struct ExternalLease {
            ExternalLease(std::shared_ptr<D3d11Slot> acquired, ComPtr<IUnknown> retained, std::atomic<int64_t>* since)
                : slot(std::move(acquired))
                , keep_alive(std::move(retained))
                , retained_since_us(since) {
                if (retained_since_us)
                    retained_since_us->store(
                        std::chrono::duration_cast<std::chrono::microseconds>(TraceClock::now().time_since_epoch())
                            .count(),
                        std::memory_order_relaxed);
            }

            ~ExternalLease() {
                if (retained_since_us)
                    retained_since_us->store(0, std::memory_order_relaxed);
            }
            ExternalLease(const ExternalLease&) = delete;
            ExternalLease& operator=(const ExternalLease&) = delete;

            std::shared_ptr<D3d11Slot> slot;
            ComPtr<IUnknown> keep_alive;
            std::atomic<int64_t>* retained_since_us = nullptr;
        };

        std::expected<ComPtr<ID3D11Texture2D>, HRESULT>
        create_encoder_texture(ID3D11Device& device, int width, int height) {
            constexpr std::array<UINT, 2> binds{D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE,
                                                D3D11_BIND_RENDER_TARGET};
            for (const UINT bind : binds) {
                auto texture = create_nv12_texture(device, width, height, D3D11_USAGE_DEFAULT, bind, 0);
                if (texture)
                    return texture;
                if (bind == binds.back())
                    return failed(texture.error());
            }
            return failed(E_FAIL);
        }

        void set_colour_spaces(ID3D11VideoContext& context, ID3D11VideoProcessor& processor) {
            ComPtr<ID3D11VideoContext1> context1;
            if (SUCCEEDED(context.QueryInterface(IID_PPV_ARGS(&context1)))) {
                context1->VideoProcessorSetStreamColorSpace1(&processor, 0, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
                context1->VideoProcessorSetOutputColorSpace1(&processor, DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P709);
                return;
            }
            D3D11_VIDEO_PROCESSOR_COLOR_SPACE input{};
            input.YCbCr_Matrix = 1;
            input.Nominal_Range = D3D11_VIDEO_PROCESSOR_NOMINAL_RANGE_0_255;
            D3D11_VIDEO_PROCESSOR_COLOR_SPACE output{};
            output.YCbCr_Matrix = 1;
            output.Nominal_Range = D3D11_VIDEO_PROCESSOR_NOMINAL_RANGE_16_235;
            context.VideoProcessorSetStreamColorSpace(&processor, 0, &input);
            context.VideoProcessorSetOutputColorSpace(&processor, &output);
        }

        void set_rgb_colour_spaces(ID3D11VideoContext& context, ID3D11VideoProcessor& processor) {
            ComPtr<ID3D11VideoContext1> context1;
            if (SUCCEEDED(context.QueryInterface(IID_PPV_ARGS(&context1)))) {
                context1->VideoProcessorSetStreamColorSpace1(&processor, 0, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
                context1->VideoProcessorSetOutputColorSpace1(&processor, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
                return;
            }
            D3D11_VIDEO_PROCESSOR_COLOR_SPACE colour{};
            colour.YCbCr_Matrix = 1;
            colour.Nominal_Range = D3D11_VIDEO_PROCESSOR_NOMINAL_RANGE_0_255;
            context.VideoProcessorSetStreamColorSpace(&processor, 0, &colour);
            context.VideoProcessorSetOutputColorSpace(&processor, &colour);
        }

        std::expected<ComPtr<ID3D11VideoProcessorEnumerator>, HRESULT>
        create_enumerator(ID3D11VideoDevice& video_device,
                          int source_width,
                          int source_height,
                          int width,
                          int height,
                          DXGI_FORMAT output_format = kNv12) {
            D3D11_VIDEO_PROCESSOR_CONTENT_DESC content{};
            content.InputFrameFormat = D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE;
            content.InputFrameRate = {60, 1};
            content.InputWidth = static_cast<UINT>(source_width);
            content.InputHeight = static_cast<UINT>(source_height);
            content.OutputFrameRate = {60, 1};
            content.OutputWidth = static_cast<UINT>(width);
            content.OutputHeight = static_cast<UINT>(height);
            content.Usage = D3D11_VIDEO_USAGE_PLAYBACK_NORMAL;
            ComPtr<ID3D11VideoProcessorEnumerator> enumerator;
            const HRESULT status = video_device.CreateVideoProcessorEnumerator(&content, &enumerator);
            if (FAILED(status))
                return failed(status);
            UINT input = 0;
            UINT output = 0;
            enumerator->CheckVideoProcessorFormat(kBgra, &input);
            enumerator->CheckVideoProcessorFormat(output_format, &output);
            if (!(input & D3D11_VIDEO_PROCESSOR_FORMAT_SUPPORT_INPUT) ||
                !(output & D3D11_VIDEO_PROCESSOR_FORMAT_SUPPORT_OUTPUT))
                return failed(MF_E_UNSUPPORTED_D3D_TYPE);
            return enumerator;
        }
    } // namespace

    std::expected<ComPtr<ID3D11Texture2D>, HRESULT> create_nv12_texture(ID3D11Device& device,
                                                                        int width,
                                                                        int height,
                                                                        D3D11_USAGE usage,
                                                                        UINT bind,
                                                                        UINT cpu_access,
                                                                        UINT misc) {
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = static_cast<UINT>(even(width));
        desc.Height = static_cast<UINT>(even(height));
        desc.MipLevels = 1;
        desc.ArraySize = 1;
        desc.Format = kNv12;
        desc.SampleDesc.Count = 1;
        desc.Usage = usage;
        desc.BindFlags = bind;
        desc.CPUAccessFlags = cpu_access;
        desc.MiscFlags = misc;
        ComPtr<ID3D11Texture2D> texture;
        const HRESULT status = device.CreateTexture2D(&desc, nullptr, &texture);
        if (FAILED(status))
            return failed(status);
        return texture;
    }

    D3d11Converter::D3d11Converter(std::shared_ptr<D3dDevice> d3d)
        : d3d_(std::move(d3d)) {
        d3d_->device->GetImmediateContext(&context_);
        d3d_->device.As(&video_device_);
        context_.As(&video_context_);
    }

    bool D3d11Converter::supported(const D3dDevice& d3d) {
        ComPtr<ID3D11VideoDevice> video_device;
        if (FAILED(d3d.device.As(&video_device)))
            return false;
        return create_enumerator(*video_device.Get(), 64, 64, 64, 64).has_value();
    }

    std::expected<void, HRESULT> D3d11Converter::prepare(int source_width, int source_height, int width, int height) {
        if (processor_ && source_width_ == source_width && source_height_ == source_height && width_ == width &&
            height_ == height)
            return {};
        processor_.Reset();
        enumerator_.Reset();
        inputs_.clear();
        outputs_.clear();
        if (!video_device_ || !video_context_)
            return failed(E_NOINTERFACE);
        auto enumerator = create_enumerator(*video_device_.Get(), source_width, source_height, width, height);
        if (!enumerator)
            return failed(enumerator.error());
        enumerator_ = std::move(*enumerator);
        const HRESULT status = video_device_->CreateVideoProcessor(enumerator_.Get(), 0, &processor_);
        if (FAILED(status))
            return failed(status);
        video_context_->VideoProcessorSetStreamFrameFormat(processor_.Get(), 0, D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE);
        video_context_->VideoProcessorSetStreamAutoProcessingMode(processor_.Get(), 0, FALSE);
        set_colour_spaces(*video_context_.Get(), *processor_.Get());
        source_width_ = source_width;
        source_height_ = source_height;
        width_ = width;
        height_ = height;
        return {};
    }

    std::expected<void, HRESULT>
    D3d11Converter::convert(ID3D11Texture2D& source, const TextureView& view, ID3D11Texture2D& target) {
        auto& trace = screen_trace();
        const auto started = trace.start();
        D3D11_TEXTURE2D_DESC source_desc{};
        source.GetDesc(&source_desc);
        if (auto prepared = prepare(static_cast<int>(source_desc.Width),
                                    static_cast<int>(source_desc.Height),
                                    view.width,
                                    view.height);
            !prepared)
            return prepared;
        auto input = inputs_.find(&source);
        if (input == inputs_.end()) {
            if (inputs_.size() >= kCaptureTextureSlots)
                inputs_.clear();
            D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC desc{};
            desc.ViewDimension = D3D11_VPIV_DIMENSION_TEXTURE2D;
            ComPtr<ID3D11VideoProcessorInputView> created;
            const HRESULT status =
                video_device_->CreateVideoProcessorInputView(&source, enumerator_.Get(), &desc, &created);
            if (FAILED(status))
                return failed(status);
            input = inputs_.emplace(&source, std::move(created)).first;
        }
        auto output = outputs_.find(&target);
        if (output == outputs_.end()) {
            if (outputs_.size() >= kEncoderTextureRing)
                outputs_.clear();
            D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC desc{};
            desc.ViewDimension = D3D11_VPOV_DIMENSION_TEXTURE2D;
            ComPtr<ID3D11VideoProcessorOutputView> created;
            const HRESULT status =
                video_device_->CreateVideoProcessorOutputView(&target, enumerator_.Get(), &desc, &created);
            if (FAILED(status))
                return failed(status);
            output = outputs_.emplace(&target, std::move(created)).first;
        }
        const RECT from{view.source.x,
                        view.source.y,
                        view.source.x + view.source.width,
                        view.source.y + view.source.height};
        const RECT to{0, 0, view.width, view.height};
        video_context_->VideoProcessorSetStreamSourceRect(processor_.Get(), 0, TRUE, &from);
        video_context_->VideoProcessorSetStreamDestRect(processor_.Get(), 0, TRUE, &to);
        video_context_->VideoProcessorSetOutputTargetRect(processor_.Get(), TRUE, &to);
        D3D11_VIDEO_PROCESSOR_STREAM stream{};
        stream.Enable = TRUE;
        stream.pInputSurface = input->second.Get();
        const auto blt_started = trace.start();
        const HRESULT status = video_context_->VideoProcessorBlt(processor_.Get(), output->second.Get(), 0, 1, &stream);
        trace.record(trace.blt, blt_started);
        trace.record(trace.convert, started);
        if (FAILED(status))
            return failed(status);
        return {};
    }

    struct D3d11Slot::Nv12Cache {
        struct Entry {
            explicit Entry(const std::shared_ptr<D3dDevice>& d3d)
                : converter(d3d) {}

            TextureView view;
            ComPtr<ID3D11Texture2D> texture;
            uint64_t allocation_revision = 0;
            uint64_t converted_epoch = 0;
            D3d11Converter converter;
        };

        std::atomic<uint64_t> epoch{0};
        std::atomic<int64_t> retained_since_us{0};
        std::mutex mutex;
        std::array<std::unique_ptr<Entry>, kEncoderConversionViews> entries;
    };

    D3d11Slot::D3d11Slot()
        : nv12_(std::make_unique<Nv12Cache>()) {}

    D3d11Slot::~D3d11Slot() = default;

    D3d11TexturePool::D3d11TexturePool(std::shared_ptr<D3dDevice> d3d, int width, int height)
        : d3d_(std::move(d3d))
        , revision_(next_pool_revision())
        , width_(width)
        , height_(height)
        , readback_(d3d_) {
        d3d_->device->GetImmediateContext(&context_);
    }

    const std::shared_ptr<D3dDevice>& D3d11TexturePool::d3d() const { return d3d_; }

    void D3d11TexturePool::trace_capture_pressure() {
        auto& trace = screen_trace();
        if (!trace.enabled)
            return;
        trace.capture_busy = 0;
        trace.external_active = 0;
        const auto now_us =
            std::chrono::duration_cast<std::chrono::microseconds>(TraceClock::now().time_since_epoch()).count();
        for (const auto& slot : slots_) {
            trace.capture_busy += slot.use_count() > 1;
            const auto since = slot->nv12_->retained_since_us.load(std::memory_order_relaxed);
            if (since) {
                ++trace.external_active;
                trace.external_oldest_us = std::max(trace.external_oldest_us, now_us - since);
            }
        }
        trace.capture_busy_peak = std::max(trace.capture_busy_peak, trace.capture_busy);
        trace.external_peak = std::max(trace.external_peak, trace.external_active);
        trace.report();
    }

    std::expected<void, HRESULT> D3d11TexturePool::create_slots(size_t count) {
        if (count > kCaptureTextureSlots - slots_.size())
            return failed(E_INVALIDARG);
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = static_cast<UINT>(width_);
        desc.Height = static_cast<UINT>(height_);
        desc.MipLevels = 1;
        desc.ArraySize = 1;
        desc.Format = kBgra;
        desc.SampleDesc.Count = 1;
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        for (size_t i = 0; i < count; ++i) {
            auto slot = std::make_shared<D3d11Slot>();
            slot->index_ = slots_.size();
            const HRESULT status = d3d_->device->CreateTexture2D(&desc, nullptr, &slot->texture);
            if (FAILED(status))
                return failed(status);
            slots_.push_back(std::move(slot));
        }
        return {};
    }

    std::expected<void, HRESULT> D3d11TexturePool::create_external_slots(size_t count) {
        if (count > kCaptureTextureSlots - slots_.size())
            return failed(E_INVALIDARG);
        for (size_t i = 0; i < count; ++i) {
            auto slot = std::make_shared<D3d11Slot>();
            slot->index_ = slots_.size();
            slots_.push_back(std::move(slot));
        }
        return {};
    }

    std::shared_ptr<D3d11Slot> D3d11TexturePool::acquire(ComPtr<ID3D11Texture2D> texture, ComPtr<IUnknown> keep_alive) {
        if (!texture)
            return nullptr;
        D3D11_TEXTURE2D_DESC desc{};
        texture->GetDesc(&desc);
        if (desc.Width != static_cast<UINT>(width_) || desc.Height != static_cast<UINT>(height_) ||
            desc.Format != kBgra)
            return nullptr;
        auto slot = acquire();
        if (!slot) {
            screen_trace().report();
            return nullptr;
        }
        slot->texture = std::move(texture);
        auto& trace = screen_trace();
        auto* retained_since_us = trace.enabled ? &slot->nv12_->retained_since_us : nullptr;
        auto lease = std::make_shared<ExternalLease>(std::move(slot), std::move(keep_alive), retained_since_us);
        trace_capture_pressure();
        return std::shared_ptr<D3d11Slot>(lease, lease->slot.get());
    }

    std::shared_ptr<D3d11Slot> D3d11TexturePool::acquire() {
        auto& trace = screen_trace();
        std::array<bool, kCaptureTextureSlots> busy{};
        for (size_t i = 0; i < slots_.size(); ++i) busy[i] = slots_[i].use_count() > 1;
        const auto index = next_free_slot(std::span<const bool>(busy.data(), slots_.size()), cursor_);
        if (trace.enabled) {
            ++trace.acquire_calls;
            trace.acquire_misses += !index;
        }
        if (!index)
            return nullptr;
        cursor_ = (*index + 1) % slots_.size();
        auto& slot = slots_[*index];
        // The pool is the sole slot owner here. No conversion can still be using
        // the slot, so acquire never locks the cache while capture owns D3D locks.
        if (slot->nv12_->epoch.fetch_add(1, std::memory_order_relaxed) + 1 == 0)
            slot->nv12_->epoch.fetch_add(1, std::memory_order_relaxed);
        return slot;
    }

    std::expected<std::optional<D3d11SharedNv12>, HRESULT>
    D3d11TexturePool::shared_nv12(const std::shared_ptr<D3d11Slot>& slot, const TextureView& view) {
        if (!slot || slot->index_ >= slots_.size() || slots_[slot->index_] != slot || view.width <= 0 ||
            view.height <= 0 || view.source.x < 0 || view.source.y < 0 || view.source.width <= 0 ||
            view.source.height <= 0 || view.source.width > width_ || view.source.height > height_ ||
            view.source.x > width_ - view.source.width || view.source.y > height_ - view.source.height)
            return failed(E_INVALIDARG);

        auto& cache = *slot->nv12_;
        std::scoped_lock lock(cache.mutex);
        const uint64_t epoch = cache.epoch.load(std::memory_order_relaxed);
        if (epoch == 0)
            return failed(E_INVALIDARG);
        std::unique_ptr<D3d11Slot::Nv12Cache::Entry>* selected = nullptr;
        for (auto& entry : cache.entries) {
            if (entry && entry->view == view) {
                selected = &entry;
                break;
            }
        }
        if (!selected) {
            for (auto& entry : cache.entries) {
                if (!entry || entry->converted_epoch != epoch) {
                    selected = &entry;
                    break;
                }
            }
        }
        if (!selected)
            return std::nullopt;
        if (!*selected)
            *selected = std::make_unique<D3d11Slot::Nv12Cache::Entry>(d3d_);
        auto& entry = **selected;
        if (entry.converted_epoch != epoch || entry.view != view) {
            if (!entry.texture || entry.view.width != view.width || entry.view.height != view.height) {
                auto texture = create_encoder_texture(*d3d_->device.Get(), view.width, view.height);
                if (!texture)
                    return failed(texture.error());
                entry.texture = std::move(*texture);
                ++entry.allocation_revision;
            }
            entry.converted_epoch = 0;
            entry.view = view;
            if (auto converted = entry.converter.convert(*slot->texture.Get(), view, *entry.texture.Get()); !converted)
                return failed(converted.error());
            auto& trace = screen_trace();
            const auto started = trace.start();
            context_->Flush();
            trace.record(trace.flush, started);
            entry.converted_epoch = epoch;
        }
        return D3d11SharedNv12{revision_, slot->index_, entry.allocation_revision, entry.texture, slot};
    }

    class D3d11TexturePool::MappedNv12 : public webrtc::NV12BufferInterface {
    public:
        MappedNv12(std::shared_ptr<D3d11TexturePool> pool,
                   ComPtr<ID3D11Texture2D> staging,
                   const D3D11_MAPPED_SUBRESOURCE& mapped,
                   int width,
                   int height)
            : pool_(std::move(pool))
            , staging_(std::move(staging))
            , y_(static_cast<const uint8_t*>(mapped.pData))
            , stride_(static_cast<int>(mapped.RowPitch))
            , width_(width)
            , height_(height) {}

        int width() const override { return width_; }
        int height() const override { return height_; }
        int StrideY() const override { return stride_; }
        int StrideUV() const override { return stride_; }
        const uint8_t* DataY() const override { return y_; }
        const uint8_t* DataUV() const override { return y_ + static_cast<size_t>(stride_) * even(height_); }
        webrtc::scoped_refptr<webrtc::I420BufferInterface> ToI420() override { return pool_->to_i420(*this); }

    protected:
        ~MappedNv12() override {
            pool_->context_->Unmap(staging_.Get(), 0);
            pool_->recycle_staging(std::move(staging_));
        }

    private:
        const std::shared_ptr<D3d11TexturePool> pool_;
        ComPtr<ID3D11Texture2D> staging_;
        const uint8_t* const y_;
        const int stride_;
        const int width_;
        const int height_;
    };

    webrtc::scoped_refptr<webrtc::NV12BufferInterface>
    D3d11TexturePool::map_nv12(const std::shared_ptr<D3d11TexturePool>& pool,
                               const std::shared_ptr<D3d11Slot>& slot,
                               const TextureView& view) {
        if (pool->video_processor_failed_.load(std::memory_order_relaxed))
            return nullptr;
        const auto fail = [&pool](HRESULT status) -> webrtc::scoped_refptr<webrtc::NV12BufferInterface> {
            if (!pool->video_processor_failed_.exchange(true))
                RTC_LOG(LS_WARNING) << "D3D11 readback: NV12 " << hex(status)
                                    << "; copying BGRA frames to the CPU instead";
            return nullptr;
        };
        auto staging = pool->stage_nv12(slot, view);
        if (!staging)
            return fail(staging.error());
        D3D11_MAPPED_SUBRESOURCE mapped{};
        const HRESULT status = pool->context_->Map(staging->Get(), 0, D3D11_MAP_READ, 0, &mapped);
        if (FAILED(status))
            return fail(status);
        return webrtc::make_ref_counted<MappedNv12>(pool, std::move(*staging), mapped, view.width, view.height);
    }

    std::expected<ComPtr<ID3D11Texture2D>, HRESULT> D3d11TexturePool::stage_nv12(const std::shared_ptr<D3d11Slot>& slot,
                                                                                 const TextureView& view) {
        auto shared = shared_nv12(slot, view);
        if (!shared)
            return failed(shared.error());
        auto staging = take_staging(view.width, view.height);
        if (!staging)
            return staging;
        if (*shared) {
            context_->CopyResource(staging->Get(), (*shared)->texture.Get());
            return staging;
        }
        std::scoped_lock lock(readback_mutex_);
        if (auto prepared = prepare_readback(view.width, view.height); !prepared)
            return failed(prepared.error());
        if (auto converted = readback_.convert(*slot->texture.Get(), view, *readback_target_.Get()); !converted)
            return failed(converted.error());
        context_->CopyResource(staging->Get(), readback_target_.Get());
        return staging;
    }

    std::expected<ComPtr<ID3D11Texture2D>, HRESULT> D3d11TexturePool::take_staging(int width, int height) {
        {
            std::scoped_lock lock(recycle_mutex_);
            const auto found =
                std::ranges::find_if(idle_staging_, [width, height](const ComPtr<ID3D11Texture2D>& texture) {
                    D3D11_TEXTURE2D_DESC desc{};
                    texture->GetDesc(&desc);
                    return desc.Width == static_cast<UINT>(even(width)) &&
                           desc.Height == static_cast<UINT>(even(height));
                });
            if (found != idle_staging_.end()) {
                auto staging = std::move(*found);
                idle_staging_.erase(found);
                return staging;
            }
            idle_staging_.clear();
        }
        return create_nv12_texture(*d3d_->device.Get(), width, height, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ);
    }

    void D3d11TexturePool::recycle_staging(ComPtr<ID3D11Texture2D> staging) {
        std::scoped_lock lock(recycle_mutex_);
        if (idle_staging_.size() < kCaptureTextureSlots)
            idle_staging_.push_back(std::move(staging));
    }

    webrtc::scoped_refptr<webrtc::I420BufferInterface>
    D3d11TexturePool::to_i420(const webrtc::NV12BufferInterface& nv12) {
        webrtc::scoped_refptr<webrtc::I420Buffer> i420;
        {
            std::scoped_lock lock(recycle_mutex_);
            i420 = i420_buffers_.CreateI420Buffer(nv12.width(), nv12.height());
        }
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
                                        nv12.height()))
            return nullptr;
        return i420;
    }

    std::expected<void, HRESULT> D3d11TexturePool::prepare_readback(int width, int height) {
        if (readback_target_ && readback_width_ == width && readback_height_ == height)
            return {};
        readback_target_.Reset();
        auto target =
            create_nv12_texture(*d3d_->device.Get(), width, height, D3D11_USAGE_DEFAULT, D3D11_BIND_RENDER_TARGET, 0);
        if (!target)
            return failed(target.error());
        readback_target_ = std::move(*target);
        readback_width_ = width;
        readback_height_ = height;
        return {};
    }

    D3d11TexturePool::I420Result D3d11TexturePool::read_bgra(ID3D11Texture2D& texture, const TextureView& view) {
        std::scoped_lock lock(readback_mutex_);
        if (!bgra_staging_) {
            D3D11_TEXTURE2D_DESC desc{};
            texture.GetDesc(&desc);
            desc.Usage = D3D11_USAGE_STAGING;
            desc.BindFlags = 0;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            desc.MiscFlags = 0;
            const HRESULT status = d3d_->device->CreateTexture2D(&desc, nullptr, &bgra_staging_);
            if (FAILED(status))
                return failed(status);
        }
        const PixelRect& source = view.source;
        const D3D11_BOX region{static_cast<UINT>(source.x),
                               static_cast<UINT>(source.y),
                               0,
                               static_cast<UINT>(source.x + source.width),
                               static_cast<UINT>(source.y + source.height),
                               1};
        context_->CopySubresourceRegion(bgra_staging_.Get(), 0, 0, 0, 0, &texture, 0, &region);
        D3D11_MAPPED_SUBRESOURCE mapped{};
        const HRESULT status = context_->Map(bgra_staging_.Get(), 0, D3D11_MAP_READ, 0, &mapped);
        if (FAILED(status))
            return failed(status);
        auto cropped = webrtc::I420Buffer::Create(source.width, source.height);
        const int copied = libyuv::ARGBToI420Matrix(static_cast<const uint8_t*>(mapped.pData),
                                                    static_cast<int>(mapped.RowPitch),
                                                    cropped->MutableDataY(),
                                                    cropped->StrideY(),
                                                    cropped->MutableDataU(),
                                                    cropped->StrideU(),
                                                    cropped->MutableDataV(),
                                                    cropped->StrideV(),
                                                    &libyuv::kArgbH709Constants,
                                                    source.width,
                                                    source.height);
        context_->Unmap(bgra_staging_.Get(), 0);
        if (copied)
            return failed(E_FAIL);
        if (source.width == view.width && source.height == view.height)
            return cropped;
        auto scaled = webrtc::I420Buffer::Create(view.width, view.height);
        scaled->ScaleFrom(*cropped);
        return scaled;
    }

    D3d11FrameBuffer::D3d11FrameBuffer(std::shared_ptr<D3d11TexturePool> pool,
                                       std::shared_ptr<D3d11Slot> slot,
                                       TextureView view)
        : pool_(std::move(pool))
        , slot_(std::move(slot))
        , view_(view) {}

    const D3d11FrameBuffer* D3d11FrameBuffer::from(const webrtc::VideoFrameBuffer& buffer) {
        return buffer.type() == Type::kNative && buffer.storage_representation() == kStorage
                   ? static_cast<const D3d11FrameBuffer*>(&buffer)
                   : nullptr;
    }

    webrtc::VideoFrameBuffer::Type D3d11FrameBuffer::type() const { return Type::kNative; }

    int D3d11FrameBuffer::width() const { return view_.width; }

    int D3d11FrameBuffer::height() const { return view_.height; }

    ID3D11Texture2D& D3d11FrameBuffer::texture() const { return *slot_->texture.Get(); }

    const TextureView& D3d11FrameBuffer::view() const { return view_; }

    ID3D11Device* D3d11FrameBuffer::device() const { return pool_->d3d()->device.Get(); }

    uint64_t D3d11FrameBuffer::pool_revision() const { return pool_->revision_; }

    std::expected<std::optional<D3d11SharedNv12>, HRESULT> D3d11FrameBuffer::shared_nv12() const {
        auto shared = pool_->shared_nv12(slot_, view_);
        screen_trace().report();
        return shared;
    }

    std::string D3d11FrameBuffer::storage_representation() const { return std::string(kStorage); }

    webrtc::scoped_refptr<webrtc::NV12BufferInterface> D3d11FrameBuffer::mapped_nv12() {
        std::call_once(nv12_once_, [this] { nv12_ = D3d11TexturePool::map_nv12(pool_, slot_, view_); });
        screen_trace().report();
        return nv12_;
    }

    webrtc::scoped_refptr<webrtc::I420BufferInterface> D3d11FrameBuffer::ToI420() {
        std::call_once(i420_once_, [this] {
            if (auto nv12 = mapped_nv12()) {
                i420_ = nv12->ToI420();
                return;
            }
            auto i420 = pool_->read_bgra(*slot_->texture.Get(), view_);
            if (!i420) {
                RTC_LOG(LS_WARNING) << "D3D11 readback: BGRA copy " << hex(i420.error());
                return;
            }
            i420_ = std::move(*i420);
        });
        return i420_;
    }

    webrtc::scoped_refptr<webrtc::VideoFrameBuffer> D3d11FrameBuffer::GetMappedFrameBuffer(std::span<Type> types) {
        const auto accepts = [types](Type type) { return std::ranges::find(types, type) != types.end(); };
        if (accepts(Type::kNV12)) {
            if (auto nv12 = mapped_nv12())
                return nv12;
        }
        if (accepts(Type::kI420))
            return ToI420();
        return nullptr;
    }

    webrtc::scoped_refptr<webrtc::VideoFrameBuffer> D3d11FrameBuffer::CropAndScale(int offset_x,
                                                                                   int offset_y,
                                                                                   int crop_width,
                                                                                   int crop_height,
                                                                                   int scaled_width,
                                                                                   int scaled_height) {
        const auto next =
            crop_and_scale(view_, {offset_x, offset_y, crop_width, crop_height}, scaled_width, scaled_height);
        if (!next)
            return nullptr;
        return webrtc::make_ref_counted<D3d11FrameBuffer>(pool_, slot_, *next);
    }

    D3d11EncoderInput::D3d11EncoderInput(std::shared_ptr<D3dDevice> d3d, int width, int height)
        : d3d_(std::move(d3d))
        , width_(width)
        , height_(height)
        , converter_(d3d_) {
        d3d_->device->GetImmediateContext(&context_);
    }

    std::expected<void, HRESULT> D3d11EncoderInput::create() {
        ring_.clear();
        for (size_t i = 0; i < kEncoderTextureRing; ++i) {
            auto texture = create_encoder_texture(*d3d_->device.Get(), width_, height_);
            if (!texture)
                return failed(texture.error());
            ring_.push_back(std::move(*texture));
        }
        return {};
    }

    std::expected<D3d11EncoderInput::Nv12, HRESULT> D3d11EncoderInput::convert(const D3d11FrameBuffer& frame) {
        if (ring_.empty() || frame.view().width != width_ || frame.view().height != height_ ||
            frame.device() != d3d_->device.Get())
            return failed(E_INVALIDARG);
        const size_t index = cursor_;
        cursor_ = (cursor_ + 1) % ring_.size();
        if (auto converted = converter_.convert(frame.texture(), frame.view(), *ring_[index].Get()); !converted)
            return failed(converted.error());
        auto& trace = screen_trace();
        const auto started = trace.start();
        context_->Flush();
        trace.record(trace.flush, started);
        trace.report();
        return Nv12{index, ring_[index].Get()};
    }

    struct D3d11PreviewReader::Impl {
        enum class SlotState
        {
            Free,
            Pending
        };

        struct Slot {
            ComPtr<ID3D11Texture2D> staging;
            SlotState state = SlotState::Free;
            uint64_t sequence = 0;
            int64_t timestamp_us = 0;
        };

        explicit Impl(std::shared_ptr<D3dDevice> device);
        std::expected<void, HRESULT> configure(const D3d11FrameBuffer& frame, Mode mode, DXGI_FORMAT output_format);
        std::expected<void, HRESULT>
        prepare(const D3D11_TEXTURE2D_DESC& source, const FrameSize& size, DXGI_FORMAT output_format);
        std::expected<void, HRESULT> prepare_readback(const FrameSize& size);
        std::expected<std::optional<BgraVideoFrameView>, HRESULT> collect();
        std::expected<void, HRESULT> blt(const D3d11FrameBuffer& frame, ID3D11VideoProcessorOutputView& target);
        std::expected<void, HRESULT> enqueue(const D3d11FrameBuffer& frame, int64_t timestamp_us);
        std::expected<std::optional<GpuVideoFrameView>, HRESULT> draw(const D3d11FrameBuffer& frame,
                                                                      int64_t timestamp_us);

        const std::shared_ptr<D3dDevice> d3d;
        ComPtr<ID3D11DeviceContext> context;
        ComPtr<ID3D11VideoDevice> video_device;
        ComPtr<ID3D11VideoContext> video_context;
        ComPtr<ID3D11VideoProcessorEnumerator> enumerator;
        ComPtr<ID3D11VideoProcessor> processor;
        ComPtr<ID3D11Texture2D> target;
        ComPtr<ID3D11VideoProcessorOutputView> output;
        std::map<ID3D11Texture2D*, ComPtr<ID3D11VideoProcessorInputView>> inputs;
        std::array<Slot, kLocalPreviewStagingSlots> slots;
        std::shared_ptr<D3d11SharedFrames> frames;
        std::map<ID3D11Texture2D*, ComPtr<ID3D11VideoProcessorOutputView>> frame_outputs;
        DXGI_FORMAT format = kBgra;
        int source_width = 0;
        int source_height = 0;
        int width = 0;
        int height = 0;
        size_t cursor = 0;
        uint64_t sequence = 0;
    };

    D3d11PreviewReader::Impl::Impl(std::shared_ptr<D3dDevice> device)
        : d3d(std::move(device)) {
        if (d3d && d3d->device) {
            d3d->device->GetImmediateContext(&context);
            d3d->device.As(&video_device);
            context.As(&video_context);
        }
    }

    std::expected<void, HRESULT>
    D3d11PreviewReader::Impl::configure(const D3d11FrameBuffer& frame, Mode mode, DXGI_FORMAT output_format) {
        if (!d3d || frame.device() != d3d->device.Get() || frame.width() <= 0 || frame.height() <= 0)
            return failed(E_INVALIDARG);
        D3D11_TEXTURE2D_DESC source{};
        frame.texture().GetDesc(&source);
        const auto size = [&frame, mode]() -> FrameSize {
            switch (mode) {
                case Mode::Remote:
                    return fit_within(frame.width(), frame.height(), kRemotePreviewMaxWidth, kRemotePreviewMaxHeight);
                case Mode::Bounded:
                    return fit_within(frame.width(), frame.height(), kLocalPreviewMaxWidth, kLocalPreviewMaxHeight);
                case Mode::FullResolution:
                    return {frame.width(), frame.height()};
            }
            LOG_ERROR() << "D3d11PreviewReader: invalid preview mode " << static_cast<int>(mode);
            return {};
        }();
        if (size.width <= 0 || size.height <= 0)
            return failed(E_INVALIDARG);
        return prepare(source, size, output_format);
    }

    std::expected<void, HRESULT> D3d11PreviewReader::Impl::prepare(const D3D11_TEXTURE2D_DESC& source,
                                                                   const FrameSize& size,
                                                                   DXGI_FORMAT output_format) {
        const bool ready = output_format == kNv12 ? frames != nullptr : output && slots.front().staging;
        if (processor && ready && format == output_format && source_width == static_cast<int>(source.Width) &&
            source_height == static_cast<int>(source.Height) && width == size.width && height == size.height)
            return {};
        if (!video_device || !video_context)
            return failed(E_NOINTERFACE);
        processor.Reset();
        output.Reset();
        target.Reset();
        inputs.clear();
        frame_outputs.clear();
        slots = {};
        cursor = 0;
        auto fresh = create_enumerator(*video_device.Get(),
                                       static_cast<int>(source.Width),
                                       static_cast<int>(source.Height),
                                       size.width,
                                       size.height,
                                       output_format);
        if (!fresh)
            return failed(fresh.error());
        enumerator = std::move(*fresh);
        HRESULT status = video_device->CreateVideoProcessor(enumerator.Get(), 0, &processor);
        if (FAILED(status))
            return failed(status);
        video_context->VideoProcessorSetStreamFrameFormat(processor.Get(), 0, D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE);
        video_context->VideoProcessorSetStreamAutoProcessingMode(processor.Get(), 0, FALSE);
        if (output_format == kNv12) {
            set_colour_spaces(*video_context.Get(), *processor.Get());
            if (!frames)
                frames = create_render_frames(*d3d->device.Get());
            if (!frames) {
                processor.Reset();
                return failed(E_NOINTERFACE);
            }
        } else {
            set_rgb_colour_spaces(*video_context.Get(), *processor.Get());
            if (auto prepared = prepare_readback(size); !prepared)
                return prepared;
        }
        format = output_format;
        source_width = static_cast<int>(source.Width);
        source_height = static_cast<int>(source.Height);
        width = size.width;
        height = size.height;
        return {};
    }

    std::expected<void, HRESULT> D3d11PreviewReader::Impl::prepare_readback(const FrameSize& size) {
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = static_cast<UINT>(size.width);
        desc.Height = static_cast<UINT>(size.height);
        desc.MipLevels = 1;
        desc.ArraySize = 1;
        desc.Format = kBgra;
        desc.SampleDesc.Count = 1;
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = D3D11_BIND_RENDER_TARGET;
        HRESULT status = d3d->device->CreateTexture2D(&desc, nullptr, &target);
        if (FAILED(status))
            return failed(status);
        D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC view{};
        view.ViewDimension = D3D11_VPOV_DIMENSION_TEXTURE2D;
        status = video_device->CreateVideoProcessorOutputView(target.Get(), enumerator.Get(), &view, &output);
        if (FAILED(status))
            return failed(status);
        desc.Usage = D3D11_USAGE_STAGING;
        desc.BindFlags = 0;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        for (auto& slot : slots) {
            status = d3d->device->CreateTexture2D(&desc, nullptr, &slot.staging);
            if (FAILED(status)) {
                output.Reset();
                return failed(status);
            }
        }
        return {};
    }

    std::expected<std::optional<BgraVideoFrameView>, HRESULT> D3d11PreviewReader::Impl::collect() {
        std::array<size_t, kLocalPreviewStagingSlots> order{};
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::ranges::sort(order,
                          [this](size_t left, size_t right) { return slots[left].sequence > slots[right].sequence; });
        for (const size_t index : order) {
            auto& slot = slots[index];
            if (slot.state == SlotState::Free)
                continue;
            D3D11_MAPPED_SUBRESOURCE mapped{};
            const HRESULT status =
                context->Map(slot.staging.Get(), 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &mapped);
            if (status == DXGI_ERROR_WAS_STILL_DRAWING)
                continue;
            if (FAILED(status))
                return failed(status);
            struct Unmap {
                ID3D11DeviceContext& context;
                ID3D11Texture2D& texture;
                ~Unmap() { context.Unmap(&texture, 0); }
            } unmap{*context.Get(), *slot.staging.Get()};
            const int stride = width * 4;
            if (mapped.RowPitch < static_cast<UINT>(stride))
                return failed(E_UNEXPECTED);
            auto pixels = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(stride) * height);
            for (int row = 0; row < height; ++row)
                std::memcpy(pixels->data() + static_cast<size_t>(row) * stride,
                            static_cast<const uint8_t*>(mapped.pData) + static_cast<size_t>(row) * mapped.RowPitch,
                            static_cast<size_t>(stride));
            const uint64_t completed = slot.sequence;
            const int64_t timestamp_us = slot.timestamp_us;
            // These copies precede the mapped copy on the same immediate context,
            // so older staging slots are also finished and can be reused.
            for (auto& old : slots)
                if (old.sequence <= completed)
                    old.state = SlotState::Free;
            return BgraVideoFrameView{.data = pixels->data(),
                                      .stride = stride,
                                      .width = width,
                                      .height = height,
                                      .timestamp_us = timestamp_us,
                                      .keep_alive = std::move(pixels)};
        }
        return std::nullopt;
    }

    std::expected<void, HRESULT> D3d11PreviewReader::Impl::blt(const D3d11FrameBuffer& frame,
                                                               ID3D11VideoProcessorOutputView& target_view) {
        auto found = inputs.find(&frame.texture());
        if (found == inputs.end()) {
            if (inputs.size() >= kCaptureTextureSlots)
                inputs.clear();
            D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC desc{};
            desc.ViewDimension = D3D11_VPIV_DIMENSION_TEXTURE2D;
            ComPtr<ID3D11VideoProcessorInputView> input;
            const HRESULT status =
                video_device->CreateVideoProcessorInputView(&frame.texture(), enumerator.Get(), &desc, &input);
            if (FAILED(status))
                return failed(status);
            found = inputs.emplace(&frame.texture(), std::move(input)).first;
        }
        const auto& source = frame.view().source;
        const RECT from{source.x, source.y, source.x + source.width, source.y + source.height};
        const RECT to{0, 0, width, height};
        video_context->VideoProcessorSetStreamSourceRect(processor.Get(), 0, TRUE, &from);
        video_context->VideoProcessorSetStreamDestRect(processor.Get(), 0, TRUE, &to);
        video_context->VideoProcessorSetOutputTargetRect(processor.Get(), TRUE, &to);
        D3D11_VIDEO_PROCESSOR_STREAM stream{};
        stream.Enable = TRUE;
        stream.pInputSurface = found->second.Get();
        auto& trace = screen_trace();
        const auto started = trace.start();
        const HRESULT status = video_context->VideoProcessorBlt(processor.Get(), &target_view, 0, 1, &stream);
        trace.record(trace.preview_blt, started);
        if (FAILED(status))
            return failed(status);
        return {};
    }

    std::expected<void, HRESULT> D3d11PreviewReader::Impl::enqueue(const D3d11FrameBuffer& frame,
                                                                   int64_t timestamp_us) {
        std::array<bool, kLocalPreviewStagingSlots> busy{};
        for (size_t i = 0; i < slots.size(); ++i) busy[i] = slots[i].state == SlotState::Pending;
        const auto index = next_free_slot(busy, cursor);
        if (!index)
            return {};
        if (auto drawn = blt(frame, *output.Get()); !drawn)
            return drawn;
        auto& slot = slots[*index];
        context->CopyResource(slot.staging.Get(), target.Get());
        // Submit the copy even when dynacast has paused the hardware encoder.
        // Flush submits commands without waiting for the GPU to finish them.
        auto& trace = screen_trace();
        const auto started = trace.start();
        context->Flush();
        trace.record(trace.preview_flush, started);
        slot.state = SlotState::Pending;
        slot.sequence = ++sequence;
        slot.timestamp_us = timestamp_us;
        cursor = (*index + 1) % slots.size();
        return {};
    }

    std::expected<std::optional<GpuVideoFrameView>, HRESULT>
    D3d11PreviewReader::Impl::draw(const D3d11FrameBuffer& frame, int64_t timestamp_us) {
        auto rendered = render_frame(*frames, width, height, [&](ID3D11Texture2D& texture) -> HRESULT {
            auto found = frame_outputs.find(&texture);
            if (found == frame_outputs.end()) {
                D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC desc{};
                desc.ViewDimension = D3D11_VPOV_DIMENSION_TEXTURE2D;
                ComPtr<ID3D11VideoProcessorOutputView> view;
                const HRESULT status =
                    video_device->CreateVideoProcessorOutputView(&texture, enumerator.Get(), &desc, &view);
                if (FAILED(status))
                    return status;
                found = frame_outputs.emplace(&texture, std::move(view)).first;
            }
            const auto drawn = blt(frame, *found->second.Get());
            return drawn ? S_OK : drawn.error();
        });
        if (!rendered)
            return failed(rendered.error());
        if (!*rendered)
            return std::nullopt;
        return GpuVideoFrameView{.frame = std::move(*rendered),
                                 .width = width,
                                 .height = height,
                                 .encoded_width = width,
                                 .encoded_height = height,
                                 .timestamp_us = timestamp_us,
                                 .color = VideoColor::Bt709Limited};
    }

    D3d11PreviewReader::D3d11PreviewReader(std::shared_ptr<D3dDevice> d3d)
        : impl_(std::make_unique<Impl>(std::move(d3d))) {}

    D3d11PreviewReader::~D3d11PreviewReader() = default;

    std::expected<std::optional<BgraVideoFrameView>, HRESULT> D3d11PreviewReader::collect() {
        auto collected = impl_->collect();
        screen_trace().report();
        return collected;
    }

    std::expected<std::optional<BgraVideoFrameView>, HRESULT>
    D3d11PreviewReader::poll(const D3d11FrameBuffer& frame, int64_t timestamp_us, Mode mode) {
        if (timestamp_us < 0)
            return failed(E_INVALIDARG);
        if (auto configured = impl_->configure(frame, mode, kBgra); !configured)
            return failed(configured.error());
        auto ready = impl_->collect();
        if (!ready)
            return ready;
        if (auto queued = impl_->enqueue(frame, timestamp_us); !queued)
            return failed(queued.error());
        screen_trace().report();
        return ready;
    }

    std::expected<std::optional<GpuVideoFrameView>, HRESULT>
    D3d11PreviewReader::draw(const D3d11FrameBuffer& frame, int64_t timestamp_us, Mode mode) {
        if (timestamp_us < 0)
            return failed(E_INVALIDARG);
        if (auto configured = impl_->configure(frame, mode, kNv12); !configured)
            return failed(configured.error());
        auto drawn = impl_->draw(frame, timestamp_us);
        screen_trace().report();
        return drawn;
    }

} // namespace driscord::media::detail
