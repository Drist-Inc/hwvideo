#include "media/video/gpu/d3d11_shared_frames_win.hpp"

#include "media/media_config.hpp"
#include "media/video/codecs/ffmpeg_decoder.hpp"
#include "media/video/codecs/hardware_encoding.hpp"
#include "media/video/gpu/d3d11_device_win.hpp"
#include "media/video/gpu/d3d11_frame_buffer_win.hpp"
#include "media/video/gpu/frame_reader.hpp"
#include "utils/log.hpp"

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

        struct PreviewTrace {
            const bool enabled = screen_trace_enabled();
            TraceClock::time_point reported = enabled ? TraceClock::now() : TraceClock::time_point{};
            CpuTiming acquire;
            CpuTiming reader_wait;
            CpuTiming flush;
            uint64_t acquire_misses = 0;
            uint64_t pending_readers = 0;
            size_t pending_readers_peak = 0;
            size_t leased_peak = 0;

            TraceClock::time_point start() const { return enabled ? TraceClock::now() : TraceClock::time_point{}; }

            void record(CpuTiming& timing, TraceClock::time_point started) {
                if (enabled)
                    timing.add(TraceClock::now() - started);
            }

            void report(UINT bind) {
                if (!enabled)
                    return;
                const auto now = TraceClock::now();
                if (now - reported < kScreenTraceInterval)
                    return;
                LOG_INFO() << "Screen trace preview thread=" << GetCurrentThreadId() << " bind=" << bind
                           << " window_ms="
                           << std::chrono::duration_cast<std::chrono::milliseconds>(now - reported).count()
                           << " acquire_n=" << acquire.calls << " acquire_avg_us=" << acquire.average_us()
                           << " acquire_max_us=" << acquire.max_us << " acquire_miss=" << acquire_misses
                           << " leased_peak=" << leased_peak << " reader_fence_pending=" << pending_readers
                           << " reader_fence_pending_peak=" << pending_readers_peak
                           << " queue_wait_n=" << reader_wait.calls << " queue_wait_avg_us=" << reader_wait.average_us()
                           << " queue_wait_max_us=" << reader_wait.max_us << " flush_n=" << flush.calls
                           << " flush_avg_us=" << flush.average_us() << " flush_max_us=" << flush.max_us;
                reported = now;
                acquire = {};
                reader_wait = {};
                flush = {};
                acquire_misses = 0;
                pending_readers = 0;
                pending_readers_peak = 0;
                leased_peak = 0;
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
            explicit ReaderFence(HANDLE fence)
                : handle(fence)
                , id(next_reader_id()) {}
            ~ReaderFence() { CloseHandle(handle); }
            ReaderFence(const ReaderFence&) = delete;
            ReaderFence& operator=(const ReaderFence&) = delete;

            const HANDLE handle;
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
                          ComPtr<ID3D11Device5> device5,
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
        [[nodiscard]] std::optional<OpenedRead> open(const D3d11Frame& frame,
                                                     ID3D11Device1& device,
                                                     ID3D11Device5& device5,
                                                     const std::shared_ptr<ReaderFence>& reader);
        void mark_read(size_t slot, const std::shared_ptr<ReaderFence>& reader, uint64_t value);
        [[nodiscard]] std::optional<DecodedVideoFrameView> read_back(const D3d11Frame& frame,
                                                                     const GpuVideoFrameView& view);
        [[nodiscard]] size_t take_leased_peak();

    private:
        enum class SlotState
        {
            Free,
            Leased
        };
        struct Mark {
            std::weak_ptr<ReaderFence> reader;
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

        [[nodiscard]] std::optional<size_t> find_slot(int width, int height);
        [[nodiscard]] bool prepare(Slot& slot, int width, int height);
        void wait_for_readers(const std::vector<Mark>& marks);
        [[nodiscard]] ID3D11Fence* reader_fence(const std::shared_ptr<ReaderFence>& reader);

        const ComPtr<ID3D11Device> device_;
        const ComPtr<ID3D11Device5> device5_;
        const ComPtr<ID3D11DeviceContext4> context_;
        const ComPtr<ID3D11Fence> fence_;
        const HANDLE fence_handle_;
        const int64_t luid_;
        const UINT bind_;
        std::recursive_mutex device_lock_;
        uint64_t fence_value_ = 0;
        ComPtr<ID3D11Texture2D> staging_;
        std::vector<Opened<ID3D11Fence>> reader_fences_;
        bool reader_fence_warned_ = false;
        std::mutex slots_mutex_;
        std::vector<Slot> slots_;
        std::vector<Opened<ID3D11Fence>> decoded_fences_;
        size_t leased_ = 0;
        size_t leased_peak_ = 0;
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
                                         ComPtr<ID3D11Device5> device5,
                                         ComPtr<ID3D11DeviceContext4> context,
                                         ComPtr<ID3D11Fence> fence,
                                         HANDLE fence_handle,
                                         UINT bind)
        : device_(std::move(device))
        , device5_(std::move(device5))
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
                                                   std::move(device5),
                                                   std::move(context4),
                                                   std::move(fence),
                                                   handle,
                                                   bind);
    }

    ID3D11Device& D3d11SharedFrames::device() const { return *device_.Get(); }

    std::recursive_mutex& D3d11SharedFrames::device_lock() { return device_lock_; }

    int64_t D3d11SharedFrames::luid() const { return luid_; }

    std::optional<size_t> D3d11SharedFrames::find_slot(int width, int height) {
        std::optional<size_t> same;
        std::optional<size_t> other;
        for (size_t index = 0; index < slots_.size(); ++index) {
            const auto& slot = slots_[index];
            if (slot.state != SlotState::Free)
                continue;
            auto& best = slot.texture && slot.width == width && slot.height == height ? same : other;
            if (!best || slot.written < slots_[*best].written)
                best = index;
        }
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
        slot.texture.Reset();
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
        return true;
    }

    ID3D11Fence* D3d11SharedFrames::reader_fence(const std::shared_ptr<ReaderFence>& reader) {
        std::erase_if(reader_fences_, [](const auto& opened) { return opened.reader.expired(); });
        const auto found = std::ranges::find(reader_fences_, reader->id, &Opened<ID3D11Fence>::id);
        if (found != reader_fences_.end())
            return found->object.Get();
        ComPtr<ID3D11Fence> fence;
        if (FAILED(device5_->OpenSharedFence(reader->handle, IID_PPV_ARGS(&fence)))) {
            if (!std::exchange(reader_fence_warned_, true))
                LOG_WARNING() << "D3D11VA: cannot open a renderer fence; frames may be reused before display";
            return nullptr;
        }
        return reader_fences_.emplace_back(Opened<ID3D11Fence>{reader, reader->id, std::move(fence)}).object.Get();
    }

    void D3d11SharedFrames::wait_for_readers(const std::vector<Mark>& marks) {
        auto& trace = preview_trace();
        size_t pending = 0;
        for (const auto& mark : marks) {
            const auto reader = mark.reader.lock();
            auto* fence = reader ? reader_fence(reader) : nullptr;
            if (fence && fence->GetCompletedValue() < mark.value) {
                const auto started = trace.start();
                context_->Wait(fence, mark.value);
                trace.record(trace.reader_wait, started);
                if (trace.enabled)
                    ++pending;
            }
        }
        if (trace.enabled) {
            trace.pending_readers += pending;
            trace.pending_readers_peak = std::max(trace.pending_readers_peak, pending);
        }
    }

    std::optional<D3d11SharedFrames::Target> D3d11SharedFrames::acquire(int width, int height) {
        auto& trace = preview_trace();
        const auto started = trace.start();
        const int texture_width = even(width);
        const int texture_height = even(height);
        size_t index = 0;
        std::vector<Mark> marks;
        std::vector<Opened<ID3D11Texture2D>> stale;
        {
            std::scoped_lock lock(slots_mutex_);
            const auto chosen = find_slot(texture_width, texture_height);
            if (!chosen) {
                if (trace.enabled)
                    ++trace.acquire_misses;
                trace.record(trace.acquire, started);
                return std::nullopt;
            }
            index = *chosen;
            auto& slot = slots_[index];
            slot.state = SlotState::Leased;
            marks = std::exchange(slot.marks, {});
            if (slot.width != texture_width || slot.height != texture_height)
                stale = std::exchange(slot.opened, {});
            leased_peak_ = std::max(leased_peak_, ++leased_);
            if (trace.enabled)
                trace.leased_peak = std::max(trace.leased_peak, leased_);
        }
        std::scoped_lock device(device_lock_);
        auto& slot = slots_[index];
        if (!prepare(slot, texture_width, texture_height)) {
            release(index);
            trace.record(trace.acquire, started);
            return std::nullopt;
        }
        wait_for_readers(marks);
        trace.record(trace.acquire, started);
        return Target{index, slot.texture.Get()};
    }

    std::shared_ptr<const GpuFrame> D3d11SharedFrames::publish(const Target& target) {
        std::scoped_lock device(device_lock_);
        auto& slot = slots_[target.slot];
        context_->Signal(fence_.Get(), ++fence_value_);
        auto& trace = preview_trace();
        const auto started = trace.start();
        context_->Flush();
        trace.record(trace.flush, started);
        slot.written = fence_value_;
        return std::make_shared<D3d11Frame>(shared_from_this(), target.slot, slot.texture, slot.handle, fence_value_);
    }

    std::shared_ptr<const GpuFrame>
    D3d11SharedFrames::write(ID3D11Texture2D& source, UINT slice, int width, int height) {
        std::scoped_lock device(device_lock_);
        const auto target = acquire(width, height);
        if (!target)
            return nullptr;
        const D3D11_BOX box{0, 0, 0, static_cast<UINT>(even(width)), static_cast<UINT>(even(height)), 1};
        context_->CopySubresourceRegion(target->texture, 0, 0, 0, 0, &source, slice, &box);
        return publish(*target);
    }

    void D3d11SharedFrames::release(size_t slot) {
        std::scoped_lock lock(slots_mutex_);
        slots_[slot].state = SlotState::Free;
        --leased_;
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
        std::erase_if(marks, [](const Mark& mark) { return mark.reader.expired(); });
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
        D3D11_TEXTURE2D_DESC staging{};
        if (staging_)
            staging_->GetDesc(&staging);
        if (!staging_ || staging.Width != desc.Width || staging.Height != desc.Height) {
            staging_.Reset();
            auto created = create_nv12_texture(*device_.Get(),
                                               static_cast<int>(desc.Width),
                                               static_cast<int>(desc.Height),
                                               D3D11_USAGE_STAGING,
                                               0,
                                               D3D11_CPU_ACCESS_READ);
            if (!created)
                return std::nullopt;
            staging_ = std::move(*created);
        }
        context_->CopyResource(staging_.Get(), frame.texture.Get());
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(context_->Map(staging_.Get(), 0, D3D11_MAP_READ, 0, &mapped)))
            return std::nullopt;
        const size_t stride = desc.Width;
        const size_t rows = desc.Height + desc.Height / 2;
        auto pixels = std::make_shared_for_overwrite<uint8_t[]>(stride * rows);
        for (size_t row = 0; row < rows; ++row)
            std::memcpy(pixels.get() + row * stride,
                        static_cast<const uint8_t*>(mapped.pData) + row * mapped.RowPitch,
                        stride);
        context_->Unmap(staging_.Get(), 0);
        const int width = static_cast<int>(desc.Width);
        const int height = static_cast<int>(desc.Height);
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

    size_t D3d11SharedFrames::take_leased_peak() {
        std::scoped_lock lock(slots_mutex_);
        return std::exchange(leased_peak_, leased_);
    }

    namespace {
        class D3d11DecodeFrames final : public FfmpegFrames {
        public:
            explicit D3d11DecodeFrames(std::shared_ptr<D3d11SharedFrames> shared);
            [[nodiscard]] const char* name() const override;
            [[nodiscard]] AVBufferRef* device(const FfmpegApi& api) override;
            [[nodiscard]] AVPixelFormat format() const override;
            [[nodiscard]] std::shared_ptr<const GpuFrame> take(const AVFrame& frame) override;
            [[nodiscard]] size_t take_leased_peak() override;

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

        size_t D3d11DecodeFrames::take_leased_peak() { return shared_->take_leased_peak(); }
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
        HANDLE handle = nullptr;
        if (FAILED(device->QueryInterface(IID_PPV_ARGS(&impl->device))) ||
            FAILED(device->QueryInterface(IID_PPV_ARGS(&impl->device5))) ||
            FAILED(context->QueryInterface(IID_PPV_ARGS(&impl->context))) ||
            FAILED(impl->device5->CreateFence(0, D3D11_FENCE_FLAG_SHARED, IID_PPV_ARGS(&impl->fence))) ||
            FAILED(impl->fence->CreateSharedHandle(nullptr, GENERIC_ALL, nullptr, &handle)))
            return nullptr;
        impl->shared = std::make_shared<detail::ReaderFence>(handle);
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
