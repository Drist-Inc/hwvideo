#include "hwvideo/decoder.hpp"
#include "hwvideo/frame_reader.hpp"
#include "hwvideo/log.hpp"
#include "hwvideo/platform/windows_d3d11.hpp"
#include "hwvideo/readback_buffers.hpp"

#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
extern "C" {
#include <libavutil/hwcontext_d3d11va.h>
}
#endif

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

namespace hwvideo {
    using Microsoft::WRL::ComPtr;

    namespace detail {
        namespace {
            constexpr size_t kDecodedTextureRing = 6;
            constexpr GUID kAv1Profile0{0xb8be4ccb, 0xcf53, 0x46ba, {0x8d, 0x59, 0xd6, 0xb8, 0xa6, 0xda, 0x5d, 0x2a}};
            constexpr GUID kH264NoFilmGrain{0x1b81be68, 0xa0c7, 0x11d3, {0xb9, 0x84, 0x00, 0xc0, 0x4f, 0x2e, 0x73, 0xc5}};
            constexpr GUID kH264FilmGrain{0x1b81be69, 0xa0c7, 0x11d3, {0xb9, 0x84, 0x00, 0xc0, 0x4f, 0x2e, 0x73, 0xc5}};
            constexpr UINT kSharedMisc = D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE;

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
            [[nodiscard]] std::shared_ptr<const GpuFrame>
            write(ID3D11Texture2D& source, UINT slice, int width, int height);
            void release(size_t slot);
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
                Leased,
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

                [[nodiscard]] static const void* type_token() noexcept {
                    static constexpr uint8_t kToken = 0;
                    return &kToken;
                }
                [[nodiscard]] const void* backend_token() const noexcept override { return type_token(); }
                [[nodiscard]] std::optional<DecodedVideoFrameView>
                read_back(const GpuVideoFrameView& view) const override;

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
                        std::ranges::none_of(profiles,
                                             [&](const GUID& wanted) { return IsEqualGUID(wanted, profile); }))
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
            for (size_t index = 0; index < slots_.size(); ++index) {
                auto& slot = slots_[index];
                if (slot.state != SlotState::Free || !readers_ready(slot.marks))
                    continue;
                if (bind_ == D3D11_BIND_SHADER_RESOURCE && slot.texture &&
                    (slot.width != width || slot.height != height)) {
                    if (retired.empty())
                        retired.reserve(slots_.size());
                    retired.push_back(std::exchange(slot, {}));
                }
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
            return true;
        }

        bool D3d11SharedFrames::readers_ready(const std::vector<Mark>& marks) {
            for (const auto& mark : marks) {
                const auto completed = mark.reader && mark.reader->fence ? mark.reader->fence->GetCompletedValue()
                                                                         : std::numeric_limits<uint64_t>::max();
                if (completed == std::numeric_limits<uint64_t>::max() || completed < mark.value)
                    return false;
            }
            return true;
        }

        std::optional<D3d11SharedFrames::Target> D3d11SharedFrames::acquire(int width, int height) {
            const int texture_width = even_dimension(width);
            const int texture_height = even_dimension(height);
            size_t index = 0;
            std::vector<Mark> marks;
            std::vector<Opened<ID3D11Texture2D>> stale;
            std::vector<Slot> retired;
            {
                std::scoped_lock lock(slots_mutex_);
                const auto chosen = find_slot(texture_width, texture_height, retired);
                if (!chosen)
                    return std::nullopt;
                index = *chosen;
                auto& slot = slots_[index];
                slot.state = SlotState::Leased;
                marks = std::exchange(slot.marks, {});
                if (slot.width != texture_width || slot.height != texture_height)
                    stale = std::exchange(slot.opened, {});
            }
            for (const auto& obsolete : retired) CloseHandle(obsolete.handle);
            retired.clear();
            marks.clear();
            std::scoped_lock device(device_lock_);
            auto& slot = slots_[index];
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
            std::scoped_lock device(device_lock_);
            if (const auto target = acquire(width, height)) {
                const D3D11_BOX box{0, 0, 0, static_cast<UINT>(even_dimension(width)), static_cast<UINT>(even_dimension(height)), 1};
                context_->CopySubresourceRegion(target->texture, 0, 0, 0, 0, &source, slice, &box);
                return publish(*target);
            }
            return nullptr;
        }

        void D3d11SharedFrames::release(size_t slot) {
            std::scoped_lock lock(slots_mutex_);
            slots_[slot].state = SlotState::Free;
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
            if (desc.Width < 2 || desc.Height < 2 || desc.Width > static_cast<UINT>(kMaxFrameDimension) ||
                desc.Height > static_cast<UINT>(kMaxFrameDimension))
                return std::nullopt;
            const int width = static_cast<int>(desc.Width);
            const int height = static_cast<int>(desc.Height);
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
            if (!mapped.pData || mapped.RowPitch < stride) {
                context_->Unmap(staging.Get(), 0);
                return std::nullopt;
            }
            for (size_t row = 0; row < rows; ++row)
                std::memcpy(pixels.get() + row * stride,
                            static_cast<const uint8_t*>(mapped.pData) + row * mapped.RowPitch,
                            stride);
            context_->Unmap(staging.Get(), 0);
            const auto* base = pixels.get();
            return DecodedVideoFrameView::from_nv12(
                view, base, base + stride * desc.Height, width, width, width, height, std::move(pixels));
        }

#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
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
                return shared_->write(*reinterpret_cast<ID3D11Texture2D*>(frame.data[0]),
                                      static_cast<UINT>(reinterpret_cast<intptr_t>(frame.data[1])),
                                      frame.width,
                                      frame.height);
            }
        } // namespace
#endif

        std::shared_ptr<D3d11SharedFrames> create_render_frames(ID3D11Device& device) {
            return D3d11SharedFrames::create(ComPtr<ID3D11Device>(&device),
                                             D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET);
        }

        std::expected<std::shared_ptr<const GpuFrame>, HRESULT>
        render_frame(D3d11SharedFrames& frames,
                     int width,
                     int height,
                     const std::function<HRESULT(ID3D11Texture2D& target)>& draw) {
            std::scoped_lock device(frames.device_lock());
            const auto target = frames.acquire(width, height);
            if (!target)
                return std::shared_ptr<const GpuFrame>{};
            if (const HRESULT drawn = draw(*target->texture); FAILED(drawn)) {
                frames.release(target->slot);
                return std::unexpected(drawn);
            }
            return frames.publish(*target);
        }
    } // namespace detail

#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
    std::unique_ptr<FfmpegFrames> create_decode_frames(std::shared_ptr<const FfmpegApi>, int64_t render_adapter) {
        auto shared =
            detail::D3d11SharedFrames::create(detail::create_d3d_device(render_adapter), D3D11_BIND_SHADER_RESOURCE);
        if (!shared)
            return nullptr;
        return std::make_unique<detail::D3d11DecodeFrames>(std::move(shared));
    }
#endif

    DecodeSupport hardware_decode_support(int64_t adapter_luid) {
#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
        const auto api = load_ffmpeg_api();
        if (!api)
            return {};
        const auto device = detail::create_d3d_device(adapter_luid);
        ComPtr<ID3D11VideoDevice> video;
        if (!device || FAILED(device.As(&video)) || !detail::shares_nv12(*device.Get(), D3D11_BIND_SHADER_RESOURCE))
            return {};
        constexpr std::array<GUID, 1> av1{detail::kAv1Profile0};
        constexpr std::array<GUID, 2> h264{detail::kH264NoFilmGrain, detail::kH264FilmGrain};
        return DecodeSupport{
            .av1 = find_hardware_decoder(*api, VideoCodec::Av1, AV_PIX_FMT_D3D11) &&
                   detail::adapter_decodes(*video.Get(), av1),
            .h264 = find_hardware_decoder(*api, VideoCodec::H264, AV_PIX_FMT_D3D11) &&
                    detail::adapter_decodes(*video.Get(), h264),
        };
#else
        (void) adapter_luid;
        return {};
#endif
    }

    struct GpuFrameReader::Impl {
        ComPtr<ID3D11Device1> device;
        ComPtr<ID3D11Device5> device5;
        ComPtr<ID3D11DeviceContext4> context;
        ComPtr<ID3D11Fence> fence;
        std::shared_ptr<detail::ReaderFence> shared;
        int64_t luid = 0;
        uint64_t value = 0;
        bool reported = false;
    };

    namespace {
        class D3d11Read final : public GpuFrameRead {
        public:
            D3d11Read(std::shared_ptr<GpuFrameReader::Impl> reader,
                      std::shared_ptr<const detail::D3d11Frame> frame,
                      ID3D11Texture2D* texture)
                : reader_(std::move(reader))
                , frame_(std::move(frame))
                , texture_(texture) {}
            ~D3d11Read() override {
                reader_->context->Signal(reader_->fence.Get(), ++reader_->value);
                reader_->context->Flush();
                frame_->frames->mark_read(frame_->slot, reader_->shared, reader_->value);
            }
            [[nodiscard]] PlaneTextures textures() const override {
                const auto texture = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(texture_));
                return {texture, texture};
            }

        private:
            const std::shared_ptr<GpuFrameReader::Impl> reader_;
            const std::shared_ptr<const detail::D3d11Frame> frame_;
            ID3D11Texture2D* const texture_;
        };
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
        if (!frame.frame || frame.frame->backend() != GpuFrameBackend::D3d11 ||
            frame.frame->backend_token() != detail::D3d11Frame::type_token())
            return nullptr;
        auto decoded = std::static_pointer_cast<const detail::D3d11Frame>(frame.frame);
        if (decoded->frames->luid() != impl_->luid) {
            if (!std::exchange(impl_->reported, true))
                HWVIDEO_LOG_WARNING() << "D3D11 frame reader: adapter LUID mismatch; frames are read back";
            return nullptr;
        }
        const auto opened = decoded->frames->open(*decoded, *impl_->device.Get(), *impl_->device5.Get(), impl_->shared);
        if (!opened) {
            if (!std::exchange(impl_->reported, true))
                HWVIDEO_LOG_WARNING() << "D3D11 frame reader: shared resource import failed; frames are read back";
            return nullptr;
        }
        impl_->context->Wait(opened->fence, decoded->value);
        return std::make_unique<D3d11Read>(impl_, std::move(decoded), opened->texture);
    }

} // namespace hwvideo
