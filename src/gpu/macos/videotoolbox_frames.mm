#include "hwvideo/decoder.hpp"
#include "hwvideo/frame_reader.hpp"
#include "hwvideo/log.hpp"
#include "hwvideo/platform/macos_videotoolbox.hpp"

#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <VideoToolbox/VideoToolbox.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <utility>

namespace hwvideo {
    namespace detail {
        namespace {
            constexpr CMVideoCodecType kAv1CodecType = ('a' << 24) | ('v' << 16) | ('0' << 8) | '1';

            class VtFrame final : public GpuFrame {
            public:
                explicit VtFrame(CVPixelBufferRef buffer);
                ~VtFrame() override;
                VtFrame(const VtFrame&) = delete;
                VtFrame& operator=(const VtFrame&) = delete;

                [[nodiscard]] static const void* type_token() noexcept {
                    static constexpr uint8_t kToken = 0;
                    return &kToken;
                }
                [[nodiscard]] const void* backend_token() const noexcept override { return type_token(); }
                [[nodiscard]] CVPixelBufferRef buffer() const noexcept;
                [[nodiscard]] std::optional<DecodedVideoFrameView>
                read_back(const GpuVideoFrameView& view) const override;

            private:
                CVPixelBufferRef const buffer_;
            };

            std::shared_ptr<uint8_t[]> padded_nv12(CVPixelBufferRef buffer, size_t width, size_t height) {
                auto pixels = std::make_shared_for_overwrite<uint8_t[]>(width * height + width * (height / 2));
                uint8_t* target = pixels.get();
                for (size_t plane = 0; plane < 2; ++plane) {
                    const auto* source = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(buffer, plane));
                    const size_t stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, plane);
                    const size_t pixel = plane + 1;
                    const size_t bytes = std::min(CVPixelBufferGetWidthOfPlane(buffer, plane) * pixel, width);
                    const size_t source_rows = CVPixelBufferGetHeightOfPlane(buffer, plane);
                    const size_t rows = height / pixel;
                    if (!source || bytes < pixel || source_rows == 0)
                        return nullptr;
                    for (size_t row = 0; row < rows; ++row) {
                        uint8_t* line = target + row * width;
                        std::memcpy(line, source + std::min(row, source_rows - 1) * stride, bytes);
                        for (size_t x = bytes; x < width; ++x) line[x] = line[x - pixel];
                    }
                    target += width * rows;
                }
                return pixels;
            }

            VtFrame::VtFrame(CVPixelBufferRef buffer)
                : GpuFrame(GpuFrameBackend::VideoToolbox)
                , buffer_(CVPixelBufferRetain(buffer)) {}

            VtFrame::~VtFrame() { CVPixelBufferRelease(buffer_); }

            CVPixelBufferRef VtFrame::buffer() const noexcept { return buffer_; }

            std::optional<DecodedVideoFrameView> VtFrame::read_back(const GpuVideoFrameView& view) const {
                if (CVPixelBufferLockBaseAddress(buffer_, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess)
                    return std::nullopt;
                std::shared_ptr<const void> locked(CVPixelBufferRetain(buffer_), [](CVPixelBufferRef buffer) {
                    CVPixelBufferUnlockBaseAddress(buffer, kCVPixelBufferLock_ReadOnly);
                    CVPixelBufferRelease(buffer);
                });
                const int width = view.texture_width();
                const int height = view.texture_height();
                const auto* y = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(buffer_, 0));
                const auto* u = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(buffer_, 1));
                auto y_stride = static_cast<int>(CVPixelBufferGetBytesPerRowOfPlane(buffer_, 0));
                auto u_stride = static_cast<int>(CVPixelBufferGetBytesPerRowOfPlane(buffer_, 1));
                if (!y || !u)
                    return std::nullopt;
                if (CVPixelBufferGetWidthOfPlane(buffer_, 0) < static_cast<size_t>(width) ||
                    CVPixelBufferGetHeightOfPlane(buffer_, 0) < static_cast<size_t>(height) ||
                    CVPixelBufferGetWidthOfPlane(buffer_, 1) * 2 < static_cast<size_t>(width) ||
                    CVPixelBufferGetHeightOfPlane(buffer_, 1) * 2 < static_cast<size_t>(height)) {
                    auto padded = padded_nv12(buffer_, static_cast<size_t>(width), static_cast<size_t>(height));
                    if (!padded)
                        return std::nullopt;
                    y = padded.get();
                    u = padded.get() + static_cast<size_t>(width) * height;
                    y_stride = width;
                    u_stride = width;
                    locked = std::move(padded);
                }
                return DecodedVideoFrameView::from_nv12(
                    view, y, u, y_stride, u_stride, width, height, std::move(locked));
            }

#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
            class VideoToolboxFrames final : public FfmpegFrames {
            public:
                [[nodiscard]] const char* name() const override;
                [[nodiscard]] AVBufferRef* device(const FfmpegApi& api) override;
                [[nodiscard]] AVPixelFormat format() const override;
                [[nodiscard]] std::shared_ptr<const GpuFrame> take(const AVFrame& frame) override;
            };

            const char* VideoToolboxFrames::name() const { return "VideoToolbox"; }

            AVBufferRef* VideoToolboxFrames::device(const FfmpegApi& api) {
                AVBufferRef* reference = nullptr;
                if (api.av_hwdevice_ctx_create(&reference, AV_HWDEVICE_TYPE_VIDEOTOOLBOX, nullptr, nullptr, 0) < 0)
                    return nullptr;
                return reference;
            }

            AVPixelFormat VideoToolboxFrames::format() const { return AV_PIX_FMT_VIDEOTOOLBOX; }

            std::shared_ptr<const GpuFrame> VideoToolboxFrames::take(const AVFrame& frame) {
                auto* buffer = reinterpret_cast<CVPixelBufferRef>(frame.data[3]);
                if (!buffer || !CVPixelBufferGetIOSurface(buffer))
                    return nullptr;
                const OSType format = CVPixelBufferGetPixelFormatType(buffer);
                if (format != kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange &&
                    format != kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
                    return nullptr;
                return std::make_shared<VtFrame>(buffer);
            }
#endif
        } // namespace

        std::shared_ptr<const GpuFrame> pixel_buffer_frame(CVPixelBufferRef buffer) {
            return buffer ? std::make_shared<VtFrame>(buffer) : nullptr;
        }
    } // namespace detail

#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
    std::unique_ptr<FfmpegFrames> create_decode_frames(std::shared_ptr<const FfmpegApi>, int64_t) {
        return std::make_unique<detail::VideoToolboxFrames>();
    }
#endif

    DecodeSupport hardware_decode_support(int64_t) {
#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
        const auto api = load_ffmpeg_api();
        if (!api)
            return {};
        const DecodeSupport support{
            .av1 = find_hardware_decoder(*api, VideoCodec::Av1, AV_PIX_FMT_VIDEOTOOLBOX) &&
                   VTIsHardwareDecodeSupported(detail::kAv1CodecType),
            .h264 = find_hardware_decoder(*api, VideoCodec::H264, AV_PIX_FMT_VIDEOTOOLBOX) &&
                    VTIsHardwareDecodeSupported(kCMVideoCodecType_H264),
        };
        HWVIDEO_LOG_INFO() << "VideoToolbox decoding: AV1=" << support.av1 << " H.264=" << support.h264;
        return support;
#else
        return {};
#endif
    }

    struct GpuFrameReader::Impl {
        Impl(CVMetalTextureCacheRef cache, id<MTLCommandQueue> queue)
            : cache(cache)
            , queue([queue retain]) {}
        ~Impl() {
            CFRelease(cache);
            [queue release];
        }
        Impl(const Impl&) = delete;
        Impl& operator=(const Impl&) = delete;

        CVMetalTextureCacheRef const cache;
        const id<MTLCommandQueue> queue;
        bool reported = false;
    };

    namespace {
        struct MetalTextures {
            MetalTextures(std::shared_ptr<GpuFrameReader::Impl> reader, std::shared_ptr<const GpuFrame> frame)
                : reader(std::move(reader))
                , frame(std::move(frame)) {}
            ~MetalTextures() {
                if (luma)
                    CFRelease(luma);
                if (chroma)
                    CFRelease(chroma);
            }
            const std::shared_ptr<GpuFrameReader::Impl> reader;
            const std::shared_ptr<const GpuFrame> frame;
            CVMetalTextureRef luma = nullptr;
            CVMetalTextureRef chroma = nullptr;
        };

        class MetalRead final : public GpuFrameRead {
        public:
            explicit MetalRead(std::unique_ptr<MetalTextures> textures)
                : textures_(std::move(textures)) {}
            ~MetalRead() override {
                @autoreleasepool {
                    id<MTLCommandBuffer> fence = [textures_->reader->queue commandBuffer];
                    if (!fence)
                        return;
                    MetalTextures* held = textures_.release();
                    [fence addCompletedHandler:^(id<MTLCommandBuffer>) {
                      delete held;
                    }];
                    [fence commit];
                }
            }
            [[nodiscard]] PlaneTextures textures() const override {
                return {static_cast<uint64_t>(reinterpret_cast<uintptr_t>(CVMetalTextureGetTexture(textures_->luma))),
                        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(CVMetalTextureGetTexture(textures_->chroma)))};
            }

        private:
            std::unique_ptr<MetalTextures> textures_;
        };

        CVMetalTextureRef plane_texture(CVMetalTextureCacheRef cache,
                                        const detail::VtFrame& vt,
                                        const GpuVideoFrameView& view,
                                        size_t plane) {
            CVPixelBufferRef buffer = vt.buffer();
            const size_t scale = plane + 1;
            const size_t width = std::min(CVPixelBufferGetWidthOfPlane(buffer, plane),
                                          static_cast<size_t>(view.texture_width()) / scale);
            const size_t height = std::min(CVPixelBufferGetHeightOfPlane(buffer, plane),
                                           static_cast<size_t>(view.texture_height()) / scale);
            if (width == 0 || height == 0)
                return nullptr;
            CVMetalTextureRef texture = nullptr;
            if (CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault,
                                                          cache,
                                                          buffer,
                                                          nullptr,
                                                          plane == 0 ? MTLPixelFormatR8Unorm : MTLPixelFormatRG8Unorm,
                                                          width,
                                                          height,
                                                          plane,
                                                          &texture) != kCVReturnSuccess)
                return nullptr;
            return texture;
        }

        std::unique_ptr<GpuFrameRead> read_buffer(std::shared_ptr<GpuFrameReader::Impl> reader,
                                                  const detail::VtFrame& vt,
                                                  const GpuVideoFrameView& view) {
            CVMetalTextureCacheFlush(reader->cache, 0);
            auto textures = std::make_unique<MetalTextures>(std::move(reader), view.frame);
            textures->luma = plane_texture(textures->reader->cache, vt, view, 0);
            textures->chroma = plane_texture(textures->reader->cache, vt, view, 1);
            if (!textures->luma || !textures->chroma)
                return nullptr;
            return std::make_unique<MetalRead>(std::move(textures));
        }
    } // namespace

    GpuFrameReader::GpuFrameReader(std::shared_ptr<Impl> impl)
        : impl_(std::move(impl)) {}

    GpuFrameReader::~GpuFrameReader() = default;

    std::unique_ptr<GpuFrameReader> GpuFrameReader::create(void* metal_device, void* metal_queue) {
        if (!metal_device || !metal_queue)
            return nullptr;
        CVMetalTextureCacheRef cache = nullptr;
        if (CVMetalTextureCacheCreate(kCFAllocatorDefault,
                                      nullptr,
                                      static_cast<id<MTLDevice>>(metal_device),
                                      nullptr,
                                      &cache) != kCVReturnSuccess ||
            !cache) {
            HWVIDEO_LOG_WARNING() << "VideoToolbox frames: no Metal texture cache";
            return nullptr;
        }
        return std::make_unique<GpuFrameReader>(
            std::make_shared<Impl>(cache, static_cast<id<MTLCommandQueue>>(metal_queue)));
    }

    std::unique_ptr<GpuFrameRead> GpuFrameReader::read(const GpuVideoFrameView& frame) {
        if (!frame.frame || frame.frame->backend() != GpuFrameBackend::VideoToolbox ||
            frame.frame->backend_token() != detail::VtFrame::type_token())
            return nullptr;
        const auto* vt = static_cast<const detail::VtFrame*>(frame.frame.get());
        auto result = read_buffer(impl_, *vt, frame);
        if (!result && !std::exchange(impl_->reported, true))
            HWVIDEO_LOG_WARNING() << "Metal frame reader: CVMetalTexture import failed; frames are read back";
        return result;
    }

} // namespace hwvideo
