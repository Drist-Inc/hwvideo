#pragma once

#include "hwvideo/ffmpeg_api.hpp"
#include "hwvideo/types.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>

namespace hwvideo {

    struct EncodedInput {
        std::span<const uint8_t> data;
        uint32_t timestamp = 0;
        int64_t ntp_time_ms = 0;
        bool keyframe = false;
        uint32_t encoded_width = 0;
        uint32_t encoded_height = 0;
        std::optional<VideoColor> color;
    };

    enum class DecodeStatus : uint8_t
    {
        Ok,
        NeedKeyframe,
        NoOutput,
        InvalidInput,
        Uninitialized,
        FallbackSoftware,
    };

    using DecodedCallback = std::function<void(const GpuVideoFrameView& frame, int32_t decode_time_ms)>;

    class VideoDecoder {
    public:
        virtual ~VideoDecoder() = default;
        [[nodiscard]] virtual bool configure() = 0;
        virtual void set_callback(DecodedCallback callback) = 0;
        [[nodiscard]] virtual DecodeStatus decode(const EncodedInput& input) = 0;
        virtual void release() = 0;
        [[nodiscard]] virtual const char* name() const = 0;
    };

#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
    class FfmpegFrames {
    public:
        virtual ~FfmpegFrames() = default;
        [[nodiscard]] virtual const char* name() const = 0;
        [[nodiscard]] virtual AVBufferRef* device(const FfmpegApi& api) = 0;
        [[nodiscard]] virtual AVPixelFormat format() const = 0;
        [[nodiscard]] virtual std::shared_ptr<const GpuFrame> take(const AVFrame& frame) = 0;
    };

    [[nodiscard]] const AVCodec* find_hardware_decoder(const FfmpegApi& api, VideoCodec codec, AVPixelFormat format);
    [[nodiscard]] std::unique_ptr<FfmpegFrames> create_decode_frames(std::shared_ptr<const FfmpegApi> api,
                                                                     int64_t render_adapter);
    [[nodiscard]] std::unique_ptr<VideoDecoder> create_ffmpeg_decoder(std::shared_ptr<const FfmpegApi> api,
                                                                      VideoCodec codec,
                                                                      std::unique_ptr<FfmpegFrames> frames);
#endif

    [[nodiscard]] DecodeSupport hardware_decode_support(int64_t render_adapter);

} // namespace hwvideo
