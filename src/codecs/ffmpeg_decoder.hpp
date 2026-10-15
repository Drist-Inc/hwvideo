#pragma once

#include "media/types.hpp"
#include "media/video/codecs/ffmpeg_api.hpp"

#include "api/video_codecs/video_decoder.h"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace driscord::media::detail {

    struct DecodeSupport;

    class FfmpegFrames {
    public:
        virtual ~FfmpegFrames() = default;
        [[nodiscard]] virtual AVBufferRef* device(const FfmpegApi& api) = 0;
        [[nodiscard]] virtual AVPixelFormat format() const = 0;
        [[nodiscard]] virtual std::shared_ptr<const GpuFrame> take(const AVFrame& frame) = 0;
        [[nodiscard]] virtual size_t take_leased_peak() = 0;
    };

    [[nodiscard]] const AVCodec* find_hardware_decoder(const FfmpegApi& api, VideoCodec codec, AVPixelFormat format);
    [[nodiscard]] std::unique_ptr<webrtc::VideoDecoder>
    create_ffmpeg_decoder(std::shared_ptr<const FfmpegApi> api, VideoCodec codec, std::unique_ptr<FfmpegFrames> frames);
#if defined(_WIN32)
    [[nodiscard]] std::unique_ptr<FfmpegFrames> create_d3d11_frames(int64_t adapter_luid);
    [[nodiscard]] DecodeSupport d3d11va_decode_support(int64_t adapter_luid);
#endif

} // namespace driscord::media::detail
