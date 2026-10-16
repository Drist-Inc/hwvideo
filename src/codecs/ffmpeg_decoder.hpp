#pragma once

#include "media/types.hpp"
#include "media/video/codecs/ffmpeg_api.hpp"

#include "api/video_codecs/video_decoder.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>

namespace driscord::media::detail {

    struct DecodeSupport;

    class FfmpegFrames {
    public:
        virtual ~FfmpegFrames() = default;
        [[nodiscard]] virtual const char* name() const = 0;
        [[nodiscard]] virtual AVBufferRef* device(const FfmpegApi& api) = 0;
        [[nodiscard]] virtual AVPixelFormat format() const = 0;
        [[nodiscard]] virtual std::shared_ptr<const GpuFrame> take(const AVFrame& frame) = 0;
        [[nodiscard]] virtual size_t take_leased_peak() = 0;
    };

    class FrameLeases {
    public:
        void acquire();
        void release();
        [[nodiscard]] size_t take_peak();

    private:
        std::mutex mutex_;
        size_t live_ = 0;
        size_t peak_ = 0;
    };

    [[nodiscard]] const AVCodec* find_hardware_decoder(const FfmpegApi& api, VideoCodec codec, AVPixelFormat format);
    [[nodiscard]] std::unique_ptr<webrtc::VideoDecoder>
    create_ffmpeg_decoder(std::shared_ptr<const FfmpegApi> api, VideoCodec codec, std::unique_ptr<FfmpegFrames> frames);
    [[nodiscard]] std::unique_ptr<FfmpegFrames> create_decode_frames(std::shared_ptr<const FfmpegApi> api,
                                                                     int64_t render_adapter);
    [[nodiscard]] DecodeSupport hardware_decode_support(int64_t render_adapter);

} // namespace driscord::media::detail
