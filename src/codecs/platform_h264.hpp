#pragma once
#include "api/video_codecs/sdp_video_format.h"
#include "api/video_codecs/video_encoder.h"
#include "media/types.hpp"
#include "media/video/codecs/encoder_backend.hpp"
#include <memory>
#include <string>
#include <vector>

namespace driscord::media::detail {
    class HardwareEncoding;
    std::vector<VideoEncoderInfo> platform_h264_encoders();
    std::shared_ptr<EncoderBackend> create_platform_h264_backend(const std::string& id);
#if defined(__linux__)
    struct FfmpegApi;
    std::shared_ptr<EncoderBackend> create_platform_h264_backend(const std::string& id,
                                                                 std::shared_ptr<const FfmpegApi> api);
#endif
    std::unique_ptr<webrtc::VideoEncoder> create_platform_h264_encoder(const std::string& id,
                                                                       const webrtc::SdpVideoFormat& format,
                                                                       std::shared_ptr<HardwareEncoding> hardware);
} // namespace driscord::media::detail
