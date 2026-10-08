#pragma once
#include "api/video_codecs/sdp_video_format.h"
#include "api/video_codecs/video_encoder.h"
#include "media/types.hpp"
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace driscord::media::detail {
    class HardwareEncoding;
    class PlatformH264Session;
    using PlatformH264SessionFactory = std::function<std::shared_ptr<PlatformH264Session>(const std::string&)>;
    std::vector<VideoEncoderInfo> platform_h264_encoders();
    std::unique_ptr<webrtc::VideoEncoder> create_platform_h264_encoder(const std::string& id,
                                                                       const webrtc::SdpVideoFormat& format,
                                                                       std::shared_ptr<HardwareEncoding> hardware,
                                                                       PlatformH264SessionFactory load = {});
} // namespace driscord::media::detail
