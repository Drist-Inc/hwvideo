#pragma once

#include "media/video/codecs/encoder_backend.hpp"

#include "api/video_codecs/sdp_video_format.h"
#include "api/video_codecs/video_encoder.h"

#include <chrono>
#include <functional>
#include <memory>

namespace driscord::media::detail {
    class HardwareEncoding;
    using CleanupScheduler = std::function<void(std::chrono::seconds, std::function<void()>)>;
    std::unique_ptr<webrtc::VideoEncoder> create_hardware_encoder(const webrtc::SdpVideoFormat& format,
                                                                  std::shared_ptr<HardwareEncoding> hardware,
                                                                  EncoderBackendFactory make,
                                                                  CleanupScheduler schedule_cleanup = {});
} // namespace driscord::media::detail
