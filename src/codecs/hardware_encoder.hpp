#pragma once

#include "media/video/codecs/encoder_backend.hpp"

#include "api/video_codecs/sdp_video_format.h"
#include "api/video_codecs/video_encoder.h"

#include <cstddef>
#include <memory>

namespace driscord::media::detail {
    class HardwareEncoding;
    std::unique_ptr<webrtc::VideoEncoder> create_hardware_encoder(const webrtc::SdpVideoFormat& format,
                                                                  std::shared_ptr<HardwareEncoding> hardware,
                                                                  EncoderBackendFactory make);
    size_t abandoned_encoder_count();
} // namespace driscord::media::detail
