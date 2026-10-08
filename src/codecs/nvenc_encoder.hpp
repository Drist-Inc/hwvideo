#pragma once

#include "api/video_codecs/sdp_video_format.h"
#include "api/video_codecs/video_encoder.h"

#include <memory>

namespace driscord::media::detail {
    struct NvencApi;
    class HardwareEncoding;
    std::unique_ptr<webrtc::VideoEncoder> create_nvenc_encoder(std::shared_ptr<NvencApi> api,
                                                               int device,
                                                               const webrtc::SdpVideoFormat& format,
                                                               std::shared_ptr<HardwareEncoding> hardware);
} // namespace driscord::media::detail
