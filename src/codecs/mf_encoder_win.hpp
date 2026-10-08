#pragma once

#include "api/video_codecs/sdp_video_format.h"
#include "api/video_codecs/video_encoder.h"

#include <memory>
#include <string>

namespace driscord::media::detail {
    struct D3dDevice;
    class HardwareEncoding;
    std::unique_ptr<webrtc::VideoEncoder> create_mf_encoder(std::shared_ptr<D3dDevice> d3d,
                                                            std::string name,
                                                            const webrtc::SdpVideoFormat& format,
                                                            std::shared_ptr<HardwareEncoding> hardware);
} // namespace driscord::media::detail
