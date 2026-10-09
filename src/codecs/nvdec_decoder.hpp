#pragma once

#include "api/video/resolution.h"
#include "api/video_codecs/sdp_video_format.h"
#include "api/video_codecs/video_decoder.h"

#include <memory>
#include <optional>

namespace driscord::media::detail {
    struct HardwareDevice;

    [[nodiscard]] bool nvdec_decodes(const HardwareDevice& device,
                                     const webrtc::SdpVideoFormat& format,
                                     std::optional<webrtc::Resolution> resolution = std::nullopt);
    [[nodiscard]] std::unique_ptr<webrtc::VideoDecoder> create_nvdec_decoder(const HardwareDevice& device,
                                                                             const webrtc::SdpVideoFormat& format);
} // namespace driscord::media::detail
