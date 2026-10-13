#include "media/video/codecs/platform_h264.hpp"
#include "api/video_codecs/h264_profile_level_id.h"
#include "media/video/codecs/h264_bitstream.hpp"
#include "media/video/codecs/hardware_encoder.hpp"
#include <utility>

namespace driscord::media::detail {
    std::unique_ptr<webrtc::VideoEncoder> create_platform_h264_encoder(const std::string& id,
                                                                       const webrtc::SdpVideoFormat& format,
                                                                       std::shared_ptr<HardwareEncoding> hardware) {
        if (!webrtc::ParseSdpForH264ProfileLevelId(format.parameters) ||
            h264_packetization_mode(format) != webrtc::H264PacketizationMode::NonInterleaved)
            return nullptr;
        return create_hardware_encoder(format, std::move(hardware), [id] { return create_platform_h264_backend(id); });
    }
} // namespace driscord::media::detail
