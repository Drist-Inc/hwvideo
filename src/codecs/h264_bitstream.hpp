#pragma once

#include "api/video/encoded_image.h"
#include "api/video_codecs/sdp_video_format.h"
#include "common_video/h264/h264_bitstream_parser.h"
#include "modules/video_coding/codecs/h264/include/h264_globals.h"
#include "modules/video_coding/include/video_codec_interface.h"

#include <cstdint>
#include <optional>
#include <span>

namespace driscord::media::detail {

    std::optional<webrtc::H264PacketizationMode> h264_packetization_mode(const webrtc::SdpVideoFormat& format);
    bool h264_has_idr(std::span<const uint8_t> annex_b);
    webrtc::CodecSpecificInfo h264_codec_info(webrtc::H264PacketizationMode mode, bool idr);
    void h264_set_qp(webrtc::H264BitstreamParser& parser, webrtc::EncodedImage& image);

} // namespace driscord::media::detail
