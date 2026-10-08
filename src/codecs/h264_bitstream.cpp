#include "media/video/codecs/h264_bitstream.hpp"

#include "common_video/h264/h264_common.h"
#include "modules/video_coding/codecs/interface/common_constants.h"

#include <algorithm>

namespace driscord::media::detail {

    std::optional<webrtc::H264PacketizationMode> h264_packetization_mode(const webrtc::SdpVideoFormat& format) {
        const auto found = format.parameters.find("packetization-mode");
        if (found == format.parameters.end() || found->second == "0")
            return webrtc::H264PacketizationMode::SingleNalUnit;
        if (found->second == "1")
            return webrtc::H264PacketizationMode::NonInterleaved;
        return std::nullopt;
    }

    bool h264_has_idr(std::span<const uint8_t> annex_b) {
        const auto nalus = webrtc::H264::FindNaluIndices(annex_b);
        return std::ranges::any_of(nalus, [annex_b](const webrtc::H264::NaluIndex& nalu) {
            return nalu.payload_size > 0 &&
                   webrtc::H264::ParseNaluType(annex_b[nalu.payload_start_offset]) == webrtc::H264::kIdr;
        });
    }

    webrtc::CodecSpecificInfo h264_codec_info(webrtc::H264PacketizationMode mode, bool idr) {
        webrtc::CodecSpecificInfo info;
        info.codecType = webrtc::kVideoCodecH264;
        info.codecSpecific.H264.packetization_mode = mode;
        info.codecSpecific.H264.temporal_idx = webrtc::kNoTemporalIdx;
        info.codecSpecific.H264.base_layer_sync = false;
        info.codecSpecific.H264.idr_frame = idr;
        return info;
    }

    void h264_set_qp(webrtc::H264BitstreamParser& parser, webrtc::EncodedImage& image) {
        parser.ParseBitstream(std::span<const uint8_t>(image.data(), image.size()));
        image.qp_ = parser.GetLastSliceQp().value_or(-1);
    }

} // namespace driscord::media::detail
