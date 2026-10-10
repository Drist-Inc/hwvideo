#pragma once

#include "api/video_codecs/sdp_video_format.h"
#include "api/video_codecs/video_decoder_factory.h"
#include "api/video_codecs/video_encoder_factory.h"

#include <memory>

namespace driscord::media::detail {
    struct NvencApi;
    struct NvencDevice;
    class HardwareEncoding;
    bool mf_encodes(const webrtc::SdpVideoFormat& format);
    bool nvenc_encodes(const NvencDevice& device, const webrtc::SdpVideoFormat& format);
    bool builtin_offers_h264();
    [[nodiscard]] bool prefers_h264_receive(bool hardware_av1, bool hardware_h264);
    [[nodiscard]] bool prefers_h264_receive(HardwareEncoding& hardware);
    void set_decode_resolution(HardwareEncoding& hardware, int width, int height, const void* owner);
    std::unique_ptr<webrtc::VideoEncoderFactory>
    create_video_encoder_factory(std::shared_ptr<HardwareEncoding> hardware);
    std::unique_ptr<webrtc::VideoDecoderFactory>
    create_video_decoder_factory(std::shared_ptr<HardwareEncoding> hardware);
    std::unique_ptr<webrtc::VideoEncoderFactory> create_video_encoder_factory(std::shared_ptr<NvencApi> api);
} // namespace driscord::media::detail
