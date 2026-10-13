#pragma once

#include "api/video/resolution.h"
#include "api/video/video_frame_buffer.h"
#include "api/video_codecs/sdp_video_format.h"
#include "api/video_codecs/video_decoder.h"

#include <memory>
#include <optional>

namespace driscord::media::detail {
    struct HardwareDevice;
    struct NvdecApi;
    class DecodeResolutionLimit;

    [[nodiscard]] std::optional<webrtc::Resolution> nvdec_source_resolution(const webrtc::VideoFrameBuffer& buffer);

    [[nodiscard]] std::unique_ptr<webrtc::VideoDecoder>
    create_nvdec_decoder(const HardwareDevice& device,
                         const webrtc::SdpVideoFormat& format,
                         std::shared_ptr<const DecodeResolutionLimit> limit = {});
    [[nodiscard]] std::unique_ptr<webrtc::VideoDecoder>
    create_nvdec_decoder(std::shared_ptr<NvdecApi> api,
                         int device,
                         const webrtc::SdpVideoFormat& format,
                         std::shared_ptr<const DecodeResolutionLimit> limit = {});
} // namespace driscord::media::detail
