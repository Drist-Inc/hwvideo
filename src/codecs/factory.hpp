#pragma once

#include "api/video_codecs/video_encoder_factory.h"

#include <memory>

namespace driscord::media::detail {
    struct NvencApi;
    std::unique_ptr<webrtc::VideoEncoderFactory> create_video_encoder_factory();
    std::unique_ptr<webrtc::VideoEncoderFactory> create_video_encoder_factory(std::shared_ptr<NvencApi> api);
} // namespace driscord::media::detail
