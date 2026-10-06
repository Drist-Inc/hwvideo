#pragma once

#include "api/video_codecs/video_encoder.h"

#include <memory>

namespace driscord::media::detail {
    struct NvencApi;
    std::unique_ptr<webrtc::VideoEncoder> create_nvenc_encoder(std::shared_ptr<NvencApi> api, int device);
} // namespace driscord::media::detail
