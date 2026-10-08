#pragma once

#include "api/video_codecs/video_encoder_factory.h"

#include <atomic>
#include <expected>
#include <functional>
#include <memory>
#include <string>

namespace driscord::media::detail {
    struct NvencApi;
    using NvencLoader = std::function<std::expected<std::shared_ptr<NvencApi>, std::string>()>;
    std::unique_ptr<webrtc::VideoEncoderFactory>
    create_video_encoder_factory(std::shared_ptr<const std::atomic<bool>> hardware, NvencLoader load);
    std::unique_ptr<webrtc::VideoEncoderFactory> create_video_encoder_factory(std::shared_ptr<NvencApi> api);
} // namespace driscord::media::detail
