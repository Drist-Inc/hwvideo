#pragma once

#include "api/video/encoded_image.h"
#include "api/video/video_frame_buffer.h"
#include <expected>
#include <memory>
#include <string>

namespace driscord::media::detail {
    struct H264Settings {
        int width;
        int height;
        unsigned bitrate;
        unsigned fps;
        bool main_profile;
    };
    struct H264Output {
        webrtc::scoped_refptr<webrtc::EncodedImageBufferInterface> data;
        bool key;
    };
    class PlatformH264Session {
    public:
        virtual ~PlatformH264Session() = default;
        virtual std::expected<void, std::string> open(const H264Settings& settings) = 0;
        virtual std::expected<H264Output, std::string> encode(const webrtc::I420BufferInterface& frame, bool key) = 0;
        virtual void close() = 0;
        virtual std::string name() const = 0;
    };
    std::shared_ptr<PlatformH264Session> create_platform_h264_session(const std::string& id);
} // namespace driscord::media::detail
