#pragma once

#include "media/types.hpp"

#include "api/video/encoded_image.h"
#include "api/video/video_frame_buffer.h"

#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <string>

namespace driscord::media::detail {

    struct EncoderColour {
        int primaries = 1;
        int transfer = 1;
        int matrix = 1;
        bool full_range = false;
        bool operator==(const EncoderColour&) const = default;
    };

    struct EncoderSettings {
        VideoCodec codec;
        bool h264_main;
        int width;
        int height;
        uint32_t bitrate;
        double fps;
        EncoderColour colour;
        bool native;
    };

    struct EncodedFrame {
        webrtc::scoped_refptr<webrtc::EncodedImageBufferInterface> data;
        bool key;
    };

    struct EncoderFault {
        std::string message;
        bool device_lost;
    };

    enum class RateChange
    {
        Applied,
        NeedsReopen
    };

    using EncodedOutput = std::function<void(uint32_t rtp_timestamp, std::expected<EncodedFrame, EncoderFault> frame)>;

    class EncoderBackend {
    public:
        virtual ~EncoderBackend() = default;
        [[nodiscard]] virtual bool native_input(const webrtc::VideoFrameBuffer& buffer) const = 0;
        [[nodiscard]] virtual bool deliver_later(EncodedOutput output) = 0;
        virtual std::expected<void, EncoderFault> open(const EncoderSettings& settings) = 0;
        virtual std::expected<EncodedFrame, EncoderFault>
        encode(const webrtc::VideoFrameBuffer& buffer, uint32_t rtp_timestamp, bool key) = 0;
        virtual std::expected<RateChange, EncoderFault> set_rates(uint32_t bitrate, double fps) = 0;
        virtual void close() = 0;
        virtual void release_resources();
        [[nodiscard]] virtual std::string name() const = 0;
        [[nodiscard]] virtual bool trusted_rate_control() const = 0;
    };

    using EncoderBackendFactory = std::function<std::shared_ptr<EncoderBackend>()>;

} // namespace driscord::media::detail
