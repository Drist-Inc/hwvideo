#pragma once

#include "hwvideo/encoder.hpp"
#include "hwvideo/health.hpp"

#include <chrono>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <string>

namespace hwvideo {

    struct ResilientEncoderConfig {
        VideoCodec codec = VideoCodec::H264;
        bool h264_main = false;
        int width = 0;
        int height = 0;
        uint32_t start_bitrate_bps = 0;
        uint32_t max_bitrate_bps = 0;
        double max_fps = 30.0;
        std::chrono::milliseconds init_deadline = kHardwareInitDeadline;
        std::chrono::milliseconds frame_deadline = kHardwareFrameDeadline;
    };

    struct EncodedResult {
        EncodedPacket packet;
        uint32_t timestamp = 0;
        int width = 0;
        int height = 0;
    };

    enum class EncodeStatus : uint8_t
    {
        Ok,
        QueuedAsync,
        Paused,
        InvalidInput,
        FallbackSoftware,
    };

    // Pure C++23 resilient hardware encoder wrapper:
    // - Runs backend calls on a dedicated deadline-guarded worker so driver hangs fail over cleanly.
    // - Handles rate-control hysteresis, RateChange::NeedsReopen, dynamic resolution/colour/native changes.
    // - Tracks device_lost and broken health across sessions and enforces requested keyframes.
    class ResilientEncoder final {
    public:
        using PacketCallback = std::function<void(EncodedResult&&)>;
        using DropCallback = std::function<void(uint32_t timestamp)>;

        ResilientEncoder(EncoderBackendFactory factory, std::shared_ptr<HardwareHealth> health = nullptr);
        ~ResilientEncoder();
        ResilientEncoder(const ResilientEncoder&) = delete;
        ResilientEncoder& operator=(const ResilientEncoder&) = delete;

        [[nodiscard]] std::expected<void, EncoderFault> configure(const ResilientEncoderConfig& config);
        void set_callbacks(PacketCallback on_packet, DropCallback on_drop = {});
        [[nodiscard]] EncodeStatus encode(const FrameInput& frame, uint32_t timestamp, bool force_key = false);
        void set_rates(uint32_t bitrate_bps, double fps);
        void release();

        [[nodiscard]] std::string name() const;
        [[nodiscard]] bool trusted_rate_control() const;
        [[nodiscard]] bool failed() const;
        [[nodiscard]] const std::shared_ptr<HardwareHealth>& health() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace hwvideo
