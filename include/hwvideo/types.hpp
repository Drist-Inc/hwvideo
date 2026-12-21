#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace hwvideo {

    constexpr size_t kCaptureTextureSlots = 8;
    constexpr size_t kEncoderTextureRing = 4;
    constexpr size_t kGpuReadTextures = 8;
    constexpr int kH264DecodeSurfaceMargin = 4;

    // Defensive upper bounds against malformed bitstreams or integer overflows.
    constexpr int kMaxFrameDimension = 16384;
    constexpr size_t kMaxBitstreamBytes = 64u * 1024u * 1024u;
    constexpr double kMinEncoderFps = 1.0;
    constexpr double kMaxEncoderFps = 1000.0;

    constexpr std::chrono::seconds kHardwareInitDeadline{5};
    constexpr std::chrono::seconds kHardwareFrameDeadline{2};
    constexpr uint32_t kEncoderRateBitrateHysteresisPercent = 5;
    constexpr double kEncoderRateFpsHysteresis = 0.5;
    constexpr double kVideoToolboxDataRateLimitFactor = 1.5;
    constexpr int kVideoToolboxFramesInFlight = 4;

    enum class VideoCodec : uint8_t
    {
        Av1,
        H264,
    };

    enum class VideoColor : uint8_t
    {
        Bt709Limited,
        Bt709Full,
        Bt601Limited,
        Bt601Full,
    };

    enum class DecodedVideoFormat : uint8_t
    {
        I420,
        Nv12,
    };

    struct I420FrameView {
        const uint8_t* y = nullptr;
        const uint8_t* u = nullptr;
        const uint8_t* v = nullptr;
        int y_stride = 0;
        int u_stride = 0;
        int v_stride = 0;
        int width = 0;
        int height = 0;
        // Optional lifetime guard keeping plane backing storage alive if an async or
        // deadline-isolated worker thread outlives the synchronous encode() call.
        std::shared_ptr<const void> keep_alive;
    };

    struct Nv12FrameView {
        const uint8_t* y = nullptr;
        const uint8_t* uv = nullptr;
        int y_stride = 0;
        int uv_stride = 0;
        int width = 0;
        int height = 0;
        std::shared_ptr<const void> keep_alive;
    };

    struct DecodedVideoFrameView {
        const uint8_t* y = nullptr;
        const uint8_t* u = nullptr;
        const uint8_t* v = nullptr;
        int y_stride = 0;
        int u_stride = 0;
        int v_stride = 0;
        int width = 0;
        int height = 0;
        int encoded_width = 0;
        int encoded_height = 0;
        uint32_t timestamp = 0;
        int64_t timestamp_us = 0;
        VideoColor color = VideoColor::Bt709Limited;
        DecodedVideoFormat format = DecodedVideoFormat::I420;
        std::shared_ptr<const void> keep_alive;
    };

    struct GpuVideoFrameView;

    enum class GpuFrameBackend : uint8_t
    {
        ReadBackOnly,
        D3d11,
        Vaapi,
        Cuda,
        VideoToolbox,
    };

    class GpuFrame {
    public:
        explicit GpuFrame(GpuFrameBackend backend = GpuFrameBackend::ReadBackOnly) noexcept
            : backend_(backend) {}
        virtual ~GpuFrame() = default;

        [[nodiscard]] GpuFrameBackend backend() const noexcept { return backend_; }
        [[nodiscard]] virtual std::optional<DecodedVideoFrameView> read_back(const GpuVideoFrameView& view) const = 0;

    private:
        GpuFrameBackend backend_;
    };

    struct GpuVideoFrameView {
        std::shared_ptr<const GpuFrame> frame;
        int width = 0;
        int height = 0;
        int encoded_width = 0;
        int encoded_height = 0;
        uint32_t timestamp = 0;
        int64_t timestamp_us = 0;
        VideoColor color = VideoColor::Bt709Limited;

        [[nodiscard]] int texture_width() const noexcept {
            if (width <= 0)
                return 0;
            if (width >= kMaxFrameDimension)
                return kMaxFrameDimension;
            return (width + 1) & ~1;
        }

        [[nodiscard]] int texture_height() const noexcept {
            if (height <= 0)
                return 0;
            if (height >= kMaxFrameDimension)
                return kMaxFrameDimension;
            return (height + 1) & ~1;
        }
    };

    struct VideoEncoderInfo {
        std::string id;
        std::string name;
        bool available = true;
        std::string reason;
    };

    struct DecodeSupport {
        bool av1 = false;
        bool h264 = false;
    };

} // namespace hwvideo
