#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace hwvideo {

    constexpr size_t kCaptureTextureSlots = 16;
    constexpr size_t kEncoderTextureRing = 4;
    constexpr size_t kGpuReadTextures = 32;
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

    [[nodiscard]] inline constexpr int even_dimension(int value) noexcept {
        if (value <= 0)
            return 0;
        if (value >= kMaxFrameDimension)
            return kMaxFrameDimension;
        return (value + 1) & ~1;
    }

    [[nodiscard]] inline constexpr bool valid_frame_dimensions(int width, int height) noexcept {
        return width >= 2 && height >= 2 && width <= kMaxFrameDimension && height <= kMaxFrameDimension &&
               (width % 2) == 0 && (height % 2) == 0;
    }

    [[nodiscard]] inline double clamp_encoder_fps(double fps) noexcept {
        return std::clamp(std::isfinite(fps) ? fps : kMinEncoderFps, kMinEncoderFps, kMaxEncoderFps);
    }

    [[nodiscard]] inline uint32_t fps_to_millihz(double fps) noexcept {
        return static_cast<uint32_t>(std::llround(clamp_encoder_fps(fps) * 1000.0));
    }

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
        Bt2020Limited,
        Bt2020Full,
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

    struct GpuVideoFrameView;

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

        [[nodiscard]] int chroma_width() const noexcept { return (width + 1) / 2; }
        [[nodiscard]] int chroma_height() const noexcept { return (height + 1) / 2; }

        [[nodiscard]] static DecodedVideoFrameView from_nv12(const GpuVideoFrameView& view,
                                                             const uint8_t* y_plane,
                                                             const uint8_t* uv_plane,
                                                             int y_pitch,
                                                             int uv_pitch,
                                                             int frame_width,
                                                             int frame_height,
                                                             std::shared_ptr<const void> owner) noexcept;
    };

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
        GpuFrame(const GpuFrame&) = delete;
        GpuFrame& operator=(const GpuFrame&) = delete;

        [[nodiscard]] GpuFrameBackend backend() const noexcept { return backend_; }
        // Non-RTTI type identity token verified by platform GpuFrameReader implementations.
        // External subclasses cannot forge an internal backend's private static token address.
        [[nodiscard]] virtual const void* backend_token() const noexcept { return nullptr; }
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

        [[nodiscard]] int texture_width() const noexcept { return even_dimension(width); }
        [[nodiscard]] int texture_height() const noexcept { return even_dimension(height); }
    };

    inline DecodedVideoFrameView DecodedVideoFrameView::from_nv12(const GpuVideoFrameView& view,
                                                                  const uint8_t* y_plane,
                                                                  const uint8_t* uv_plane,
                                                                  int y_pitch,
                                                                  int uv_pitch,
                                                                  int frame_width,
                                                                  int frame_height,
                                                                  std::shared_ptr<const void> owner) noexcept {
        return DecodedVideoFrameView{
            .y = y_plane,
            .u = uv_plane,
            .v = nullptr,
            .y_stride = y_pitch,
            .u_stride = uv_pitch,
            .v_stride = 0,
            .width = frame_width,
            .height = frame_height,
            .encoded_width = view.encoded_width,
            .encoded_height = view.encoded_height,
            .timestamp = view.timestamp,
            .timestamp_us = view.timestamp_us,
            .color = view.color,
            .format = DecodedVideoFormat::Nv12,
            .keep_alive = std::move(owner),
        };
    }

    [[nodiscard]] inline std::optional<DecodedVideoFrameView> read_back(const GpuVideoFrameView& view) {
        return view.frame ? view.frame->read_back(view) : std::nullopt;
    }

    struct VideoEncoderInfo {
        std::string id;
        std::string name;
        bool available = true;
        std::string reason;
    };

    struct DecodeSupport {
        bool av1 = false;
        bool h264 = false;

        bool operator==(const DecodeSupport&) const = default;
    };

} // namespace hwvideo
