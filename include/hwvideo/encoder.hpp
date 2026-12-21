#pragma once

#include "hwvideo/types.hpp"

#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace hwvideo {

    struct EncoderColour {
        int primaries = 1; // ITU-T H.273 BT.709
        int transfer = 1;  // BT.709
        int matrix = 1;    // BT.709
        bool full_range = false;

        bool operator==(const EncoderColour&) const = default;
    };

    struct EncoderSettings {
        VideoCodec codec = VideoCodec::H264;
        bool h264_main = false;
        int width = 0;
        int height = 0;
        uint32_t bitrate = 0;
        double fps = 30.0;
        EncoderColour colour{};
        bool native = false;
    };

    struct EncodedPacket {
        std::vector<uint8_t> data;
        bool key = false;
    };

    struct EncoderFault {
        std::string message;
        bool device_lost = false;
    };

    enum class RateChange : uint8_t
    {
        Applied,
        NeedsReopen,
    };

    enum class NativeFrameKind : uint8_t
    {
        None,
        D3d11Texture,
        CudaNv12,
        CvPixelBuffer,
    };

    struct NativeFrameHandle {
        NativeFrameKind kind = NativeFrameKind::None;
        // Opaque platform payload:
        // - D3d11Texture: ID3D11Texture2D* (NV12) or platform-specific descriptor
        // - CudaNv12: pointer to CudaNv12Frame
        // - CvPixelBuffer: CVPixelBufferRef
        const void* handle = nullptr;
        uint32_t pitch = 0;
        int device_ordinal = -1;
        uint64_t pool_revision = 0;
        size_t slot_index = 0;
        std::shared_ptr<const void> owner;

        [[nodiscard]] bool valid() const noexcept { return kind != NativeFrameKind::None && handle != nullptr; }
    };

    struct FrameInput {
        int width = 0;
        int height = 0;
        std::optional<I420FrameView> i420;
        NativeFrameHandle native;
        EncoderColour colour{};
    };

    using EncodedOutput = std::function<void(uint32_t timestamp, std::expected<EncodedPacket, EncoderFault>)>;

    class EncoderBackend {
    public:
        virtual ~EncoderBackend() = default;
        [[nodiscard]] virtual bool native_input(const FrameInput& frame) const = 0;
        virtual bool deliver_later(EncodedOutput output) = 0;
        virtual std::expected<void, EncoderFault> open(const EncoderSettings& settings) = 0;
        virtual std::expected<EncodedPacket, EncoderFault>
        encode(const FrameInput& frame, uint32_t timestamp, bool force_key) = 0;
        virtual std::expected<RateChange, EncoderFault> set_rates(uint32_t bitrate, double fps) = 0;
        virtual void close() = 0;
        virtual void release_resources() { close(); }
        [[nodiscard]] virtual std::string name() const = 0;
        [[nodiscard]] virtual bool trusted_rate_control() const = 0;
    };

    using EncoderBackendFactory = std::function<std::shared_ptr<EncoderBackend>()>;

} // namespace hwvideo
