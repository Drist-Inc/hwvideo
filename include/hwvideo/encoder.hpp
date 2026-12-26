#pragma once

#include "hwvideo/health.hpp"
#include "hwvideo/types.hpp"

#include <cmath>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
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

    [[nodiscard]] inline bool valid_encoder_settings(const EncoderSettings& settings) noexcept {
        return valid_frame_dimensions(settings.width, settings.height) && settings.bitrate > 0 &&
               std::isfinite(settings.fps) && settings.fps >= kMinEncoderFps && settings.fps <= kMaxEncoderFps;
    }

    struct EncodedPacket {
        std::vector<uint8_t> data;
        bool key = false;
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
        DmaBuf,
    };

    struct DmaBufPlaneDesc {
        int fd = -1;
        uint32_t offset = 0;
        uint32_t stride = 0;
    };

    struct DmaBufFrameDesc {
        uint32_t drm_format = 0;
        uint64_t modifier = 0;
        int width = 0;
        int height = 0;
        DmaBufPlaneDesc planes[4]{};
        uint8_t plane_count = 0;
        int acquire_sync_fd = -1;
    };

    struct BgraFrameView {
        const uint8_t* data = nullptr;
        int stride = 0;
        int width = 0;
        int height = 0;
        bool is_rgba = false;
        std::shared_ptr<const void> keep_alive;
    };

    // Tagged handle for zero-copy GPU encoder input.
    // Construct via the named factory methods below to guarantee a valid backend contract:
    // - D3d11Texture:  NV12 ID3D11Texture2D* belonging to the encoder's D3D11 device.
    // - CudaNv12:      2D-pitched NV12 CUdeviceptr on `device_ordinal` with 4-byte aligned `pitch`.
    // - CvPixelBuffer: retained or owner-guarded NV12 CVPixelBufferRef.
    struct NativeFrameHandle {
        NativeFrameKind kind = NativeFrameKind::None;
        const void* handle = nullptr;
        uint32_t pitch = 0;
        int device_ordinal = -1;
        uint64_t pool_revision = 0;
        size_t slot_index = 0;
        std::shared_ptr<const void> owner;

        [[nodiscard]] bool valid() const noexcept { return kind != NativeFrameKind::None && handle != nullptr; }

        [[nodiscard]] static NativeFrameHandle from_d3d11_texture(void* id3d11_texture2d,
                                                                  uint64_t pool_revision = 0,
                                                                  size_t slot_index = 0,
                                                                  std::shared_ptr<const void> owner = {}) {
            return NativeFrameHandle{
                .kind = id3d11_texture2d ? NativeFrameKind::D3d11Texture : NativeFrameKind::None,
                .handle = id3d11_texture2d,
                .pitch = 0,
                .device_ordinal = -1,
                .pool_revision = pool_revision,
                .slot_index = slot_index,
                .owner = std::move(owner),
            };
        }

        [[nodiscard]] static NativeFrameHandle from_cuda_nv12(uintptr_t cu_device_ptr,
                                                              uint32_t pitch,
                                                              int device_ordinal,
                                                              uint64_t pool_revision = 0,
                                                              size_t slot_index = 0,
                                                              std::shared_ptr<const void> owner = {}) {
            const bool ok = cu_device_ptr != 0 && pitch > 0 && (pitch % 4) == 0 && device_ordinal >= 0;
            return NativeFrameHandle{
                .kind = ok ? NativeFrameKind::CudaNv12 : NativeFrameKind::None,
                .handle = ok ? reinterpret_cast<const void*>(cu_device_ptr) : nullptr,
                .pitch = ok ? pitch : 0,
                .device_ordinal = ok ? device_ordinal : -1,
                .pool_revision = pool_revision,
                .slot_index = slot_index,
                .owner = std::move(owner),
            };
        }

        [[nodiscard]] static NativeFrameHandle from_cv_pixel_buffer(const void* cv_pixel_buffer,
                                                                    std::shared_ptr<const void> owner = {}) {
            return NativeFrameHandle{
                .kind = cv_pixel_buffer ? NativeFrameKind::CvPixelBuffer : NativeFrameKind::None,
                .handle = cv_pixel_buffer,
                .pitch = 0,
                .device_ordinal = -1,
                .pool_revision = 0,
                .slot_index = 0,
                .owner = std::move(owner),
            };
        }

        // Zero-copy Linux DMA-BUF descriptor (e.g. NV12 DRM_FORMAT_NV12 = 0x3231564E).
        // `dmabuf_desc` must remain valid for the duration of `encode()` (typically owned via `owner`).
        [[nodiscard]] static NativeFrameHandle from_dmabuf(const DmaBufFrameDesc* dmabuf_desc,
                                                           std::shared_ptr<const void> owner = {}) {
            const bool ok = dmabuf_desc != nullptr && dmabuf_desc->plane_count > 0 && dmabuf_desc->plane_count <= 4 &&
                            valid_frame_dimensions(dmabuf_desc->width, dmabuf_desc->height);
            return NativeFrameHandle{
                .kind = ok ? NativeFrameKind::DmaBuf : NativeFrameKind::None,
                .handle = ok ? dmabuf_desc : nullptr,
                .pitch = 0,
                .device_ordinal = -1,
                .pool_revision = 0,
                .slot_index = 0,
                .owner = std::move(owner),
            };
        }
    };

    struct FrameInput {
        int width = 0;
        int height = 0;
        std::optional<I420FrameView> i420;
        NativeFrameHandle native;
        EncoderColour colour{};
        std::optional<Nv12FrameView> nv12;
        std::optional<BgraFrameView> bgra;
    };

    using EncodedOutput = std::function<void(uint32_t timestamp, std::expected<EncodedPacket, EncoderFault>)>;

    // Hardware encoder backend contract.
    // Asynchronous backends (where `deliver_later()` returns true) must deliver outputs in
    // submission order (zero B-frame reordering) using the submission timestamp provided to
    // `encode()`. Callers using `ResilientEncoder` must supply distinct timestamps for
    // concurrently in-flight frames.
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
