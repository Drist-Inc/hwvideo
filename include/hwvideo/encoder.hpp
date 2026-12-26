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

    constexpr uint32_t kDrmFormatNv12 = 0x3231564Eu;          // DRM_FORMAT_NV12 ('N','V','1','2')
    constexpr uint64_t kDrmFormatModLinear = 0ULL;            // DRM_FORMAT_MOD_LINEAR
    constexpr uint64_t kDrmFormatModInvalid = 0x00ffffffffffffffULL; // DRM_FORMAT_MOD_INVALID

    struct DmaBufObjectDesc {
        int fd = -1;
        uint64_t size = 0;
        uint64_t modifier = 0;
    };

    struct DmaBufPlaneDesc {
        uint32_t object_index = 0;
        uint32_t offset = 0;
        uint32_t pitch = 0;
    };

    // Linux DRM PRIME DMA-BUF descriptor with explicit separation between DRM objects and planes.
    // All file descriptors are borrowed from `NativeFrameHandle::owner`; `hwvideo` never closes them
    // and retains `owner` for as long as the GPU/driver references the imported surface.
    struct DmaBufFrameDesc {
        uint32_t drm_format = 0;
        int width = 0;
        int height = 0;
        DmaBufObjectDesc objects[4]{};
        uint8_t object_count = 0;
        DmaBufPlaneDesc planes[4]{};
        uint8_t plane_count = 0;
        int acquire_sync_fd = -1;
    };

    // Validates an NV12 DMA-BUF descriptor compatible with FFmpeg/VA-API single-object NV12 import:
    // - DRM_FORMAT_NV12, valid even dimensions in [2, kMaxFrameDimension]
    // - Exactly 1 DRM object (fd >= 0, size > 0) and 2 planes referencing object 0
    // - Valid pitches (>= width) and, for linear/implicit modifiers, checked plane extents within object.size
    [[nodiscard]] inline bool valid_dmabuf_nv12_desc(const DmaBufFrameDesc& desc) noexcept {
        if (desc.drm_format != kDrmFormatNv12 || !valid_frame_dimensions(desc.width, desc.height))
            return false;
        if (desc.object_count != 1 || desc.plane_count != 2)
            return false;
        const auto& obj = desc.objects[0];
        if (obj.fd < 0 || obj.size == 0 || obj.size > std::numeric_limits<uint32_t>::max())
            return false;
        const auto& p0 = desc.planes[0];
        const auto& p1 = desc.planes[1];
        if (p0.object_index != 0 || p1.object_index != 0)
            return false;
        const uint64_t w = static_cast<uint64_t>(desc.width);
        const uint64_t h = static_cast<uint64_t>(desc.height);
        if (p0.pitch < w || p1.pitch < w)
            return false;
        if (obj.modifier == kDrmFormatModLinear || obj.modifier == kDrmFormatModInvalid) {
            const uint64_t y_start = static_cast<uint64_t>(p0.offset);
            const uint64_t y_end = y_start + (h - 1u) * static_cast<uint64_t>(p0.pitch) + w;
            const uint64_t uv_start = static_cast<uint64_t>(p1.offset);
            const uint64_t uv_end = uv_start + (h / 2u - 1u) * static_cast<uint64_t>(p1.pitch) + w;
            if (y_end > obj.size || uv_end > obj.size)
                return false;
            // Disallow overlapping Y and UV plane byte ranges.
            if (!(y_end <= uv_start || uv_end <= y_start))
                return false;
        }
        return true;
    }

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
        // Stored by value so deadline-isolated workers never hold a pointer to caller stack storage.
        std::optional<DmaBufFrameDesc> dmabuf;

        [[nodiscard]] bool valid() const noexcept {
            if (kind == NativeFrameKind::DmaBuf)
                return dmabuf.has_value() && owner != nullptr && valid_dmabuf_nv12_desc(*dmabuf);
            return kind != NativeFrameKind::None && handle != nullptr;
        }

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
                .dmabuf = std::nullopt,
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
                .dmabuf = std::nullopt,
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
                .dmabuf = std::nullopt,
            };
        }

        // Zero-copy Linux DMA-BUF descriptor (copied by value; non-null `owner` MUST retain backing surface & FDs).
        [[nodiscard]] static NativeFrameHandle from_dmabuf(const DmaBufFrameDesc& dmabuf_desc,
                                                           std::shared_ptr<const void> owner) {
            if (!owner || !valid_dmabuf_nv12_desc(dmabuf_desc))
                return NativeFrameHandle{};
            return NativeFrameHandle{
                .kind = NativeFrameKind::DmaBuf,
                .handle = nullptr,
                .pitch = 0,
                .device_ordinal = -1,
                .pool_revision = 0,
                .slot_index = 0,
                .owner = std::move(owner),
                .dmabuf = dmabuf_desc,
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

    enum class HostFrameKind : uint8_t
    {
        None,
        Ambiguous,
        Nv12,
        Bgra,
        I420,
    };

    // Unified host-representation selector used by ResilientEncoder and all EncoderBackends.
    // Exactly one of {nv12, bgra, i420} may be populated, and its dimensions must match frame.{width,height}.
    [[nodiscard]] inline HostFrameKind select_host_frame(const FrameInput& frame) noexcept {
        const int populated = static_cast<int>(frame.nv12.has_value()) + static_cast<int>(frame.bgra.has_value()) +
                              static_cast<int>(frame.i420.has_value());
        if (populated == 0)
            return HostFrameKind::None;
        if (populated > 1)
            return HostFrameKind::Ambiguous;
        if (frame.nv12) {
            return (frame.nv12->width == frame.width && frame.nv12->height == frame.height) ? HostFrameKind::Nv12
                                                                                            : HostFrameKind::None;
        }
        if (frame.bgra) {
            return (frame.bgra->width == frame.width && frame.bgra->height == frame.height) ? HostFrameKind::Bgra
                                                                                            : HostFrameKind::None;
        }
        return (frame.i420->width == frame.width && frame.i420->height == frame.height) ? HostFrameKind::I420
                                                                                        : HostFrameKind::None;
    }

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
