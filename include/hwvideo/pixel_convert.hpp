#pragma once

#include "hwvideo/encoder.hpp"
#include "hwvideo/types.hpp"

#include <cstddef>
#include <cstdint>

namespace hwvideo {

    enum class PixelFormat : uint8_t
    {
        Bgra, // B, G, R, A (or BGRX) in memory order
        Rgba, // R, G, B, A (or RGBX) in memory order
    };

    enum class ColorMatrix : uint8_t
    {
        Bt601Limited,
        Bt709Limited,
        Bt601Full,
        Bt709Full,
    };

    enum class SimdBackend : uint8_t
    {
        Scalar,
        Sse2,
        Sse41,
        Avx2,
        Avx512,
        Neon,
    };

    // Explicitly maps supported VideoColor / EncoderColour matrices.
    // Returns std::nullopt for unsupported color spaces (e.g. BT.2020) rather than silently mis-encoding as BT.709.
    [[nodiscard]] constexpr std::optional<ColorMatrix> color_matrix_from_video_color(VideoColor color) noexcept {
        switch (color) {
        case VideoColor::Bt601Limited:
            return ColorMatrix::Bt601Limited;
        case VideoColor::Bt601Full:
            return ColorMatrix::Bt601Full;
        case VideoColor::Bt709Limited:
            return ColorMatrix::Bt709Limited;
        case VideoColor::Bt709Full:
            return ColorMatrix::Bt709Full;
        case VideoColor::Bt2020Limited:
        case VideoColor::Bt2020Full:
            return std::nullopt;
        }
        return std::nullopt;
    }

    [[nodiscard]] constexpr std::optional<ColorMatrix>
    color_matrix_from_encoder_colour(const EncoderColour& colour) noexcept {
        // ITU-T H.273 matrix coefficients: 1 = BT.709, 5 = BT.470BG (BT.601), 6 = SMPTE 170M (BT.601).
        if (colour.matrix == 5 || colour.matrix == 6)
            return colour.full_range ? ColorMatrix::Bt601Full : ColorMatrix::Bt601Limited;
        if (colour.matrix == 1)
            return colour.full_range ? ColorMatrix::Bt709Full : ColorMatrix::Bt709Limited;
        return std::nullopt;
    }

    // Thread-safe runtime CPU detection (CPUID + XCR0 on x86_64, NEON on ARM64).
    [[nodiscard]] SimdBackend active_simd_backend() noexcept;
    [[nodiscard]] bool simd_backend_available(SimdBackend backend) noexcept;
    [[nodiscard]] const char* simd_backend_name(SimdBackend backend) noexcept;

    // Single-pass fused BGRA/RGBA -> NV12 conversion (2 rows at a time, L1/L2 friendly).
    // Requires even width >= 2, even height >= 2, up to kMaxFrameDimension.
    [[nodiscard]] bool rgb32_to_nv12(PixelFormat format,
                                     ColorMatrix matrix,
                                     const uint8_t* src,
                                     int src_stride,
                                     uint8_t* dst_y,
                                     int dst_stride_y,
                                     uint8_t* dst_uv,
                                     int dst_stride_uv,
                                     int width,
                                     int height) noexcept;

    // Single-pass fused 2x box downscale + BGRA/RGBA -> NV12 conversion.
    // Source dimensions are (dst_width * 2) x (dst_height * 2).
    // Requires even dst_width >= 2, even dst_height >= 2, and source <= kMaxFrameDimension.
    [[nodiscard]] bool rgb32_to_nv12_downscale_2x(PixelFormat format,
                                                  ColorMatrix matrix,
                                                  const uint8_t* src,
                                                  int src_stride,
                                                  uint8_t* dst_y,
                                                  int dst_stride_y,
                                                  uint8_t* dst_uv,
                                                  int dst_stride_uv,
                                                  int dst_width,
                                                  int dst_height) noexcept;

    // Single-pass fused bilinear scale + BGRA/RGBA -> NV12 conversion (no full-frame intermediate).
    // Delegates to rgb32_to_nv12 (1:1) or rgb32_to_nv12_downscale_2x (2:1) when applicable.
    [[nodiscard]] bool rgb32_to_nv12_bilinear(PixelFormat format,
                                              ColorMatrix matrix,
                                              const uint8_t* src,
                                              int src_stride,
                                              int src_width,
                                              int src_height,
                                              uint8_t* dst_y,
                                              int dst_stride_y,
                                              uint8_t* dst_uv,
                                              int dst_stride_uv,
                                              int dst_width,
                                              int dst_height) noexcept;

    // Copies an NV12 frame into destination Y and UV planes with arbitrary valid strides.
    [[nodiscard]] bool nv12_copy(const Nv12FrameView& src,
                                 uint8_t* dst_y,
                                 int dst_stride_y,
                                 uint8_t* dst_uv,
                                 int dst_stride_uv) noexcept;

} // namespace hwvideo
