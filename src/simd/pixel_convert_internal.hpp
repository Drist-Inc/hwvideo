#pragma once

#include "hwvideo/pixel_convert.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hwvideo::detail {

    // Fixed-point Q8 color conversion coefficients.
    // For every matrix:
    //   Y = clamp(((yr * R + yg * G + yb * B + 128) >> 8) + y_bias, y_min, y_max)
    //   U = clamp(((ur * R + ug * G + ub * B + 128) >> 8) + 128, uv_min, uv_max)
    //   V = clamp(((vr * R + vg * G + vb * B + 128) >> 8) + 128, uv_min, uv_max)
    // All chroma rows sum to 0 so neutral grays (R == G == B) map to exact U=128, V=128.
    struct alignas(64) MatrixCoeffs {
        int16_t yr;
        int16_t yg;
        int16_t yb;
        int16_t y_bias;
        int16_t ur;
        int16_t ug;
        int16_t ub;
        int16_t vr;
        int16_t vg;
        int16_t vb;
        int16_t y_min;
        int16_t y_max;
        int16_t uv_min;
        int16_t uv_max;
        int16_t pad[18];
    };

    static_assert(sizeof(MatrixCoeffs) == 64);

    // Memory-order coefficients mapped to (c0, c1, c2) where:
    //   BGRA -> c0 = B, c1 = G, c2 = R
    //   RGBA -> c0 = R, c1 = G, c2 = B
    struct alignas(64) ChannelCoeffs {
        int16_t y_c0;
        int16_t y_c2;
        int16_t y_c1;
        int16_t y_bias;
        int16_t u_c0;
        int16_t u_c2;
        int16_t u_c1;
        int16_t v_c0;
        int16_t v_c2;
        int16_t v_c1;
        int16_t y_min;
        int16_t y_max;
        int16_t uv_min;
        int16_t uv_max;
        int16_t pad[18];
    };

    static_assert(sizeof(ChannelCoeffs) == 64);

    inline constexpr MatrixCoeffs kMatrixTable[4] = {
        // Bt601Limited: Y=[16,235], UV=[16,240], yr+yg+yb=220, ur+ug+ub=0, vr+vg+vb=0
        {66, 129, 25, 16, -38, -74, 112, 112, -94, -18, 16, 235, 16, 240, {}},
        // Bt709Limited: Y=[16,235], UV=[16,240], yr+yg+yb=220, ur+ug+ub=0, vr+vg+vb=0
        {47, 157, 16, 16, -26, -86, 112, 112, -102, -10, 16, 235, 16, 240, {}},
        // Bt601Full: Y=[0,255], UV=[0,255], yr+yg+yb=256, ur+ug+ub=0, vr+vg+vb=0
        {77, 150, 29, 0, -43, -84, 127, 127, -106, -21, 0, 255, 0, 255, {}},
        // Bt709Full: Y=[0,255], UV=[0,255], yr+yg+yb=256, ur+ug+ub=0, vr+vg+vb=0
        {54, 183, 19, 0, -29, -98, 127, 127, -115, -12, 0, 255, 0, 255, {}},
    };

    [[nodiscard]] inline ChannelCoeffs make_channel_coeffs(PixelFormat format, ColorMatrix matrix) noexcept {
        const auto& m = kMatrixTable[static_cast<size_t>(matrix) & 3u];
        const bool is_bgra = (format == PixelFormat::Bgra);
        return ChannelCoeffs{
            .y_c0 = is_bgra ? m.yb : m.yr,
            .y_c2 = is_bgra ? m.yr : m.yb,
            .y_c1 = m.yg,
            .y_bias = m.y_bias,
            .u_c0 = is_bgra ? m.ub : m.ur,
            .u_c2 = is_bgra ? m.ur : m.ub,
            .u_c1 = m.ug,
            .v_c0 = is_bgra ? m.vb : m.vr,
            .v_c2 = is_bgra ? m.vr : m.vb,
            .v_c1 = m.vg,
            .y_min = m.y_min,
            .y_max = m.y_max,
            .uv_min = m.uv_min,
            .uv_max = m.uv_max,
            .pad = {},
        };
    }

    [[nodiscard]] inline uint8_t clamp_u8(int32_t v, int32_t lo, int32_t hi) noexcept {
        if (v < lo)
            return static_cast<uint8_t>(lo);
        if (v > hi)
            return static_cast<uint8_t>(hi);
        return static_cast<uint8_t>(v);
    }

    // Scalar 2-row fused RGB32 -> NV12 (used as reference and tail helper).
    inline void rgb32_to_nv12_row_pair_scalar(const uint8_t* src0,
                                              const uint8_t* src1,
                                              uint8_t* dst_y0,
                                              uint8_t* dst_y1,
                                              uint8_t* dst_uv,
                                              int width,
                                              const ChannelCoeffs& c) noexcept {
        for (int x = 0; x < width; x += 2) {
            const uint8_t* p00 = src0 + static_cast<size_t>(x) * 4u;
            const uint8_t* p01 = p00 + 4u;
            const uint8_t* p10 = src1 + static_cast<size_t>(x) * 4u;
            const uint8_t* p11 = p10 + 4u;

            const int32_t y00 = ((c.y_c0 * p00[0] + c.y_c1 * p00[1] + c.y_c2 * p00[2] + 128) >> 8) + c.y_bias;
            const int32_t y01 = ((c.y_c0 * p01[0] + c.y_c1 * p01[1] + c.y_c2 * p01[2] + 128) >> 8) + c.y_bias;
            const int32_t y10 = ((c.y_c0 * p10[0] + c.y_c1 * p10[1] + c.y_c2 * p10[2] + 128) >> 8) + c.y_bias;
            const int32_t y11 = ((c.y_c0 * p11[0] + c.y_c1 * p11[1] + c.y_c2 * p11[2] + 128) >> 8) + c.y_bias;

            dst_y0[x] = clamp_u8(y00, c.y_min, c.y_max);
            dst_y0[x + 1] = clamp_u8(y01, c.y_min, c.y_max);
            dst_y1[x] = clamp_u8(y10, c.y_min, c.y_max);
            dst_y1[x + 1] = clamp_u8(y11, c.y_min, c.y_max);

            const int32_t c0_avg = (static_cast<int32_t>(p00[0]) + p01[0] + p10[0] + p11[0] + 2) >> 2;
            const int32_t c1_avg = (static_cast<int32_t>(p00[1]) + p01[1] + p10[1] + p11[1] + 2) >> 2;
            const int32_t c2_avg = (static_cast<int32_t>(p00[2]) + p01[2] + p10[2] + p11[2] + 2) >> 2;

            const int32_t u = ((c.u_c0 * c0_avg + c.u_c1 * c1_avg + c.u_c2 * c2_avg + 128) >> 8) + 128;
            const int32_t v = ((c.v_c0 * c0_avg + c.v_c1 * c1_avg + c.v_c2 * c2_avg + 128) >> 8) + 128;

            dst_uv[x] = clamp_u8(u, c.uv_min, c.uv_max);
            dst_uv[x + 1] = clamp_u8(v, c.uv_min, c.uv_max);
        }
    }

    // Scalar 4-source-row -> 2-dest-row fused 2x box downscale + NV12.
    inline void rgb32_to_nv12_downscale_2x_row_pair_scalar(const uint8_t* src0,
                                                           const uint8_t* src1,
                                                           const uint8_t* src2,
                                                           const uint8_t* src3,
                                                           uint8_t* dst_y0,
                                                           uint8_t* dst_y1,
                                                           uint8_t* dst_uv,
                                                           int dst_width,
                                                           const ChannelCoeffs& c) noexcept {
        for (int dx = 0; dx < dst_width; dx += 2) {
            const size_t sx = static_cast<size_t>(dx) * 8u;
            const auto avg2x2 = [](const uint8_t* r0, const uint8_t* r1, size_t off, int ch) noexcept -> int32_t {
                return (static_cast<int32_t>(r0[off + ch]) + r0[off + 4u + ch] + r1[off + ch] + r1[off + 4u + ch] +
                        2) >>
                       2;
            };

            const int32_t a00_0 = avg2x2(src0, src1, sx, 0);
            const int32_t a00_1 = avg2x2(src0, src1, sx, 1);
            const int32_t a00_2 = avg2x2(src0, src1, sx, 2);

            const int32_t a01_0 = avg2x2(src0, src1, sx + 8u, 0);
            const int32_t a01_1 = avg2x2(src0, src1, sx + 8u, 1);
            const int32_t a01_2 = avg2x2(src0, src1, sx + 8u, 2);

            const int32_t a10_0 = avg2x2(src2, src3, sx, 0);
            const int32_t a10_1 = avg2x2(src2, src3, sx, 1);
            const int32_t a10_2 = avg2x2(src2, src3, sx, 2);

            const int32_t a11_0 = avg2x2(src2, src3, sx + 8u, 0);
            const int32_t a11_1 = avg2x2(src2, src3, sx + 8u, 1);
            const int32_t a11_2 = avg2x2(src2, src3, sx + 8u, 2);

            dst_y0[dx] = clamp_u8(((c.y_c0 * a00_0 + c.y_c1 * a00_1 + c.y_c2 * a00_2 + 128) >> 8) + c.y_bias,
                                  c.y_min, c.y_max);
            dst_y0[dx + 1] = clamp_u8(((c.y_c0 * a01_0 + c.y_c1 * a01_1 + c.y_c2 * a01_2 + 128) >> 8) + c.y_bias,
                                      c.y_min, c.y_max);
            dst_y1[dx] = clamp_u8(((c.y_c0 * a10_0 + c.y_c1 * a10_1 + c.y_c2 * a10_2 + 128) >> 8) + c.y_bias,
                                  c.y_min, c.y_max);
            dst_y1[dx + 1] = clamp_u8(((c.y_c0 * a11_0 + c.y_c1 * a11_1 + c.y_c2 * a11_2 + 128) >> 8) + c.y_bias,
                                      c.y_min, c.y_max);

            const int32_t c0_uv = (a00_0 + a01_0 + a10_0 + a11_0 + 2) >> 2;
            const int32_t c1_uv = (a00_1 + a01_1 + a10_1 + a11_1 + 2) >> 2;
            const int32_t c2_uv = (a00_2 + a01_2 + a10_2 + a11_2 + 2) >> 2;

            dst_uv[dx] = clamp_u8(((c.u_c0 * c0_uv + c.u_c1 * c1_uv + c.u_c2 * c2_uv + 128) >> 8) + 128,
                                  c.uv_min, c.uv_max);
            dst_uv[dx + 1] = clamp_u8(((c.v_c0 * c0_uv + c.v_c1 * c1_uv + c.v_c2 * c2_uv + 128) >> 8) + 128,
                                      c.uv_min, c.uv_max);
        }
    }

    inline void uv_interleave_row_scalar(const uint8_t* u, const uint8_t* v, uint8_t* uv, int uv_width) noexcept {
        for (int col = 0; col < uv_width; ++col) {
            uv[static_cast<size_t>(col) * 2u] = u[col];
            uv[static_cast<size_t>(col) * 2u + 1u] = v[col];
        }
    }

    inline void uv_deinterleave_row_scalar(const uint8_t* uv, uint8_t* u, uint8_t* v, int uv_width) noexcept {
        for (int col = 0; col < uv_width; ++col) {
            u[col] = uv[static_cast<size_t>(col) * 2u];
            v[col] = uv[static_cast<size_t>(col) * 2u + 1u];
        }
    }

    // Kernel function pointer table per SIMD backend.
    struct SimdOps {
        void (*rgb32_to_nv12_row_pair)(const uint8_t* src0,
                                       const uint8_t* src1,
                                       uint8_t* dst_y0,
                                       uint8_t* dst_y1,
                                       uint8_t* dst_uv,
                                       int width,
                                       const ChannelCoeffs& c) noexcept;
        void (*rgb32_to_nv12_downscale_2x_row_pair)(const uint8_t* src0,
                                                    const uint8_t* src1,
                                                    const uint8_t* src2,
                                                    const uint8_t* src3,
                                                    uint8_t* dst_y0,
                                                    uint8_t* dst_y1,
                                                    uint8_t* dst_uv,
                                                    int dst_width,
                                                    const ChannelCoeffs& c) noexcept;
        void (*uv_interleave_row)(const uint8_t* u, const uint8_t* v, uint8_t* uv, int uv_width) noexcept;
        void (*uv_deinterleave_row)(const uint8_t* uv, uint8_t* u, uint8_t* v, int uv_width) noexcept;
    };

#if defined(HWVIDEO_HAVE_X86_SIMD) && HWVIDEO_HAVE_X86_SIMD
    [[nodiscard]] const SimdOps& sse2_ops() noexcept;
    [[nodiscard]] const SimdOps& sse41_ops() noexcept;
    [[nodiscard]] const SimdOps& avx2_ops() noexcept;
    [[nodiscard]] const SimdOps& avx512_ops() noexcept;
#endif

    // Explicit backend selection (used by RTCD dispatch and differential / guard-page tests).
    [[nodiscard]] const SimdOps& ops_for_backend(SimdBackend backend) noexcept;

    [[nodiscard]] bool rgb32_to_nv12_with_backend(SimdBackend backend,
                                                  PixelFormat format,
                                                  ColorMatrix matrix,
                                                  const uint8_t* src,
                                                  int src_stride,
                                                  uint8_t* dst_y,
                                                  int dst_stride_y,
                                                  uint8_t* dst_uv,
                                                  int dst_stride_uv,
                                                  int width,
                                                  int height) noexcept;

    [[nodiscard]] bool rgb32_to_nv12_downscale_2x_with_backend(SimdBackend backend,
                                                               PixelFormat format,
                                                               ColorMatrix matrix,
                                                               const uint8_t* src,
                                                               int src_stride,
                                                               uint8_t* dst_y,
                                                               int dst_stride_y,
                                                               uint8_t* dst_uv,
                                                               int dst_stride_uv,
                                                               int dst_width,
                                                               int dst_height) noexcept;

    // Callers validate both strides against the visible row width.
    inline void copy_plane(const uint8_t* src, int src_stride, uint8_t* dst, int dst_stride,
                           int width, int height) noexcept {
        if (src_stride == width && dst_stride == width) {
            std::memcpy(dst, src, static_cast<size_t>(width) * height);
            return;
        }
        for (int row = 0; row < height; ++row) {
            const auto r = static_cast<size_t>(row);
            std::memcpy(dst + r * dst_stride, src + r * src_stride, static_cast<size_t>(width));
        }
    }

    [[nodiscard]] bool i420_to_nv12_with_backend(SimdBackend backend,
                                                 const uint8_t* src_y,
                                                 int src_stride_y,
                                                 const uint8_t* src_u,
                                                 int src_stride_u,
                                                 const uint8_t* src_v,
                                                 int src_stride_v,
                                                 uint8_t* dst_y,
                                                 int dst_stride_y,
                                                 uint8_t* dst_uv,
                                                 int dst_stride_uv,
                                                 int width,
                                                 int height) noexcept;

    [[nodiscard]] bool nv12_to_i420_with_backend(SimdBackend backend,
                                                 const uint8_t* src_y,
                                                 int src_stride_y,
                                                 const uint8_t* src_uv,
                                                 int src_stride_uv,
                                                 uint8_t* dst_y,
                                                 int dst_stride_y,
                                                 uint8_t* dst_u,
                                                 int dst_stride_u,
                                                 uint8_t* dst_v,
                                                 int dst_stride_v,
                                                 int width,
                                                 int height) noexcept;

} // namespace hwvideo::detail
