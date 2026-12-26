#include "simd/pixel_convert_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__AARCH64EB__)
#include <arm_neon.h>
#elif defined(HWVIDEO_HAVE_X86_SIMD) && HWVIDEO_HAVE_X86_SIMD
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace hwvideo {
    namespace detail {
        namespace {
            // 64-byte aligned .rodata anchor to prevent cache-line splits on Clang.
            alignas(64) const uint8_t kRodataAnchor[64] = {};

            const SimdOps kScalarOps = {
                .rgb32_to_nv12_row_pair = &rgb32_to_nv12_row_pair_scalar,
                .rgb32_to_nv12_downscale_2x_row_pair = &rgb32_to_nv12_downscale_2x_row_pair_scalar,
                .uv_interleave_row = &uv_interleave_row_scalar,
                .uv_deinterleave_row = &uv_deinterleave_row_scalar,
            };

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__AARCH64EB__)
            inline uint8x8_t neon_eval_channel_8(uint16x8_t c0,
                                                 uint16x8_t c1,
                                                 uint16x8_t c2,
                                                 int16_t k0,
                                                 int16_t k1,
                                                 int16_t k2,
                                                 int16_t bias,
                                                 int16_t lo,
                                                 int16_t hi) noexcept {
                const int16x8_t s0 = vreinterpretq_s16_u16(c0);
                const int16x8_t s1 = vreinterpretq_s16_u16(c1);
                const int16x8_t s2 = vreinterpretq_s16_u16(c2);
                const int32x4_t round = vdupq_n_s32(128);
                int32x4_t acc_lo = vmlal_n_s16(round, vget_low_s16(s0), k0);
                acc_lo = vmlal_n_s16(acc_lo, vget_low_s16(s1), k1);
                acc_lo = vmlal_n_s16(acc_lo, vget_low_s16(s2), k2);
                int32x4_t acc_hi = vmlal_n_s16(round, vget_high_s16(s0), k0);
                acc_hi = vmlal_n_s16(acc_hi, vget_high_s16(s1), k1);
                acc_hi = vmlal_n_s16(acc_hi, vget_high_s16(s2), k2);
                int16x8_t res = vcombine_s16(vshrn_n_s32(acc_lo, 8), vshrn_n_s32(acc_hi, 8));
                res = vaddq_s16(res, vdupq_n_s16(bias));
                res = vmaxq_s16(res, vdupq_n_s16(lo));
                res = vminq_s16(res, vdupq_n_s16(hi));
                return vqmovun_s16(res);
            }

            void rgb32_to_nv12_row_pair_neon(const uint8_t* src0,
                                             const uint8_t* src1,
                                             uint8_t* dst_y0,
                                             uint8_t* dst_y1,
                                             uint8_t* dst_uv,
                                             int width,
                                             const ChannelCoeffs& c) noexcept {
                int x = 0;
                for (; x <= width - 16; x += 16) {
                    const uint8x16x4_t p0 = vld4q_u8(src0 + static_cast<size_t>(x) * 4u);
                    const uint8x16x4_t p1 = vld4q_u8(src1 + static_cast<size_t>(x) * 4u);

                    const uint8x8_t y0_lo = neon_eval_channel_8(vmovl_u8(vget_low_u8(p0.val[0])),
                                                                vmovl_u8(vget_low_u8(p0.val[1])),
                                                                vmovl_u8(vget_low_u8(p0.val[2])),
                                                                c.y_c0, c.y_c1, c.y_c2, c.y_bias, c.y_min, c.y_max);
                    const uint8x8_t y0_hi = neon_eval_channel_8(vmovl_u8(vget_high_u8(p0.val[0])),
                                                                vmovl_u8(vget_high_u8(p0.val[1])),
                                                                vmovl_u8(vget_high_u8(p0.val[2])),
                                                                c.y_c0, c.y_c1, c.y_c2, c.y_bias, c.y_min, c.y_max);
                    vst1q_u8(dst_y0 + x, vcombine_u8(y0_lo, y0_hi));

                    const uint8x8_t y1_lo = neon_eval_channel_8(vmovl_u8(vget_low_u8(p1.val[0])),
                                                                vmovl_u8(vget_low_u8(p1.val[1])),
                                                                vmovl_u8(vget_low_u8(p1.val[2])),
                                                                c.y_c0, c.y_c1, c.y_c2, c.y_bias, c.y_min, c.y_max);
                    const uint8x8_t y1_hi = neon_eval_channel_8(vmovl_u8(vget_high_u8(p1.val[0])),
                                                                vmovl_u8(vget_high_u8(p1.val[1])),
                                                                vmovl_u8(vget_high_u8(p1.val[2])),
                                                                c.y_c0, c.y_c1, c.y_c2, c.y_bias, c.y_min, c.y_max);
                    vst1q_u8(dst_y1 + x, vcombine_u8(y1_lo, y1_hi));

                    const uint16x8_t c0_sum = vaddq_u16(vpaddlq_u8(p0.val[0]), vpaddlq_u8(p1.val[0]));
                    const uint16x8_t c1_sum = vaddq_u16(vpaddlq_u8(p0.val[1]), vpaddlq_u8(p1.val[1]));
                    const uint16x8_t c2_sum = vaddq_u16(vpaddlq_u8(p0.val[2]), vpaddlq_u8(p1.val[2]));
                    const uint16x8_t c0_avg = vrshrq_n_u16(c0_sum, 2);
                    const uint16x8_t c1_avg = vrshrq_n_u16(c1_sum, 2);
                    const uint16x8_t c2_avg = vrshrq_n_u16(c2_sum, 2);

                    const uint8x8_t u8 = neon_eval_channel_8(c0_avg, c1_avg, c2_avg,
                                                             c.u_c0, c.u_c1, c.u_c2, 128, c.uv_min, c.uv_max);
                    const uint8x8_t v8 = neon_eval_channel_8(c0_avg, c1_avg, c2_avg,
                                                             c.v_c0, c.v_c1, c.v_c2, 128, c.uv_min, c.uv_max);
                    uint8x8x2_t uv{};
                    uv.val[0] = u8;
                    uv.val[1] = v8;
                    vst2_u8(dst_uv + x, uv);
                }
                if (x < width) {
                    rgb32_to_nv12_row_pair_scalar(src0 + static_cast<size_t>(x) * 4u,
                                                  src1 + static_cast<size_t>(x) * 4u,
                                                  dst_y0 + x,
                                                  dst_y1 + x,
                                                  dst_uv + x,
                                                  width - x,
                                                  c);
                }
            }

            void rgb32_to_nv12_downscale_2x_row_pair_neon(const uint8_t* src0,
                                                          const uint8_t* src1,
                                                          const uint8_t* src2,
                                                          const uint8_t* src3,
                                                          uint8_t* dst_y0,
                                                          uint8_t* dst_y1,
                                                          uint8_t* dst_uv,
                                                          int dst_width,
                                                          const ChannelCoeffs& c) noexcept {
                int dx = 0;
                for (; dx <= dst_width - 8; dx += 8) {
                    const size_t sx = static_cast<size_t>(dx) * 8u;
                    const uint8x16x4_t p0 = vld4q_u8(src0 + sx);
                    const uint8x16x4_t p1 = vld4q_u8(src1 + sx);
                    const uint8x16x4_t p2 = vld4q_u8(src2 + sx);
                    const uint8x16x4_t p3 = vld4q_u8(src3 + sx);

                    const uint16x8_t d0_c0 = vrshrq_n_u16(vaddq_u16(vpaddlq_u8(p0.val[0]), vpaddlq_u8(p1.val[0])), 2);
                    const uint16x8_t d0_c1 = vrshrq_n_u16(vaddq_u16(vpaddlq_u8(p0.val[1]), vpaddlq_u8(p1.val[1])), 2);
                    const uint16x8_t d0_c2 = vrshrq_n_u16(vaddq_u16(vpaddlq_u8(p0.val[2]), vpaddlq_u8(p1.val[2])), 2);

                    const uint16x8_t d1_c0 = vrshrq_n_u16(vaddq_u16(vpaddlq_u8(p2.val[0]), vpaddlq_u8(p3.val[0])), 2);
                    const uint16x8_t d1_c1 = vrshrq_n_u16(vaddq_u16(vpaddlq_u8(p2.val[1]), vpaddlq_u8(p3.val[1])), 2);
                    const uint16x8_t d1_c2 = vrshrq_n_u16(vaddq_u16(vpaddlq_u8(p2.val[2]), vpaddlq_u8(p3.val[2])), 2);

                    vst1_u8(dst_y0 + dx, neon_eval_channel_8(d0_c0, d0_c1, d0_c2,
                                                             c.y_c0, c.y_c1, c.y_c2, c.y_bias, c.y_min, c.y_max));
                    vst1_u8(dst_y1 + dx, neon_eval_channel_8(d1_c0, d1_c1, d1_c2,
                                                             c.y_c0, c.y_c1, c.y_c2, c.y_bias, c.y_min, c.y_max));

                    const uint16x4_t uv_c0 = vrshr_n_u16(vpadd_u16(vget_low_u16(vaddq_u16(d0_c0, d1_c0)),
                                                                   vget_high_u16(vaddq_u16(d0_c0, d1_c0))),
                                                         2);
                    const uint16x4_t uv_c1 = vrshr_n_u16(vpadd_u16(vget_low_u16(vaddq_u16(d0_c1, d1_c1)),
                                                                   vget_high_u16(vaddq_u16(d0_c1, d1_c1))),
                                                         2);
                    const uint16x4_t uv_c2 = vrshr_n_u16(vpadd_u16(vget_low_u16(vaddq_u16(d0_c2, d1_c2)),
                                                                   vget_high_u16(vaddq_u16(d0_c2, d1_c2))),
                                                         2);
                    const uint16x8_t uv_c0_q = vcombine_u16(uv_c0, uv_c0);
                    const uint16x8_t uv_c1_q = vcombine_u16(uv_c1, uv_c1);
                    const uint16x8_t uv_c2_q = vcombine_u16(uv_c2, uv_c2);
                    const uint8x8_t u8 = neon_eval_channel_8(uv_c0_q, uv_c1_q, uv_c2_q,
                                                             c.u_c0, c.u_c1, c.u_c2, 128, c.uv_min, c.uv_max);
                    const uint8x8_t v8 = neon_eval_channel_8(uv_c0_q, uv_c1_q, uv_c2_q,
                                                             c.v_c0, c.v_c1, c.v_c2, 128, c.uv_min, c.uv_max);
                    uint8x8x2_t uv{};
                    uv.val[0] = u8;
                    uv.val[1] = v8;
                    uint8_t tmp[16];
                    vst2_u8(tmp, uv);
                    std::memcpy(dst_uv + dx, tmp, 8);
                }
                if (dx < dst_width) {
                    const size_t sx = static_cast<size_t>(dx) * 8u;
                    rgb32_to_nv12_downscale_2x_row_pair_scalar(src0 + sx, src1 + sx, src2 + sx, src3 + sx,
                                                               dst_y0 + dx, dst_y1 + dx, dst_uv + dx,
                                                               dst_width - dx, c);
                }
            }

            void uv_interleave_row_neon(const uint8_t* u, const uint8_t* v, uint8_t* uv, int uv_width) noexcept {
                int col = 0;
                for (; col <= uv_width - 16; col += 16) {
                    uint8x16x2_t pair{};
                    pair.val[0] = vld1q_u8(u + col);
                    pair.val[1] = vld1q_u8(v + col);
                    vst2q_u8(uv + static_cast<size_t>(col) * 2u, pair);
                }
                if (col < uv_width)
                    uv_interleave_row_scalar(u + col, v + col, uv + static_cast<size_t>(col) * 2u, uv_width - col);
            }

            void uv_deinterleave_row_neon(const uint8_t* uv, uint8_t* u, uint8_t* v, int uv_width) noexcept {
                int col = 0;
                for (; col <= uv_width - 16; col += 16) {
                    const uint8x16x2_t pair = vld2q_u8(uv + static_cast<size_t>(col) * 2u);
                    vst1q_u8(u + col, pair.val[0]);
                    vst1q_u8(v + col, pair.val[1]);
                }
                if (col < uv_width)
                    uv_deinterleave_row_scalar(uv + static_cast<size_t>(col) * 2u, u + col, v + col, uv_width - col);
            }

            const SimdOps kNeonOps = {
                .rgb32_to_nv12_row_pair = &rgb32_to_nv12_row_pair_neon,
                .rgb32_to_nv12_downscale_2x_row_pair = &rgb32_to_nv12_downscale_2x_row_pair_neon,
                .uv_interleave_row = &uv_interleave_row_neon,
                .uv_deinterleave_row = &uv_deinterleave_row_neon,
            };
#endif

#if defined(HWVIDEO_HAVE_X86_SIMD) && HWVIDEO_HAVE_X86_SIMD
            struct CpuFeatures {
                bool sse2 = false;
                bool sse41 = false;
                bool avx2 = false;
                bool avx512 = false;
            };

            uint64_t read_xcr0() noexcept {
#if defined(_MSC_VER)
                return _xgetbv(0);
#else
                uint32_t eax = 0;
                uint32_t edx = 0;
                __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
                return (static_cast<uint64_t>(edx) << 32) | eax;
#endif
            }

            void cpuid_query(int leaf, int subleaf, uint32_t regs[4]) noexcept {
#if defined(_MSC_VER)
                int raw[4]{};
                __cpuidex(raw, leaf, subleaf);
                for (int i = 0; i < 4; ++i)
                    regs[i] = static_cast<uint32_t>(raw[i]);
#else
                __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#endif
            }

            CpuFeatures detect_x86_features() noexcept {
                CpuFeatures f{};
                uint32_t r0[4]{};
                cpuid_query(0, 0, r0);
                const uint32_t max_leaf = r0[0];
                if (max_leaf < 1)
                    return f;

                uint32_t r1[4]{};
                cpuid_query(1, 0, r1);
                f.sse2 = (r1[3] & (1u << 26)) != 0;
                const bool ssse3 = (r1[2] & (1u << 9)) != 0;
                f.sse41 = f.sse2 && ssse3 && ((r1[2] & (1u << 19)) != 0);

                const bool osxsave = (r1[2] & (1u << 27)) != 0;
                const bool avx = (r1[2] & (1u << 28)) != 0;
                if (osxsave && avx && max_leaf >= 7) {
                    const uint64_t xcr0 = read_xcr0();
                    const bool xmm_ymm_ok = (xcr0 & 0x6u) == 0x6u;
                    const bool zmm_ok = (xcr0 & 0xE6u) == 0xE6u;

                    uint32_t r7[4]{};
                    cpuid_query(7, 0, r7);
#if defined(_MSC_VER)
                    // MSVC /arch:AVX2 may emit BMI1/BMI2; /arch:AVX512 may emit AVX512DQ/CD.
                    constexpr uint32_t kAvx2Mask = (1u << 5) | (1u << 3) | (1u << 8);
                    constexpr uint32_t kAvx512Mask =
                        (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
#else
                    constexpr uint32_t kAvx2Mask = (1u << 5);
                    constexpr uint32_t kAvx512Mask = (1u << 16) | (1u << 30) | (1u << 31);
#endif
                    f.avx2 = f.sse41 && xmm_ymm_ok && ((r7[1] & kAvx2Mask) == kAvx2Mask);
                    f.avx512 = f.avx2 && zmm_ok && ((r7[1] & kAvx512Mask) == kAvx512Mask);
                }
                return f;
            }

            const CpuFeatures& x86_features() noexcept {
                static const CpuFeatures cached = detect_x86_features();
                return cached;
            }
#endif

            SimdBackend detect_active_backend() noexcept {
                (void)kRodataAnchor[0];
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__AARCH64EB__)
                return SimdBackend::Neon;
#elif defined(HWVIDEO_HAVE_X86_SIMD) && HWVIDEO_HAVE_X86_SIMD
                const auto& f = x86_features();
                if (f.avx512)
                    return SimdBackend::Avx512;
                if (f.avx2)
                    return SimdBackend::Avx2;
                if (f.sse41)
                    return SimdBackend::Sse41;
                if (f.sse2)
                    return SimdBackend::Sse2;
                return SimdBackend::Scalar;
#else
                return SimdBackend::Scalar;
#endif
            }

        } // namespace

        const SimdOps& ops_for_backend(SimdBackend backend) noexcept {
            switch (backend) {
#if defined(HWVIDEO_HAVE_X86_SIMD) && HWVIDEO_HAVE_X86_SIMD
            case SimdBackend::Avx512:
                return avx512_ops();
            case SimdBackend::Avx2:
                return avx2_ops();
            case SimdBackend::Sse41:
                return sse41_ops();
            case SimdBackend::Sse2:
                return sse2_ops();
#endif
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__AARCH64EB__)
            case SimdBackend::Neon:
                return kNeonOps;
#endif
            case SimdBackend::Scalar:
            default:
                return kScalarOps;
            }
        }

        bool rgb32_to_nv12_with_backend(SimdBackend backend,
                                        PixelFormat format,
                                        ColorMatrix matrix,
                                        const uint8_t* src,
                                        int src_stride,
                                        uint8_t* dst_y,
                                        int dst_stride_y,
                                        uint8_t* dst_uv,
                                        int dst_stride_uv,
                                        int width,
                                        int height) noexcept {
            if (!src || !dst_y || !dst_uv || !valid_frame_dimensions(width, height))
                return false;
            if (src_stride < width * 4 || dst_stride_y < width || dst_stride_uv < width)
                return false;

            const ChannelCoeffs coeffs = make_channel_coeffs(format, matrix);
            const auto& ops = ops_for_backend(backend);

            for (int y = 0; y < height; y += 2) {
                const uint8_t* s0 = src + static_cast<size_t>(y) * static_cast<size_t>(src_stride);
                const uint8_t* s1 = s0 + static_cast<size_t>(src_stride);
                uint8_t* y0 = dst_y + static_cast<size_t>(y) * static_cast<size_t>(dst_stride_y);
                uint8_t* y1 = y0 + static_cast<size_t>(dst_stride_y);
                uint8_t* uv = dst_uv + static_cast<size_t>(y / 2) * static_cast<size_t>(dst_stride_uv);
                ops.rgb32_to_nv12_row_pair(s0, s1, y0, y1, uv, width, coeffs);
            }
            return true;
        }

        bool rgb32_to_nv12_downscale_2x_with_backend(SimdBackend backend,
                                                     PixelFormat format,
                                                     ColorMatrix matrix,
                                                     const uint8_t* src,
                                                     int src_stride,
                                                     uint8_t* dst_y,
                                                     int dst_stride_y,
                                                     uint8_t* dst_uv,
                                                     int dst_stride_uv,
                                                     int dst_width,
                                                     int dst_height) noexcept {
            if (!src || !dst_y || !dst_uv || !valid_frame_dimensions(dst_width, dst_height))
                return false;
            if (dst_width > kMaxFrameDimension / 2 || dst_height > kMaxFrameDimension / 2)
                return false;
            const int src_width = dst_width * 2;
            if (src_stride < src_width * 4 || dst_stride_y < dst_width || dst_stride_uv < dst_width)
                return false;

            const ChannelCoeffs coeffs = make_channel_coeffs(format, matrix);
            const auto& ops = ops_for_backend(backend);

            for (int dy = 0; dy < dst_height; dy += 2) {
                const uint8_t* s0 = src + static_cast<size_t>(dy * 2) * static_cast<size_t>(src_stride);
                const uint8_t* s1 = s0 + static_cast<size_t>(src_stride);
                const uint8_t* s2 = s1 + static_cast<size_t>(src_stride);
                const uint8_t* s3 = s2 + static_cast<size_t>(src_stride);
                uint8_t* y0 = dst_y + static_cast<size_t>(dy) * static_cast<size_t>(dst_stride_y);
                uint8_t* y1 = y0 + static_cast<size_t>(dst_stride_y);
                uint8_t* uv = dst_uv + static_cast<size_t>(dy / 2) * static_cast<size_t>(dst_stride_uv);
                ops.rgb32_to_nv12_downscale_2x_row_pair(s0, s1, s2, s3, y0, y1, uv, dst_width, coeffs);
            }
            return true;
        }

        bool i420_to_nv12_with_backend(SimdBackend backend,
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
                                       int height) noexcept {
            if (!src_y || !src_u || !src_v || !dst_y || !dst_uv || width <= 0 || height <= 0 ||
                width > kMaxFrameDimension || height > kMaxFrameDimension)
                return false;
            const int uv_width = (width + 1) / 2;
            const int uv_height = (height + 1) / 2;
            if (src_stride_y < width || dst_stride_y < width || src_stride_u < uv_width || src_stride_v < uv_width ||
                dst_stride_uv < uv_width * 2)
                return false;

            for (int row = 0; row < height; ++row) {
                std::memcpy(dst_y + static_cast<size_t>(row) * static_cast<size_t>(dst_stride_y),
                            src_y + static_cast<size_t>(row) * static_cast<size_t>(src_stride_y),
                            static_cast<size_t>(width));
            }

            const auto& ops = ops_for_backend(backend);
            for (int row = 0; row < uv_height; ++row) {
                const uint8_t* u_row = src_u + static_cast<size_t>(row) * static_cast<size_t>(src_stride_u);
                const uint8_t* v_row = src_v + static_cast<size_t>(row) * static_cast<size_t>(src_stride_v);
                uint8_t* uv_row = dst_uv + static_cast<size_t>(row) * static_cast<size_t>(dst_stride_uv);
                ops.uv_interleave_row(u_row, v_row, uv_row, uv_width);
            }
            return true;
        }

        bool nv12_to_i420_with_backend(SimdBackend backend,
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
                                       int height) noexcept {
            if (!src_y || !src_uv || !dst_y || !dst_u || !dst_v || width <= 0 || height <= 0 ||
                width > kMaxFrameDimension || height > kMaxFrameDimension)
                return false;
            const int uv_width = (width + 1) / 2;
            const int uv_height = (height + 1) / 2;
            if (src_stride_y < width || dst_stride_y < width || src_stride_uv < uv_width * 2 || dst_stride_u < uv_width ||
                dst_stride_v < uv_width)
                return false;

            for (int row = 0; row < height; ++row) {
                std::memcpy(dst_y + static_cast<size_t>(row) * static_cast<size_t>(dst_stride_y),
                            src_y + static_cast<size_t>(row) * static_cast<size_t>(src_stride_y),
                            static_cast<size_t>(width));
            }

            const auto& ops = ops_for_backend(backend);
            for (int row = 0; row < uv_height; ++row) {
                const uint8_t* uv_row = src_uv + static_cast<size_t>(row) * static_cast<size_t>(src_stride_uv);
                uint8_t* u_row = dst_u + static_cast<size_t>(row) * static_cast<size_t>(dst_stride_u);
                uint8_t* v_row = dst_v + static_cast<size_t>(row) * static_cast<size_t>(dst_stride_v);
                ops.uv_deinterleave_row(uv_row, u_row, v_row, uv_width);
            }
            return true;
        }
    } // namespace detail

    SimdBackend active_simd_backend() noexcept {
        static const SimdBackend selected = detail::detect_active_backend();
        return selected;
    }

    bool simd_backend_available(SimdBackend backend) noexcept {
        switch (backend) {
        case SimdBackend::Scalar:
            return true;
#if defined(HWVIDEO_HAVE_X86_SIMD) && HWVIDEO_HAVE_X86_SIMD
        case SimdBackend::Sse2:
            return detail::x86_features().sse2;
        case SimdBackend::Sse41:
            return detail::x86_features().sse41;
        case SimdBackend::Avx2:
            return detail::x86_features().avx2;
        case SimdBackend::Avx512:
            return detail::x86_features().avx512;
        case SimdBackend::Neon:
            return false;
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(__AARCH64EB__)
        case SimdBackend::Neon:
            return true;
        default:
            return false;
#else
        default:
            return false;
#endif
        }
        return false;
    }

    const char* simd_backend_name(SimdBackend backend) noexcept {
        switch (backend) {
        case SimdBackend::Scalar:
            return "scalar";
        case SimdBackend::Sse2:
            return "sse2";
        case SimdBackend::Sse41:
            return "sse4.1";
        case SimdBackend::Avx2:
            return "avx2";
        case SimdBackend::Avx512:
            return "avx512";
        case SimdBackend::Neon:
            return "neon";
        }
        return "unknown";
    }

    bool rgb32_to_nv12(PixelFormat format,
                       ColorMatrix matrix,
                       const uint8_t* src,
                       int src_stride,
                       uint8_t* dst_y,
                       int dst_stride_y,
                       uint8_t* dst_uv,
                       int dst_stride_uv,
                       int width,
                       int height) noexcept {
        return detail::rgb32_to_nv12_with_backend(active_simd_backend(),
                                                  format,
                                                  matrix,
                                                  src,
                                                  src_stride,
                                                  dst_y,
                                                  dst_stride_y,
                                                  dst_uv,
                                                  dst_stride_uv,
                                                  width,
                                                  height);
    }

    bool rgb32_to_nv12_downscale_2x(PixelFormat format,
                                    ColorMatrix matrix,
                                    const uint8_t* src,
                                    int src_stride,
                                    uint8_t* dst_y,
                                    int dst_stride_y,
                                    uint8_t* dst_uv,
                                    int dst_stride_uv,
                                    int dst_width,
                                    int dst_height) noexcept {
        return detail::rgb32_to_nv12_downscale_2x_with_backend(active_simd_backend(),
                                                               format,
                                                               matrix,
                                                               src,
                                                               src_stride,
                                                               dst_y,
                                                               dst_stride_y,
                                                               dst_uv,
                                                               dst_stride_uv,
                                                               dst_width,
                                                               dst_height);
    }

    bool rgb32_to_nv12_bilinear(PixelFormat format,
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
                                int dst_height) noexcept {
        if (!src || !dst_y || !dst_uv || src_width <= 0 || src_height <= 0 || src_width > kMaxFrameDimension ||
            src_height > kMaxFrameDimension || !valid_frame_dimensions(dst_width, dst_height))
            return false;
        if (src_stride < src_width * 4 || dst_stride_y < dst_width || dst_stride_uv < dst_width)
            return false;

        if (src_width == dst_width && src_height == dst_height) {
            return rgb32_to_nv12(format, matrix, src, src_stride, dst_y, dst_stride_y, dst_uv, dst_stride_uv,
                                 dst_width, dst_height);
        }
        if (src_width == dst_width * 2 && src_height == dst_height * 2) {
            return rgb32_to_nv12_downscale_2x(format, matrix, src, src_stride, dst_y, dst_stride_y, dst_uv,
                                              dst_stride_uv, dst_width, dst_height);
        }

        // L1-resident 2-row fused bilinear resample + SIMD RGB32 -> NV12.
        // Uses 64-byte aligned stack buffer for widths <= 4096 (<= 32 KiB, fits in L1d).
        constexpr int kStackMaxWidth = 4096;
        alignas(64) uint8_t stack_rows[2 * kStackMaxWidth * 4];
        std::vector<uint8_t> heap_rows;
        uint8_t* row_buf0 = stack_rows;
        uint8_t* row_buf1 = stack_rows + kStackMaxWidth * 4;
        if (dst_width > kStackMaxWidth) {
            try {
                heap_rows.resize(static_cast<size_t>(dst_width) * 8u);
            } catch (...) {
                return false;
            }
            row_buf0 = heap_rows.data();
            row_buf1 = row_buf0 + static_cast<size_t>(dst_width) * 4u;
        }

        // Precompute horizontal 16.16 fixed-point indices and weights (L1-resident).
        alignas(64) int32_t stack_x0[kStackMaxWidth];
        alignas(64) uint16_t stack_fx[kStackMaxWidth];
        std::vector<int32_t> heap_x0;
        std::vector<uint16_t> heap_fx;
        int32_t* x0_lut = stack_x0;
        uint16_t* fx_lut = stack_fx;
        if (dst_width > kStackMaxWidth) {
            try {
                heap_x0.resize(static_cast<size_t>(dst_width));
                heap_fx.resize(static_cast<size_t>(dst_width));
            } catch (...) {
                return false;
            }
            x0_lut = heap_x0.data();
            fx_lut = heap_fx.data();
        }

        const int32_t max_sx = src_width - 1;
        const int32_t max_sy = src_height - 1;

        // Exact center-aligned coordinate computation without accumulated scale rounding error:
        // ideal = ((dx + 0.5) * src_width / dst_width) - 0.5
        //       = ((2*dx + 1) * src_width - dst_width) / (2 * dst_width)
        const int64_t denom_x = 2 * static_cast<int64_t>(dst_width);
        const int64_t denom_y = 2 * static_cast<int64_t>(dst_height);

        for (int dx = 0; dx < dst_width; ++dx) {
            int64_t num = (2 * static_cast<int64_t>(dx) + 1) * static_cast<int64_t>(src_width) - dst_width;
            if (num < 0)
                num = 0;
            const int64_t pos_q8 = (num * 256 + dst_width) / denom_x;
            int32_t ix = static_cast<int32_t>(pos_q8 >> 8);
            uint16_t frac = static_cast<uint16_t>(pos_q8 & 0xFF);
            if (ix >= max_sx) {
                ix = max_sx;
                frac = 0;
            }
            x0_lut[dx] = ix;
            fx_lut[dx] = frac;
        }

        const auto resample_row = [&](int dy, uint8_t* out_row) noexcept {
            int64_t num_y = (2 * static_cast<int64_t>(dy) + 1) * static_cast<int64_t>(src_height) - dst_height;
            if (num_y < 0)
                num_y = 0;
            const int64_t ypos_q8 = (num_y * 256 + dst_height) / denom_y;
            int32_t iy0 = static_cast<int32_t>(ypos_q8 >> 8);
            uint32_t fy = static_cast<uint32_t>(ypos_q8 & 0xFF);
            int32_t iy1 = iy0 + 1;
            if (iy0 >= max_sy) {
                iy0 = max_sy;
                iy1 = max_sy;
                fy = 0;
            }
            const uint32_t inv_fy = 256u - fy;
            const uint8_t* r0 = src + static_cast<size_t>(iy0) * static_cast<size_t>(src_stride);
            const uint8_t* r1 = src + static_cast<size_t>(iy1) * static_cast<size_t>(src_stride);

            for (int dx = 0; dx < dst_width; ++dx) {
                const int32_t ix0 = x0_lut[dx];
                const int32_t ix1 = (ix0 < max_sx) ? (ix0 + 1) : max_sx;
                const uint32_t fx = fx_lut[dx];
                const uint32_t inv_fx = 256u - fx;

                const uint32_t w00 = inv_fx * inv_fy;
                const uint32_t w01 = fx * inv_fy;
                const uint32_t w10 = inv_fx * fy;
                const uint32_t w11 = fx * fy;

                const uint8_t* p00 = r0 + static_cast<size_t>(ix0) * 4u;
                const uint8_t* p01 = r0 + static_cast<size_t>(ix1) * 4u;
                const uint8_t* p10 = r1 + static_cast<size_t>(ix0) * 4u;
                const uint8_t* p11 = r1 + static_cast<size_t>(ix1) * 4u;

                uint8_t* dst = out_row + static_cast<size_t>(dx) * 4u;
                dst[0] = static_cast<uint8_t>((w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0] + 32768u) >> 16);
                dst[1] = static_cast<uint8_t>((w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1] + 32768u) >> 16);
                dst[2] = static_cast<uint8_t>((w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2] + 32768u) >> 16);
                dst[3] = 255;
            }
        };

        const detail::ChannelCoeffs coeffs = detail::make_channel_coeffs(format, matrix);
        const auto& ops = detail::ops_for_backend(active_simd_backend());

        for (int dy = 0; dy < dst_height; dy += 2) {
            resample_row(dy, row_buf0);
            resample_row(dy + 1, row_buf1);
            uint8_t* y0 = dst_y + static_cast<size_t>(dy) * static_cast<size_t>(dst_stride_y);
            uint8_t* y1 = y0 + static_cast<size_t>(dst_stride_y);
            uint8_t* uv = dst_uv + static_cast<size_t>(dy / 2) * static_cast<size_t>(dst_stride_uv);
            ops.rgb32_to_nv12_row_pair(row_buf0, row_buf1, y0, y1, uv, dst_width, coeffs);
        }
        return true;
    }

    bool nv12_copy(const Nv12FrameView& src,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   uint8_t* dst_uv,
                   int dst_stride_uv) noexcept {
        if (!src.y || !src.uv || !dst_y || !dst_uv || !valid_frame_dimensions(src.width, src.height))
            return false;
        if (src.y_stride < src.width || dst_stride_y < src.width || src.uv_stride < src.width ||
            dst_stride_uv < src.width)
            return false;
        for (int row = 0; row < src.height; ++row) {
            std::memcpy(dst_y + static_cast<size_t>(row) * static_cast<size_t>(dst_stride_y),
                        src.y + static_cast<size_t>(row) * static_cast<size_t>(src.y_stride),
                        static_cast<size_t>(src.width));
        }
        const int uv_height = src.height / 2;
        for (int row = 0; row < uv_height; ++row) {
            std::memcpy(dst_uv + static_cast<size_t>(row) * static_cast<size_t>(dst_stride_uv),
                        src.uv + static_cast<size_t>(row) * static_cast<size_t>(src.uv_stride),
                        static_cast<size_t>(src.width));
        }
        return true;
    }

} // namespace hwvideo
