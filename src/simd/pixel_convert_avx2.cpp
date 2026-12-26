#include "simd/pixel_convert_internal.hpp"

#include <immintrin.h>

namespace hwvideo::detail {
    namespace {
        alignas(64) const uint8_t kAvx2DeinterleaveMask[32] = {
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        };

        inline __m128i avx2_pack16_to_y(const __m256i p0,
                                        const __m256i p1,
                                        const __m256i mask_00ff,
                                        const __m256i k_y_c02,
                                        const __m256i k_y_c10,
                                        const __m256i v_128,
                                        const __m256i v_ybias,
                                        const __m256i v_ymin,
                                        const __m256i v_ymax,
                                        __m256i& out_c02_0,
                                        __m256i& out_c13_0,
                                        __m256i& out_c02_1,
                                        __m256i& out_c13_1) noexcept {
            out_c02_0 = _mm256_and_si256(p0, mask_00ff);
            out_c13_0 = _mm256_srli_epi16(p0, 8);
            out_c02_1 = _mm256_and_si256(p1, mask_00ff);
            out_c13_1 = _mm256_srli_epi16(p1, 8);

            __m256i y0 = _mm256_add_epi32(_mm256_madd_epi16(out_c02_0, k_y_c02), _mm256_madd_epi16(out_c13_0, k_y_c10));
            y0 = _mm256_add_epi32(_mm256_srai_epi32(_mm256_add_epi32(y0, v_128), 8), v_ybias);

            __m256i y1 = _mm256_add_epi32(_mm256_madd_epi16(out_c02_1, k_y_c02), _mm256_madd_epi16(out_c13_1, k_y_c10));
            y1 = _mm256_add_epi32(_mm256_srai_epi32(_mm256_add_epi32(y1, v_128), 8), v_ybias);

            __m256i y16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(y0, y1), 0xD8);
            y16 = _mm256_max_epi16(y16, v_ymin);
            y16 = _mm256_min_epi16(y16, v_ymax);
            return _mm_packus_epi16(_mm256_castsi256_si128(y16), _mm256_extracti128_si256(y16, 1));
        }

        inline __m256i avx2_pair_avg2x2(__m256i a0, __m256i a1, __m256i b0, __m256i b1) noexcept {
            const __m256i v_2 = _mm256_set1_epi16(2);
            __m256i sa = _mm256_add_epi16(a0, a1);
            sa = _mm256_add_epi16(sa, _mm256_srli_epi64(sa, 32));
            sa = _mm256_srli_epi16(_mm256_add_epi16(sa, v_2), 2);

            __m256i sb = _mm256_add_epi16(b0, b1);
            sb = _mm256_add_epi16(sb, _mm256_srli_epi64(sb, 32));
            sb = _mm256_srli_epi16(_mm256_add_epi16(sb, v_2), 2);

            const __m256i combined =
                _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(sa), _mm256_castsi256_ps(sb), 0x88));
            return _mm256_permute4x64_epi64(combined, 0xD8);
        }

        void rgb32_to_nv12_row_pair_avx2(const uint8_t* src0,
                                         const uint8_t* src1,
                                         uint8_t* dst_y0,
                                         uint8_t* dst_y1,
                                         uint8_t* dst_uv,
                                         int width,
                                         const ChannelCoeffs& c) noexcept {
            const __m256i mask_00ff = _mm256_set1_epi16(0x00FF);
            const __m256i k_y_c02 = _mm256_set1_epi32(static_cast<int32_t>(
                (static_cast<uint32_t>(static_cast<uint16_t>(c.y_c2)) << 16) | static_cast<uint16_t>(c.y_c0)));
            const __m256i k_y_c10 = _mm256_set1_epi32(static_cast<int32_t>(static_cast<uint16_t>(c.y_c1)));
            const __m256i k_u_c02 = _mm256_set1_epi32(static_cast<int32_t>(
                (static_cast<uint32_t>(static_cast<uint16_t>(c.u_c2)) << 16) | static_cast<uint16_t>(c.u_c0)));
            const __m256i k_u_c10 = _mm256_set1_epi32(static_cast<int32_t>(static_cast<uint16_t>(c.u_c1)));
            const __m256i k_v_c02 = _mm256_set1_epi32(static_cast<int32_t>(
                (static_cast<uint32_t>(static_cast<uint16_t>(c.v_c2)) << 16) | static_cast<uint16_t>(c.v_c0)));
            const __m256i k_v_c10 = _mm256_set1_epi32(static_cast<int32_t>(static_cast<uint16_t>(c.v_c1)));

            const __m256i v_128 = _mm256_set1_epi32(128);
            const __m256i v_ybias = _mm256_set1_epi32(c.y_bias);
            const __m256i v_ymin = _mm256_set1_epi16(c.y_min);
            const __m256i v_ymax = _mm256_set1_epi16(c.y_max);
            const __m256i v_uvmin = _mm256_set1_epi16(c.uv_min);
            const __m256i v_uvmax = _mm256_set1_epi16(c.uv_max);

            int x = 0;
            for (; x <= width - 16; x += 16) {
                const size_t off = static_cast<size_t>(x) * 4u;
                const __m256i p0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + off));
                const __m256i p0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + off + 32));
                const __m256i p1a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + off));
                const __m256i p1b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + off + 32));

                __m256i r0_c02_a, r0_c13_a, r0_c02_b, r0_c13_b;
                __m256i r1_c02_a, r1_c13_a, r1_c02_b, r1_c13_b;

                const __m128i y0_16 = avx2_pack16_to_y(p0a, p0b, mask_00ff, k_y_c02, k_y_c10, v_128, v_ybias, v_ymin,
                                                       v_ymax, r0_c02_a, r0_c13_a, r0_c02_b, r0_c13_b);
                const __m128i y1_16 = avx2_pack16_to_y(p1a, p1b, mask_00ff, k_y_c02, k_y_c10, v_128, v_ybias, v_ymin,
                                                       v_ymax, r1_c02_a, r1_c13_a, r1_c02_b, r1_c13_b);

                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_y0 + x), y0_16);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_y1 + x), y1_16);

                const __m256i avg_c02 = avx2_pair_avg2x2(r0_c02_a, r1_c02_a, r0_c02_b, r1_c02_b);
                const __m256i avg_c13 = avx2_pair_avg2x2(r0_c13_a, r1_c13_a, r0_c13_b, r1_c13_b);

                __m256i u32 = _mm256_add_epi32(_mm256_madd_epi16(avg_c02, k_u_c02), _mm256_madd_epi16(avg_c13, k_u_c10));
                u32 = _mm256_add_epi32(_mm256_srai_epi32(_mm256_add_epi32(u32, v_128), 8), v_128);

                __m256i v32 = _mm256_add_epi32(_mm256_madd_epi16(avg_c02, k_v_c02), _mm256_madd_epi16(avg_c13, k_v_c10));
                v32 = _mm256_add_epi32(_mm256_srai_epi32(_mm256_add_epi32(v32, v_128), 8), v_128);

                __m256i uv16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(u32, v32), 0xD8);
                uv16 = _mm256_max_epi16(uv16, v_uvmin);
                uv16 = _mm256_min_epi16(uv16, v_uvmax);
                // Low 128-bit: u0..u7 (16-bit), High 128-bit: v0..v7 (16-bit)
                const __m128i uv8 = _mm_packus_epi16(_mm256_castsi256_si128(uv16), _mm256_extracti128_si256(uv16, 1));
                const __m128i interleaved = _mm_unpacklo_epi8(uv8, _mm_srli_si128(uv8, 8));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_uv + x), interleaved);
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

        void rgb32_to_nv12_downscale_2x_row_pair_avx2(const uint8_t* src0,
                                                      const uint8_t* src1,
                                                      const uint8_t* src2,
                                                      const uint8_t* src3,
                                                      uint8_t* dst_y0,
                                                      uint8_t* dst_y1,
                                                      uint8_t* dst_uv,
                                                      int dst_width,
                                                      const ChannelCoeffs& c) noexcept {
            const __m256i mask_00ff = _mm256_set1_epi16(0x00FF);
            const __m256i k_y_c02 = _mm256_set1_epi32(static_cast<int32_t>(
                (static_cast<uint32_t>(static_cast<uint16_t>(c.y_c2)) << 16) | static_cast<uint16_t>(c.y_c0)));
            const __m256i k_y_c10 = _mm256_set1_epi32(static_cast<int32_t>(static_cast<uint16_t>(c.y_c1)));
            const __m256i k_u_c02 = _mm256_set1_epi32(static_cast<int32_t>(
                (static_cast<uint32_t>(static_cast<uint16_t>(c.u_c2)) << 16) | static_cast<uint16_t>(c.u_c0)));
            const __m256i k_u_c10 = _mm256_set1_epi32(static_cast<int32_t>(static_cast<uint16_t>(c.u_c1)));
            const __m256i k_v_c02 = _mm256_set1_epi32(static_cast<int32_t>(
                (static_cast<uint32_t>(static_cast<uint16_t>(c.v_c2)) << 16) | static_cast<uint16_t>(c.v_c0)));
            const __m256i k_v_c10 = _mm256_set1_epi32(static_cast<int32_t>(static_cast<uint16_t>(c.v_c1)));

            const __m256i v_128 = _mm256_set1_epi32(128);
            const __m256i v_ybias = _mm256_set1_epi32(c.y_bias);
            const __m256i v_ymin = _mm256_set1_epi16(c.y_min);
            const __m256i v_ymax = _mm256_set1_epi16(c.y_max);
            const __m256i v_uvmin = _mm256_set1_epi16(c.uv_min);
            const __m256i v_uvmax = _mm256_set1_epi16(c.uv_max);

            const auto load_down2x_8px = [&](const uint8_t* r0, const uint8_t* r1, size_t off,
                                             __m256i& out_c02, __m256i& out_c13) noexcept {
                const __m256i p0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + off));
                const __m256i p0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + off + 32));
                const __m256i p1a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + off));
                const __m256i p1b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + off + 32));
                out_c02 = avx2_pair_avg2x2(_mm256_and_si256(p0a, mask_00ff), _mm256_and_si256(p1a, mask_00ff),
                                           _mm256_and_si256(p0b, mask_00ff), _mm256_and_si256(p1b, mask_00ff));
                out_c13 = avx2_pair_avg2x2(_mm256_srli_epi16(p0a, 8), _mm256_srli_epi16(p1a, 8),
                                           _mm256_srli_epi16(p0b, 8), _mm256_srli_epi16(p1b, 8));
            };

            const auto eval_y16 = [&](__m256i c02_a, __m256i c13_a, __m256i c02_b, __m256i c13_b) noexcept {
                __m256i ya = _mm256_add_epi32(_mm256_madd_epi16(c02_a, k_y_c02), _mm256_madd_epi16(c13_a, k_y_c10));
                ya = _mm256_add_epi32(_mm256_srai_epi32(_mm256_add_epi32(ya, v_128), 8), v_ybias);
                __m256i yb = _mm256_add_epi32(_mm256_madd_epi16(c02_b, k_y_c02), _mm256_madd_epi16(c13_b, k_y_c10));
                yb = _mm256_add_epi32(_mm256_srai_epi32(_mm256_add_epi32(yb, v_128), 8), v_ybias);
                __m256i y16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(ya, yb), 0xD8);
                y16 = _mm256_max_epi16(y16, v_ymin);
                y16 = _mm256_min_epi16(y16, v_ymax);
                return _mm_packus_epi16(_mm256_castsi256_si128(y16), _mm256_extracti128_si256(y16, 1));
            };

            int dx = 0;
            for (; dx <= dst_width - 16; dx += 16) {
                const size_t sx = static_cast<size_t>(dx) * 8u;
                __m256i d0_c02_a, d0_c13_a, d0_c02_b, d0_c13_b;
                __m256i d1_c02_a, d1_c13_a, d1_c02_b, d1_c13_b;

                load_down2x_8px(src0, src1, sx, d0_c02_a, d0_c13_a);
                load_down2x_8px(src0, src1, sx + 64, d0_c02_b, d0_c13_b);
                load_down2x_8px(src2, src3, sx, d1_c02_a, d1_c13_a);
                load_down2x_8px(src2, src3, sx + 64, d1_c02_b, d1_c13_b);

                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_y0 + dx),
                                 eval_y16(d0_c02_a, d0_c13_a, d0_c02_b, d0_c13_b));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_y1 + dx),
                                 eval_y16(d1_c02_a, d1_c13_a, d1_c02_b, d1_c13_b));

                const __m256i avg_c02 = avx2_pair_avg2x2(d0_c02_a, d1_c02_a, d0_c02_b, d1_c02_b);
                const __m256i avg_c13 = avx2_pair_avg2x2(d0_c13_a, d1_c13_a, d0_c13_b, d1_c13_b);

                __m256i u32 = _mm256_add_epi32(_mm256_madd_epi16(avg_c02, k_u_c02), _mm256_madd_epi16(avg_c13, k_u_c10));
                u32 = _mm256_add_epi32(_mm256_srai_epi32(_mm256_add_epi32(u32, v_128), 8), v_128);
                __m256i v32 = _mm256_add_epi32(_mm256_madd_epi16(avg_c02, k_v_c02), _mm256_madd_epi16(avg_c13, k_v_c10));
                v32 = _mm256_add_epi32(_mm256_srai_epi32(_mm256_add_epi32(v32, v_128), 8), v_128);

                __m256i uv16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(u32, v32), 0xD8);
                uv16 = _mm256_max_epi16(uv16, v_uvmin);
                uv16 = _mm256_min_epi16(uv16, v_uvmax);
                const __m128i uv8 = _mm_packus_epi16(_mm256_castsi256_si128(uv16), _mm256_extracti128_si256(uv16, 1));
                const __m128i interleaved = _mm_unpacklo_epi8(uv8, _mm_srli_si128(uv8, 8));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_uv + dx), interleaved);
            }
            if (dx < dst_width) {
                const size_t sx = static_cast<size_t>(dx) * 8u;
                rgb32_to_nv12_downscale_2x_row_pair_scalar(src0 + sx, src1 + sx, src2 + sx, src3 + sx,
                                                           dst_y0 + dx, dst_y1 + dx, dst_uv + dx,
                                                           dst_width - dx, c);
            }
        }

        void uv_interleave_row_avx2(const uint8_t* u, const uint8_t* v, uint8_t* uv, int uv_width) noexcept {
            int col = 0;
            for (; col <= uv_width - 32; col += 32) {
                const __m256i vu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u + col));
                const __m256i vv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v + col));
                const __m256i lo = _mm256_unpacklo_epi8(vu, vv);
                const __m256i hi = _mm256_unpackhi_epi8(vu, vv);
                const __m256i out0 = _mm256_permute2x128_si256(lo, hi, 0x20);
                const __m256i out1 = _mm256_permute2x128_si256(lo, hi, 0x31);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(uv + static_cast<size_t>(col) * 2u), out0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(uv + static_cast<size_t>(col) * 2u + 32), out1);
            }
            if (col < uv_width)
                uv_interleave_row_scalar(u + col, v + col, uv + static_cast<size_t>(col) * 2u, uv_width - col);
        }

        void uv_deinterleave_row_avx2(const uint8_t* uv, uint8_t* u, uint8_t* v, int uv_width) noexcept {
            const __m256i shuf = _mm256_load_si256(reinterpret_cast<const __m256i*>(kAvx2DeinterleaveMask));
            int col = 0;
            for (; col <= uv_width - 32; col += 32) {
                const __m256i p0 = _mm256_shuffle_epi8(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uv + static_cast<size_t>(col) * 2u)), shuf);
                const __m256i p1 = _mm256_shuffle_epi8(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uv + static_cast<size_t>(col) * 2u + 32)),
                    shuf);
                const __m256i u_lanes = _mm256_unpacklo_epi64(p0, p1);
                const __m256i v_lanes = _mm256_unpackhi_epi64(p0, p1);
                // u_lanes: [u0..7, u16..23 | u8..15, u24..31] -> permute4x64(0xD8) => [u0..15 | u16..31]
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(u + col), _mm256_permute4x64_epi64(u_lanes, 0xD8));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(v + col), _mm256_permute4x64_epi64(v_lanes, 0xD8));
            }
            if (col < uv_width)
                uv_deinterleave_row_scalar(uv + static_cast<size_t>(col) * 2u, u + col, v + col, uv_width - col);
        }

        const SimdOps kAvx2Ops = {
            .rgb32_to_nv12_row_pair = &rgb32_to_nv12_row_pair_avx2,
            .rgb32_to_nv12_downscale_2x_row_pair = &rgb32_to_nv12_downscale_2x_row_pair_avx2,
            .uv_interleave_row = &uv_interleave_row_avx2,
            .uv_deinterleave_row = &uv_deinterleave_row_avx2,
        };
    } // namespace

    const SimdOps& avx2_ops() noexcept { return kAvx2Ops; }
} // namespace hwvideo::detail
