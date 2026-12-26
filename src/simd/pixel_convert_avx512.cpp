#include "simd/pixel_convert_internal.hpp"

#include <immintrin.h>

namespace hwvideo::detail {
    namespace {
        alignas(64) const uint8_t kAvx512DeinterleaveMask[64] = {
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        };

        // Permute 32-bit lane indices to gather even-indexed 32-bit words from two ZMM registers
        // in exact linear order: [a[0],a[2],a[4],a[6],a[8],a[10],a[12],a[14], b[0],b[2],...,b[14]].
        alignas(64) const int32_t kAvx512EvenDwordsIdx[16] = {
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
        };

        inline __m128i avx512_eval_y16(const __m512i c02,
                                       const __m512i c13,
                                       const __m512i k_y_c02,
                                       const __m512i k_y_c10,
                                       const __m512i v_128,
                                       const __m512i v_ybias,
                                       const __m512i v_ymin32,
                                       const __m512i v_ymax32) noexcept {
            __m512i y32 = _mm512_add_epi32(_mm512_madd_epi16(c02, k_y_c02), _mm512_madd_epi16(c13, k_y_c10));
            y32 = _mm512_add_epi32(_mm512_srai_epi32(_mm512_add_epi32(y32, v_128), 8), v_ybias);
            y32 = _mm512_max_epi32(y32, v_ymin32);
            y32 = _mm512_min_epi32(y32, v_ymax32);
            return _mm512_cvtusepi32_epi8(y32);
        }

        inline __m512i avx512_pair_avg2x2(__m512i a0,
                                          __m512i a1,
                                          __m512i b0,
                                          __m512i b1,
                                          __m512i even_idx) noexcept {
            const __m512i v_2 = _mm512_set1_epi16(2);
            __m512i sa = _mm512_add_epi16(a0, a1);
            sa = _mm512_add_epi16(sa, _mm512_srli_epi64(sa, 32));
            sa = _mm512_srli_epi16(_mm512_add_epi16(sa, v_2), 2);

            __m512i sb = _mm512_add_epi16(b0, b1);
            sb = _mm512_add_epi16(sb, _mm512_srli_epi64(sb, 32));
            sb = _mm512_srli_epi16(_mm512_add_epi16(sb, v_2), 2);

            return _mm512_permutex2var_epi32(sa, even_idx, sb);
        }

        void rgb32_to_nv12_row_pair_avx512(const uint8_t* src0,
                                           const uint8_t* src1,
                                           uint8_t* dst_y0,
                                           uint8_t* dst_y1,
                                           uint8_t* dst_uv,
                                           int width,
                                           const ChannelCoeffs& c) noexcept {
            const __m512i mask_00ff = _mm512_set1_epi16(0x00FF);
            const __m512i even_idx = _mm512_load_si512(reinterpret_cast<const __m512i*>(kAvx512EvenDwordsIdx));
            const __m512i k_y_c02 = _mm512_set1_epi32(static_cast<int32_t>(
                (static_cast<uint32_t>(static_cast<uint16_t>(c.y_c2)) << 16) | static_cast<uint16_t>(c.y_c0)));
            const __m512i k_y_c10 = _mm512_set1_epi32(static_cast<int32_t>(static_cast<uint16_t>(c.y_c1)));
            const __m512i k_u_c02 = _mm512_set1_epi32(static_cast<int32_t>(
                (static_cast<uint32_t>(static_cast<uint16_t>(c.u_c2)) << 16) | static_cast<uint16_t>(c.u_c0)));
            const __m512i k_u_c10 = _mm512_set1_epi32(static_cast<int32_t>(static_cast<uint16_t>(c.u_c1)));
            const __m512i k_v_c02 = _mm512_set1_epi32(static_cast<int32_t>(
                (static_cast<uint32_t>(static_cast<uint16_t>(c.v_c2)) << 16) | static_cast<uint16_t>(c.v_c0)));
            const __m512i k_v_c10 = _mm512_set1_epi32(static_cast<int32_t>(static_cast<uint16_t>(c.v_c1)));

            const __m512i v_128 = _mm512_set1_epi32(128);
            const __m512i v_ybias = _mm512_set1_epi32(c.y_bias);
            const __m512i v_ymin32 = _mm512_set1_epi32(c.y_min);
            const __m512i v_ymax32 = _mm512_set1_epi32(c.y_max);
            const __m512i v_uvmin32 = _mm512_set1_epi32(c.uv_min);
            const __m512i v_uvmax32 = _mm512_set1_epi32(c.uv_max);

            int x = 0;
            for (; x <= width - 32; x += 32) {
                const size_t off = static_cast<size_t>(x) * 4u;
                const __m512i p0a = _mm512_loadu_si512(src0 + off);
                const __m512i p0b = _mm512_loadu_si512(src0 + off + 64);
                const __m512i p1a = _mm512_loadu_si512(src1 + off);
                const __m512i p1b = _mm512_loadu_si512(src1 + off + 64);

                const __m512i r0_c02_a = _mm512_and_si512(p0a, mask_00ff);
                const __m512i r0_c13_a = _mm512_srli_epi16(p0a, 8);
                const __m512i r0_c02_b = _mm512_and_si512(p0b, mask_00ff);
                const __m512i r0_c13_b = _mm512_srli_epi16(p0b, 8);

                const __m512i r1_c02_a = _mm512_and_si512(p1a, mask_00ff);
                const __m512i r1_c13_a = _mm512_srli_epi16(p1a, 8);
                const __m512i r1_c02_b = _mm512_and_si512(p1b, mask_00ff);
                const __m512i r1_c13_b = _mm512_srli_epi16(p1b, 8);

                const __m128i y0_lo = avx512_eval_y16(r0_c02_a, r0_c13_a, k_y_c02, k_y_c10, v_128, v_ybias, v_ymin32, v_ymax32);
                const __m128i y0_hi = avx512_eval_y16(r0_c02_b, r0_c13_b, k_y_c02, k_y_c10, v_128, v_ybias, v_ymin32, v_ymax32);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y0 + x), _mm256_set_m128i(y0_hi, y0_lo));

                const __m128i y1_lo = avx512_eval_y16(r1_c02_a, r1_c13_a, k_y_c02, k_y_c10, v_128, v_ybias, v_ymin32, v_ymax32);
                const __m128i y1_hi = avx512_eval_y16(r1_c02_b, r1_c13_b, k_y_c02, k_y_c10, v_128, v_ybias, v_ymin32, v_ymax32);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y1 + x), _mm256_set_m128i(y1_hi, y1_lo));

                const __m512i avg_c02 = avx512_pair_avg2x2(r0_c02_a, r1_c02_a, r0_c02_b, r1_c02_b, even_idx);
                const __m512i avg_c13 = avx512_pair_avg2x2(r0_c13_a, r1_c13_a, r0_c13_b, r1_c13_b, even_idx);

                __m512i u32 = _mm512_add_epi32(_mm512_madd_epi16(avg_c02, k_u_c02), _mm512_madd_epi16(avg_c13, k_u_c10));
                u32 = _mm512_add_epi32(_mm512_srai_epi32(_mm512_add_epi32(u32, v_128), 8), v_128);
                u32 = _mm512_min_epi32(_mm512_max_epi32(u32, v_uvmin32), v_uvmax32);

                __m512i v32 = _mm512_add_epi32(_mm512_madd_epi16(avg_c02, k_v_c02), _mm512_madd_epi16(avg_c13, k_v_c10));
                v32 = _mm512_add_epi32(_mm512_srai_epi32(_mm512_add_epi32(v32, v_128), 8), v_128);
                v32 = _mm512_min_epi32(_mm512_max_epi32(v32, v_uvmin32), v_uvmax32);

                const __m128i u8 = _mm512_cvtusepi32_epi8(u32);
                const __m128i v8 = _mm512_cvtusepi32_epi8(v32);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_uv + x), _mm_unpacklo_epi8(u8, v8));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_uv + x + 16), _mm_unpackhi_epi8(u8, v8));
            }
            if (x < width) {
                // Delegate remainder to AVX2 (16-wide) + scalar tail.
                avx2_ops().rgb32_to_nv12_row_pair(src0 + static_cast<size_t>(x) * 4u,
                                                  src1 + static_cast<size_t>(x) * 4u,
                                                  dst_y0 + x,
                                                  dst_y1 + x,
                                                  dst_uv + x,
                                                  width - x,
                                                  c);
            }
        }

        void rgb32_to_nv12_downscale_2x_row_pair_avx512(const uint8_t* src0,
                                                        const uint8_t* src1,
                                                        const uint8_t* src2,
                                                        const uint8_t* src3,
                                                        uint8_t* dst_y0,
                                                        uint8_t* dst_y1,
                                                        uint8_t* dst_uv,
                                                        int dst_width,
                                                        const ChannelCoeffs& c) noexcept {
            const __m512i mask_00ff = _mm512_set1_epi16(0x00FF);
            const __m512i even_idx = _mm512_load_si512(reinterpret_cast<const __m512i*>(kAvx512EvenDwordsIdx));
            const __m512i k_y_c02 = _mm512_set1_epi32(static_cast<int32_t>(
                (static_cast<uint32_t>(static_cast<uint16_t>(c.y_c2)) << 16) | static_cast<uint16_t>(c.y_c0)));
            const __m512i k_y_c10 = _mm512_set1_epi32(static_cast<int32_t>(static_cast<uint16_t>(c.y_c1)));
            const __m512i k_u_c02 = _mm512_set1_epi32(static_cast<int32_t>(
                (static_cast<uint32_t>(static_cast<uint16_t>(c.u_c2)) << 16) | static_cast<uint16_t>(c.u_c0)));
            const __m512i k_u_c10 = _mm512_set1_epi32(static_cast<int32_t>(static_cast<uint16_t>(c.u_c1)));
            const __m512i k_v_c02 = _mm512_set1_epi32(static_cast<int32_t>(
                (static_cast<uint32_t>(static_cast<uint16_t>(c.v_c2)) << 16) | static_cast<uint16_t>(c.v_c0)));
            const __m512i k_v_c10 = _mm512_set1_epi32(static_cast<int32_t>(static_cast<uint16_t>(c.v_c1)));

            const __m512i v_128 = _mm512_set1_epi32(128);
            const __m512i v_ybias = _mm512_set1_epi32(c.y_bias);
            const __m512i v_ymin32 = _mm512_set1_epi32(c.y_min);
            const __m512i v_ymax32 = _mm512_set1_epi32(c.y_max);
            const __m512i v_uvmin32 = _mm512_set1_epi32(c.uv_min);
            const __m512i v_uvmax32 = _mm512_set1_epi32(c.uv_max);

            const auto load_down2x_16px = [&](const uint8_t* r0, const uint8_t* r1, size_t off,
                                              __m512i& out_c02, __m512i& out_c13) noexcept {
                const __m512i p0a = _mm512_loadu_si512(r0 + off);
                const __m512i p0b = _mm512_loadu_si512(r0 + off + 64);
                const __m512i p1a = _mm512_loadu_si512(r1 + off);
                const __m512i p1b = _mm512_loadu_si512(r1 + off + 64);
                out_c02 = avx512_pair_avg2x2(_mm512_and_si512(p0a, mask_00ff), _mm512_and_si512(p1a, mask_00ff),
                                             _mm512_and_si512(p0b, mask_00ff), _mm512_and_si512(p1b, mask_00ff),
                                             even_idx);
                out_c13 = avx512_pair_avg2x2(_mm512_srli_epi16(p0a, 8), _mm512_srli_epi16(p1a, 8),
                                             _mm512_srli_epi16(p0b, 8), _mm512_srli_epi16(p1b, 8), even_idx);
            };

            int dx = 0;
            for (; dx <= dst_width - 32; dx += 32) {
                const size_t sx = static_cast<size_t>(dx) * 8u;
                __m512i d0_c02_a, d0_c13_a, d0_c02_b, d0_c13_b;
                __m512i d1_c02_a, d1_c13_a, d1_c02_b, d1_c13_b;

                load_down2x_16px(src0, src1, sx, d0_c02_a, d0_c13_a);
                load_down2x_16px(src0, src1, sx + 128, d0_c02_b, d0_c13_b);
                load_down2x_16px(src2, src3, sx, d1_c02_a, d1_c13_a);
                load_down2x_16px(src2, src3, sx + 128, d1_c02_b, d1_c13_b);

                const __m128i y0_lo = avx512_eval_y16(d0_c02_a, d0_c13_a, k_y_c02, k_y_c10, v_128, v_ybias, v_ymin32, v_ymax32);
                const __m128i y0_hi = avx512_eval_y16(d0_c02_b, d0_c13_b, k_y_c02, k_y_c10, v_128, v_ybias, v_ymin32, v_ymax32);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y0 + dx), _mm256_set_m128i(y0_hi, y0_lo));

                const __m128i y1_lo = avx512_eval_y16(d1_c02_a, d1_c13_a, k_y_c02, k_y_c10, v_128, v_ybias, v_ymin32, v_ymax32);
                const __m128i y1_hi = avx512_eval_y16(d1_c02_b, d1_c13_b, k_y_c02, k_y_c10, v_128, v_ybias, v_ymin32, v_ymax32);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y1 + dx), _mm256_set_m128i(y1_hi, y1_lo));

                const __m512i avg_c02 = avx512_pair_avg2x2(d0_c02_a, d1_c02_a, d0_c02_b, d1_c02_b, even_idx);
                const __m512i avg_c13 = avx512_pair_avg2x2(d0_c13_a, d1_c13_a, d0_c13_b, d1_c13_b, even_idx);

                __m512i u32 = _mm512_add_epi32(_mm512_madd_epi16(avg_c02, k_u_c02), _mm512_madd_epi16(avg_c13, k_u_c10));
                u32 = _mm512_add_epi32(_mm512_srai_epi32(_mm512_add_epi32(u32, v_128), 8), v_128);
                u32 = _mm512_min_epi32(_mm512_max_epi32(u32, v_uvmin32), v_uvmax32);

                __m512i v32 = _mm512_add_epi32(_mm512_madd_epi16(avg_c02, k_v_c02), _mm512_madd_epi16(avg_c13, k_v_c10));
                v32 = _mm512_add_epi32(_mm512_srai_epi32(_mm512_add_epi32(v32, v_128), 8), v_128);
                v32 = _mm512_min_epi32(_mm512_max_epi32(v32, v_uvmin32), v_uvmax32);

                const __m128i u8 = _mm512_cvtusepi32_epi8(u32);
                const __m128i v8 = _mm512_cvtusepi32_epi8(v32);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_uv + dx), _mm_unpacklo_epi8(u8, v8));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_uv + dx + 16), _mm_unpackhi_epi8(u8, v8));
            }
            if (dx < dst_width) {
                const size_t sx = static_cast<size_t>(dx) * 8u;
                avx2_ops().rgb32_to_nv12_downscale_2x_row_pair(src0 + sx, src1 + sx, src2 + sx, src3 + sx,
                                                               dst_y0 + dx, dst_y1 + dx, dst_uv + dx,
                                                               dst_width - dx, c);
            }
        }

        void uv_interleave_row_avx512(const uint8_t* u, const uint8_t* v, uint8_t* uv, int uv_width) noexcept {
            int col = 0;
            for (; col <= uv_width - 64; col += 64) {
                const __m512i vu = _mm512_loadu_si512(u + col);
                const __m512i vv = _mm512_loadu_si512(v + col);
                const __m512i lo = _mm512_unpacklo_epi8(vu, vv);
                const __m512i hi = _mm512_unpackhi_epi8(vu, vv);
                // Reorder 128-bit lanes across ZMM: [lo0, hi0, lo1, hi1] and [lo2, hi2, lo3, hi3].
                const __m512i out0 = _mm512_permutex2var_epi64(
                    lo, _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11), hi);
                const __m512i out1 = _mm512_permutex2var_epi64(
                    lo, _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15), hi);
                _mm512_storeu_si512(uv + static_cast<size_t>(col) * 2u, out0);
                _mm512_storeu_si512(uv + static_cast<size_t>(col) * 2u + 64, out1);
            }
            if (col < uv_width)
                avx2_ops().uv_interleave_row(u + col, v + col, uv + static_cast<size_t>(col) * 2u, uv_width - col);
        }

        void uv_deinterleave_row_avx512(const uint8_t* uv, uint8_t* u, uint8_t* v, int uv_width) noexcept {
            const __m512i shuf = _mm512_load_si512(reinterpret_cast<const __m512i*>(kAvx512DeinterleaveMask));
            const __m512i gather_u = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
            const __m512i gather_v = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
            int col = 0;
            for (; col <= uv_width - 64; col += 64) {
                const __m512i p0 = _mm512_shuffle_epi8(_mm512_loadu_si512(uv + static_cast<size_t>(col) * 2u), shuf);
                const __m512i p1 = _mm512_shuffle_epi8(_mm512_loadu_si512(uv + static_cast<size_t>(col) * 2u + 64), shuf);
                _mm512_storeu_si512(u + col, _mm512_permutex2var_epi64(p0, gather_u, p1));
                _mm512_storeu_si512(v + col, _mm512_permutex2var_epi64(p0, gather_v, p1));
            }
            if (col < uv_width)
                avx2_ops().uv_deinterleave_row(uv + static_cast<size_t>(col) * 2u, u + col, v + col, uv_width - col);
        }

        const SimdOps kAvx512Ops = {
            .rgb32_to_nv12_row_pair = &rgb32_to_nv12_row_pair_avx512,
            .rgb32_to_nv12_downscale_2x_row_pair = &rgb32_to_nv12_downscale_2x_row_pair_avx512,
            .uv_interleave_row = &uv_interleave_row_avx512,
            .uv_deinterleave_row = &uv_deinterleave_row_avx512,
        };
    } // namespace

    const SimdOps& avx512_ops() noexcept { return kAvx512Ops; }
} // namespace hwvideo::detail
