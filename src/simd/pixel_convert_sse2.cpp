#include "simd/pixel_convert_internal.hpp"

#include <emmintrin.h>

namespace hwvideo::detail {
    namespace {
        alignas(64) const uint8_t kSse2RodataAnchor[64] = {};

        inline __m128i sse2_pack4_to_y(const __m128i p0,
                                       const __m128i p1,
                                       const __m128i mask_00ff,
                                       const __m128i k_y_c02,
                                       const __m128i k_y_c10,
                                       const __m128i v_128,
                                       const __m128i v_ybias,
                                       const __m128i v_ymin,
                                       const __m128i v_ymax,
                                       __m128i& out_c02_0,
                                       __m128i& out_c13_0,
                                       __m128i& out_c02_1,
                                       __m128i& out_c13_1) noexcept {
            out_c02_0 = _mm_and_si128(p0, mask_00ff);
            out_c13_0 = _mm_srli_epi16(p0, 8);
            out_c02_1 = _mm_and_si128(p1, mask_00ff);
            out_c13_1 = _mm_srli_epi16(p1, 8);

            __m128i y0 = _mm_add_epi32(_mm_madd_epi16(out_c02_0, k_y_c02), _mm_madd_epi16(out_c13_0, k_y_c10));
            y0 = _mm_add_epi32(_mm_srai_epi32(_mm_add_epi32(y0, v_128), 8), v_ybias);

            __m128i y1 = _mm_add_epi32(_mm_madd_epi16(out_c02_1, k_y_c02), _mm_madd_epi16(out_c13_1, k_y_c10));
            y1 = _mm_add_epi32(_mm_srai_epi32(_mm_add_epi32(y1, v_128), 8), v_ybias);

            __m128i y16 = _mm_packs_epi32(y0, y1);
            y16 = _mm_max_epi16(y16, v_ymin);
            y16 = _mm_min_epi16(y16, v_ymax);
            return _mm_packus_epi16(y16, y16);
        }

        inline __m128i sse2_pair_avg2x2(__m128i a0, __m128i a1, __m128i b0, __m128i b1) noexcept {
            const __m128i v_2 = _mm_set1_epi16(2);
            __m128i sa = _mm_add_epi16(a0, a1);
            sa = _mm_add_epi16(sa, _mm_srli_epi64(sa, 32));
            sa = _mm_srli_epi16(_mm_add_epi16(sa, v_2), 2);

            __m128i sb = _mm_add_epi16(b0, b1);
            sb = _mm_add_epi16(sb, _mm_srli_epi64(sb, 32));
            sb = _mm_srli_epi16(_mm_add_epi16(sb, v_2), 2);

            return _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(sa), _mm_castsi128_ps(sb), 0x88));
        }

        void rgb32_to_nv12_row_pair_sse2(const uint8_t* src0,
                                         const uint8_t* src1,
                                         uint8_t* dst_y0,
                                         uint8_t* dst_y1,
                                         uint8_t* dst_uv,
                                         int width,
                                         const ChannelCoeffs& c) noexcept {
            (void)kSse2RodataAnchor[0];
            const __m128i mask_00ff = _mm_set1_epi16(0x00FF);
            const __m128i k_y_c02 = _mm_set1_epi32(static_cast<int32_t>(
                (static_cast<uint32_t>(static_cast<uint16_t>(c.y_c2)) << 16) | static_cast<uint16_t>(c.y_c0)));
            const __m128i k_y_c10 = _mm_set1_epi32(static_cast<int32_t>(static_cast<uint16_t>(c.y_c1)));
            const __m128i k_u_c02 = _mm_set1_epi32(static_cast<int32_t>(
                (static_cast<uint32_t>(static_cast<uint16_t>(c.u_c2)) << 16) | static_cast<uint16_t>(c.u_c0)));
            const __m128i k_u_c10 = _mm_set1_epi32(static_cast<int32_t>(static_cast<uint16_t>(c.u_c1)));
            const __m128i k_v_c02 = _mm_set1_epi32(static_cast<int32_t>(
                (static_cast<uint32_t>(static_cast<uint16_t>(c.v_c2)) << 16) | static_cast<uint16_t>(c.v_c0)));
            const __m128i k_v_c10 = _mm_set1_epi32(static_cast<int32_t>(static_cast<uint16_t>(c.v_c1)));

            const __m128i v_128 = _mm_set1_epi32(128);
            const __m128i v_ybias = _mm_set1_epi32(c.y_bias);
            const __m128i v_ymin = _mm_set1_epi16(c.y_min);
            const __m128i v_ymax = _mm_set1_epi16(c.y_max);
            const __m128i v_uvmin = _mm_set1_epi16(c.uv_min);
            const __m128i v_uvmax = _mm_set1_epi16(c.uv_max);

            int x = 0;
            for (; x <= width - 8; x += 8) {
                const size_t off = static_cast<size_t>(x) * 4u;
                const __m128i p0a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src0 + off));
                const __m128i p0b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src0 + off + 16));
                const __m128i p1a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src1 + off));
                const __m128i p1b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src1 + off + 16));

                __m128i r0_c02_a, r0_c13_a, r0_c02_b, r0_c13_b;
                __m128i r1_c02_a, r1_c13_a, r1_c02_b, r1_c13_b;

                const __m128i y0_8 = sse2_pack4_to_y(p0a, p0b, mask_00ff, k_y_c02, k_y_c10, v_128, v_ybias, v_ymin,
                                                     v_ymax, r0_c02_a, r0_c13_a, r0_c02_b, r0_c13_b);
                const __m128i y1_8 = sse2_pack4_to_y(p1a, p1b, mask_00ff, k_y_c02, k_y_c10, v_128, v_ybias, v_ymin,
                                                     v_ymax, r1_c02_a, r1_c13_a, r1_c02_b, r1_c13_b);

                _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_y0 + x), y0_8);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_y1 + x), y1_8);

                const __m128i avg_c02 = sse2_pair_avg2x2(r0_c02_a, r1_c02_a, r0_c02_b, r1_c02_b);
                const __m128i avg_c13 = sse2_pair_avg2x2(r0_c13_a, r1_c13_a, r0_c13_b, r1_c13_b);

                __m128i u32 = _mm_add_epi32(_mm_madd_epi16(avg_c02, k_u_c02), _mm_madd_epi16(avg_c13, k_u_c10));
                u32 = _mm_add_epi32(_mm_srai_epi32(_mm_add_epi32(u32, v_128), 8), v_128);

                __m128i v32 = _mm_add_epi32(_mm_madd_epi16(avg_c02, k_v_c02), _mm_madd_epi16(avg_c13, k_v_c10));
                v32 = _mm_add_epi32(_mm_srai_epi32(_mm_add_epi32(v32, v_128), 8), v_128);

                __m128i uv16 = _mm_packs_epi32(u32, v32);
                uv16 = _mm_max_epi16(uv16, v_uvmin);
                uv16 = _mm_min_epi16(uv16, v_uvmax);
                const __m128i uv8 = _mm_packus_epi16(uv16, uv16);
                // uv8 bytes [0..3] = u0..u3, bytes [4..7] = v0..v3
                const __m128i v_shifted = _mm_srli_epi64(uv8, 32);
                const __m128i interleaved = _mm_unpacklo_epi8(uv8, v_shifted);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_uv + x), interleaved);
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

        void rgb32_to_nv12_downscale_2x_row_pair_sse2(const uint8_t* src0,
                                                      const uint8_t* src1,
                                                      const uint8_t* src2,
                                                      const uint8_t* src3,
                                                      uint8_t* dst_y0,
                                                      uint8_t* dst_y1,
                                                      uint8_t* dst_uv,
                                                      int dst_width,
                                                      const ChannelCoeffs& c) noexcept {
            const __m128i mask_00ff = _mm_set1_epi16(0x00FF);
            const __m128i k_y_c02 = _mm_set1_epi32(static_cast<int32_t>(
                (static_cast<uint32_t>(static_cast<uint16_t>(c.y_c2)) << 16) | static_cast<uint16_t>(c.y_c0)));
            const __m128i k_y_c10 = _mm_set1_epi32(static_cast<int32_t>(static_cast<uint16_t>(c.y_c1)));
            const __m128i k_u_c02 = _mm_set1_epi32(static_cast<int32_t>(
                (static_cast<uint32_t>(static_cast<uint16_t>(c.u_c2)) << 16) | static_cast<uint16_t>(c.u_c0)));
            const __m128i k_u_c10 = _mm_set1_epi32(static_cast<int32_t>(static_cast<uint16_t>(c.u_c1)));
            const __m128i k_v_c02 = _mm_set1_epi32(static_cast<int32_t>(
                (static_cast<uint32_t>(static_cast<uint16_t>(c.v_c2)) << 16) | static_cast<uint16_t>(c.v_c0)));
            const __m128i k_v_c10 = _mm_set1_epi32(static_cast<int32_t>(static_cast<uint16_t>(c.v_c1)));

            const __m128i v_128 = _mm_set1_epi32(128);
            const __m128i v_ybias = _mm_set1_epi32(c.y_bias);
            const __m128i v_ymin = _mm_set1_epi16(c.y_min);
            const __m128i v_ymax = _mm_set1_epi16(c.y_max);
            const __m128i v_uvmin = _mm_set1_epi16(c.uv_min);
            const __m128i v_uvmax = _mm_set1_epi16(c.uv_max);

            const auto load_down2x_4px = [&](const uint8_t* r0, const uint8_t* r1, size_t off,
                                             __m128i& out_c02, __m128i& out_c13) noexcept {
                const __m128i p0a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + off));
                const __m128i p0b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + off + 16));
                const __m128i p1a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1 + off));
                const __m128i p1b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1 + off + 16));
                out_c02 = sse2_pair_avg2x2(_mm_and_si128(p0a, mask_00ff), _mm_and_si128(p1a, mask_00ff),
                                           _mm_and_si128(p0b, mask_00ff), _mm_and_si128(p1b, mask_00ff));
                out_c13 = sse2_pair_avg2x2(_mm_srli_epi16(p0a, 8), _mm_srli_epi16(p1a, 8),
                                           _mm_srli_epi16(p0b, 8), _mm_srli_epi16(p1b, 8));
            };

            int dx = 0;
            for (; dx <= dst_width - 8; dx += 8) {
                const size_t sx = static_cast<size_t>(dx) * 8u;
                __m128i d0_c02_a, d0_c13_a, d0_c02_b, d0_c13_b;
                __m128i d1_c02_a, d1_c13_a, d1_c02_b, d1_c13_b;

                load_down2x_4px(src0, src1, sx, d0_c02_a, d0_c13_a);
                load_down2x_4px(src0, src1, sx + 32, d0_c02_b, d0_c13_b);
                load_down2x_4px(src2, src3, sx, d1_c02_a, d1_c13_a);
                load_down2x_4px(src2, src3, sx + 32, d1_c02_b, d1_c13_b);

                const auto eval_y8 = [&](__m128i c02_a, __m128i c13_a, __m128i c02_b, __m128i c13_b) noexcept {
                    __m128i ya = _mm_add_epi32(_mm_madd_epi16(c02_a, k_y_c02), _mm_madd_epi16(c13_a, k_y_c10));
                    ya = _mm_add_epi32(_mm_srai_epi32(_mm_add_epi32(ya, v_128), 8), v_ybias);
                    __m128i yb = _mm_add_epi32(_mm_madd_epi16(c02_b, k_y_c02), _mm_madd_epi16(c13_b, k_y_c10));
                    yb = _mm_add_epi32(_mm_srai_epi32(_mm_add_epi32(yb, v_128), 8), v_ybias);
                    __m128i y16 = _mm_packs_epi32(ya, yb);
                    y16 = _mm_max_epi16(y16, v_ymin);
                    y16 = _mm_min_epi16(y16, v_ymax);
                    return _mm_packus_epi16(y16, y16);
                };

                _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_y0 + dx),
                                 eval_y8(d0_c02_a, d0_c13_a, d0_c02_b, d0_c13_b));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_y1 + dx),
                                 eval_y8(d1_c02_a, d1_c13_a, d1_c02_b, d1_c13_b));

                const __m128i avg_c02 = sse2_pair_avg2x2(d0_c02_a, d1_c02_a, d0_c02_b, d1_c02_b);
                const __m128i avg_c13 = sse2_pair_avg2x2(d0_c13_a, d1_c13_a, d0_c13_b, d1_c13_b);

                __m128i u32 = _mm_add_epi32(_mm_madd_epi16(avg_c02, k_u_c02), _mm_madd_epi16(avg_c13, k_u_c10));
                u32 = _mm_add_epi32(_mm_srai_epi32(_mm_add_epi32(u32, v_128), 8), v_128);
                __m128i v32 = _mm_add_epi32(_mm_madd_epi16(avg_c02, k_v_c02), _mm_madd_epi16(avg_c13, k_v_c10));
                v32 = _mm_add_epi32(_mm_srai_epi32(_mm_add_epi32(v32, v_128), 8), v_128);

                __m128i uv16 = _mm_packs_epi32(u32, v32);
                uv16 = _mm_max_epi16(uv16, v_uvmin);
                uv16 = _mm_min_epi16(uv16, v_uvmax);
                const __m128i uv8 = _mm_packus_epi16(uv16, uv16);
                const __m128i interleaved = _mm_unpacklo_epi8(uv8, _mm_srli_epi64(uv8, 32));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_uv + dx), interleaved);
            }
            if (dx < dst_width) {
                const size_t sx = static_cast<size_t>(dx) * 8u;
                rgb32_to_nv12_downscale_2x_row_pair_scalar(src0 + sx, src1 + sx, src2 + sx, src3 + sx,
                                                           dst_y0 + dx, dst_y1 + dx, dst_uv + dx,
                                                           dst_width - dx, c);
            }
        }

        void uv_interleave_row_sse2(const uint8_t* u, const uint8_t* v, uint8_t* uv, int uv_width) noexcept {
            int col = 0;
            for (; col <= uv_width - 16; col += 16) {
                const __m128i vu = _mm_loadu_si128(reinterpret_cast<const __m128i*>(u + col));
                const __m128i vv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(v + col));
                const __m128i lo = _mm_unpacklo_epi8(vu, vv);
                const __m128i hi = _mm_unpackhi_epi8(vu, vv);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(uv + static_cast<size_t>(col) * 2u), lo);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(uv + static_cast<size_t>(col) * 2u + 16), hi);
            }
            if (col < uv_width)
                uv_interleave_row_scalar(u + col, v + col, uv + static_cast<size_t>(col) * 2u, uv_width - col);
        }

        void uv_deinterleave_row_sse2(const uint8_t* uv, uint8_t* u, uint8_t* v, int uv_width) noexcept {
            const __m128i mask = _mm_set1_epi16(0x00FF);
            int col = 0;
            for (; col <= uv_width - 16; col += 16) {
                const __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(uv + static_cast<size_t>(col) * 2u));
                const __m128i p1 =
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(uv + static_cast<size_t>(col) * 2u + 16));
                const __m128i u0 = _mm_and_si128(p0, mask);
                const __m128i u1 = _mm_and_si128(p1, mask);
                const __m128i v0 = _mm_srli_epi16(p0, 8);
                const __m128i v1 = _mm_srli_epi16(p1, 8);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(u + col), _mm_packus_epi16(u0, u1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(v + col), _mm_packus_epi16(v0, v1));
            }
            if (col < uv_width)
                uv_deinterleave_row_scalar(uv + static_cast<size_t>(col) * 2u, u + col, v + col, uv_width - col);
        }

        const SimdOps kSse2Ops = {
            .rgb32_to_nv12_row_pair = &rgb32_to_nv12_row_pair_sse2,
            .rgb32_to_nv12_downscale_2x_row_pair = &rgb32_to_nv12_downscale_2x_row_pair_sse2,
            .uv_interleave_row = &uv_interleave_row_sse2,
            .uv_deinterleave_row = &uv_deinterleave_row_sse2,
        };
    } // namespace

    const SimdOps& sse2_ops() noexcept { return kSse2Ops; }
} // namespace hwvideo::detail
