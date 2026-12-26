#include "tc_internal.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#include <string.h>

extern "C" {

int tc_tile_diff_sse2(const uint8_t* a, uint32_t stride_a,
                      const uint8_t* b, uint32_t stride_b,
                      uint32_t w, uint32_t h) {
    const uint32_t row_bytes = w * 4u;
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* pa = a + (size_t)y * stride_a;
        const uint8_t* pb = b + (size_t)y * stride_b;
        uint32_t x = 0;
        /* 4-accumulator 64-byte unrolled SSE2 diff */
        for (; x + 64u <= row_bytes; x += 64u) {
            __m128i d0 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(pa + x +  0)),
                                       _mm_loadu_si128((const __m128i*)(pb + x +  0)));
            __m128i d1 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(pa + x + 16)),
                                       _mm_loadu_si128((const __m128i*)(pb + x + 16)));
            __m128i d2 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(pa + x + 32)),
                                       _mm_loadu_si128((const __m128i*)(pb + x + 32)));
            __m128i d3 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(pa + x + 48)),
                                       _mm_loadu_si128((const __m128i*)(pb + x + 48)));
            __m128i acc = _mm_or_si128(_mm_or_si128(d0, d1), _mm_or_si128(d2, d3));
            if (_mm_movemask_epi8(_mm_cmpeq_epi8(acc, _mm_setzero_si128())) != 0xFFFF)
                return 1;
        }
        for (; x + 16u <= row_bytes; x += 16u) {
            __m128i d = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(pa + x)),
                                      _mm_loadu_si128((const __m128i*)(pb + x)));
            if (_mm_movemask_epi8(_mm_cmpeq_epi8(d, _mm_setzero_si128())) != 0xFFFF)
                return 1;
        }
        for (; x < row_bytes; ++x) {
            if (pa[x] != pb[x])
                return 1;
        }
    }
    return 0;
}

void tc_diff_row_tiles_sse2(const uint8_t* a, const uint8_t* b,
                            uint32_t width, uint8_t* dirty_row) {
    const uint32_t cols = (width + TC_TILE_SIZE - 1u) / TC_TILE_SIZE;
    const __m128i zero = _mm_setzero_si128();
    for (uint32_t tx = 0; tx < cols; ++tx) {
        if (dirty_row[tx])
            continue;
        const uint32_t x0 = tx * TC_TILE_SIZE;
        const uint32_t tw = (width - x0 < TC_TILE_SIZE) ? (width - x0) : TC_TILE_SIZE;
        const uint32_t nbytes = tw * 4u;
        const uint8_t* pa = a + (size_t)x0 * 4u;
        const uint8_t* pb = b + (size_t)x0 * 4u;
        uint32_t x = 0;
        for (; x + 64u <= nbytes; x += 64u) {
            __m128i d0 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(pa + x +  0)),
                                       _mm_loadu_si128((const __m128i*)(pb + x +  0)));
            __m128i d1 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(pa + x + 16)),
                                       _mm_loadu_si128((const __m128i*)(pb + x + 16)));
            __m128i d2 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(pa + x + 32)),
                                       _mm_loadu_si128((const __m128i*)(pb + x + 32)));
            __m128i d3 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(pa + x + 48)),
                                       _mm_loadu_si128((const __m128i*)(pb + x + 48)));
            __m128i acc = _mm_or_si128(_mm_or_si128(d0, d1), _mm_or_si128(d2, d3));
            if (_mm_movemask_epi8(_mm_cmpeq_epi8(acc, zero)) != 0xFFFF) {
                dirty_row[tx] = 1u;
                goto next_tile;
            }
        }
        for (; x + 16u <= nbytes; x += 16u) {
            __m128i d = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(pa + x)),
                                      _mm_loadu_si128((const __m128i*)(pb + x)));
            if (_mm_movemask_epi8(_mm_cmpeq_epi8(d, zero)) != 0xFFFF) {
                dirty_row[tx] = 1u;
                goto next_tile;
            }
        }
        for (; x < nbytes; ++x) {
            if (pa[x] != pb[x]) { dirty_row[tx] = 1u; break; }
        }
    next_tile:;
    }
}

void tc_bgra_to_ycocgr_sse2(const uint8_t* bgra, uint32_t stride,
                            uint32_t w, uint32_t h,
                            uint8_t* y_out, int16_t* co_out, int16_t* cg_out,
                            uint8_t* a_out, int* all_opaque_out) {
    const __m128i mask_ff = _mm_set1_epi32(0x000000FF);
    __m128i v_alpha_and = _mm_set1_epi16(0x00FF);
    uint8_t scalar_alpha_and = 0xFFu;
    size_t idx = 0;

    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* row = bgra + (size_t)y * stride;
        uint32_t x = 0;
        for (; x + 8u <= w; x += 8u) {
            __m128i p0 = _mm_loadu_si128((const __m128i*)(row + x * 4u));
            __m128i p1 = _mm_loadu_si128((const __m128i*)(row + x * 4u + 16u));

            __m128i vB = _mm_packs_epi32(_mm_and_si128(p0, mask_ff),
                                         _mm_and_si128(p1, mask_ff));
            __m128i vG = _mm_packs_epi32(_mm_and_si128(_mm_srli_epi32(p0, 8), mask_ff),
                                         _mm_and_si128(_mm_srli_epi32(p1, 8), mask_ff));
            __m128i vR = _mm_packs_epi32(_mm_and_si128(_mm_srli_epi32(p0, 16), mask_ff),
                                         _mm_and_si128(_mm_srli_epi32(p1, 16), mask_ff));
            __m128i vA = _mm_packs_epi32(_mm_srli_epi32(p0, 24),
                                         _mm_srli_epi32(p1, 24));
            v_alpha_and = _mm_and_si128(v_alpha_and, vA);

            __m128i vCo = _mm_sub_epi16(vR, vB);
            __m128i vt  = _mm_add_epi16(vB, _mm_srai_epi16(vCo, 1));
            __m128i vCg = _mm_sub_epi16(vG, vt);
            __m128i vY  = _mm_add_epi16(vt, _mm_srai_epi16(vCg, 1));

            __m128i y8 = _mm_packus_epi16(vY, vY);
            _mm_storel_epi64((__m128i*)(y_out + idx), y8);
            _mm_storeu_si128((__m128i*)(co_out + idx), vCo);
            _mm_storeu_si128((__m128i*)(cg_out + idx), vCg);
            if (a_out) {
                __m128i a8 = _mm_packus_epi16(vA, vA);
                _mm_storel_epi64((__m128i*)(a_out + idx), a8);
            }
            idx += 8u;
        }
        for (; x < w; ++x) {
            const int32_t B = row[x * 4u + 0u];
            const int32_t G = row[x * 4u + 1u];
            const int32_t R = row[x * 4u + 2u];
            const uint8_t A = row[x * 4u + 3u];
            scalar_alpha_and &= A;
            const int32_t Co = R - B;
            const int32_t t  = B + (Co >> 1);
            const int32_t Cg = G - t;
            const int32_t Y  = t + (Cg >> 1);
            y_out[idx]  = (uint8_t)Y;
            co_out[idx] = (int16_t)Co;
            cg_out[idx] = (int16_t)Cg;
            if (a_out)
                a_out[idx] = A;
            ++idx;
        }
    }
    if (all_opaque_out) {
        const __m128i eq = _mm_cmpeq_epi16(v_alpha_and, _mm_set1_epi16(0x00FF));
        const int vec_opaque = (_mm_movemask_epi8(eq) == 0xFFFF) ? 1 : 0;
        *all_opaque_out = (vec_opaque && scalar_alpha_and == 0xFFu) ? 1 : 0;
    }
}

void tc_ycocgr_to_bgra_sse2(const uint8_t* y_in, const int16_t* co_in,
                            const int16_t* cg_in, const uint8_t* a_in,
                            int all_opaque, uint32_t w, uint32_t h,
                            uint8_t* bgra_out, uint32_t stride) {
    const __m128i zero = _mm_setzero_si128();
    const __m128i opaque_a = _mm_set1_epi16(0x00FF);
    size_t idx = 0;

    for (uint32_t y = 0; y < h; ++y) {
        uint8_t* row = bgra_out + (size_t)y * stride;
        uint32_t x = 0;
        for (; x + 8u <= w; x += 8u) {
            __m128i vY  = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(y_in + idx)), zero);
            __m128i vCo = _mm_loadu_si128((const __m128i*)(co_in + idx));
            __m128i vCg = _mm_loadu_si128((const __m128i*)(cg_in + idx));
            __m128i vA  = (all_opaque || !a_in)
                              ? opaque_a
                              : _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(a_in + idx)), zero);

            __m128i vt = _mm_sub_epi16(vY, _mm_srai_epi16(vCg, 1));
            __m128i vG = _mm_add_epi16(vCg, vt);
            __m128i vB = _mm_sub_epi16(vt, _mm_srai_epi16(vCo, 1));
            __m128i vR = _mm_add_epi16(vB, vCo);

            /* Saturate to [0, 255] so near-lossless chroma shift never wraps */
            const __m128i v255 = _mm_set1_epi16(255);
            vB = _mm_min_epi16(_mm_max_epi16(vB, zero), v255);
            vG = _mm_min_epi16(_mm_max_epi16(vG, zero), v255);
            vR = _mm_min_epi16(_mm_max_epi16(vR, zero), v255);

            __m128i bg16 = _mm_or_si128(vB, _mm_slli_epi16(vG, 8));
            __m128i ra16 = _mm_or_si128(vR, _mm_slli_epi16(vA, 8));
            __m128i out0 = _mm_unpacklo_epi16(bg16, ra16);
            __m128i out1 = _mm_unpackhi_epi16(bg16, ra16);

            _mm_storeu_si128((__m128i*)(row + x * 4u), out0);
            _mm_storeu_si128((__m128i*)(row + x * 4u + 16u), out1);
            idx += 8u;
        }
        for (; x < w; ++x) {
            const int32_t Y  = y_in[idx];
            const int32_t Co = co_in[idx];
            const int32_t Cg = cg_in[idx];
            const uint8_t A  = (all_opaque || !a_in) ? 0xFFu : a_in[idx];
            const int32_t t = Y - (Cg >> 1);
            const int32_t G = Cg + t;
            const int32_t B = t - (Co >> 1);
            const int32_t R = B + Co;
            row[x * 4u + 0u] = (uint8_t)(B < 0 ? 0 : (B > 255 ? 255 : B));
            row[x * 4u + 1u] = (uint8_t)(G < 0 ? 0 : (G > 255 ? 255 : G));
            row[x * 4u + 2u] = (uint8_t)(R < 0 ? 0 : (R > 255 ? 255 : R));
            row[x * 4u + 3u] = A;
            ++idx;
        }
    }
}

} /* extern "C" */
#endif
