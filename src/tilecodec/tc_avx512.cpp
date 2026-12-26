#include "tc_internal.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <string.h>

extern "C" {

int tc_tile_diff_avx512(const uint8_t* a, uint32_t stride_a,
                        const uint8_t* b, uint32_t stride_b,
                        uint32_t w, uint32_t h) {
    const uint32_t row_bytes = w * 4u;
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* pa = a + (size_t)y * stride_a;
        const uint8_t* pb = b + (size_t)y * stride_b;
        uint32_t x = 0;
        /* 4-accumulator 256-byte ZMM diff (entire 64-pixel tile row in 1 iter) */
        for (; x + 256u <= row_bytes; x += 256u) {
            __m512i d0 = _mm512_xor_si512(_mm512_loadu_si512(pa + x +   0),
                                          _mm512_loadu_si512(pb + x +   0));
            __m512i d1 = _mm512_xor_si512(_mm512_loadu_si512(pa + x +  64),
                                          _mm512_loadu_si512(pb + x +  64));
            __m512i d2 = _mm512_xor_si512(_mm512_loadu_si512(pa + x + 128),
                                          _mm512_loadu_si512(pb + x + 128));
            __m512i d3 = _mm512_xor_si512(_mm512_loadu_si512(pa + x + 192),
                                          _mm512_loadu_si512(pb + x + 192));
            __m512i acc = _mm512_or_si512(_mm512_or_si512(d0, d1), _mm512_or_si512(d2, d3));
            if (_mm512_test_epi64_mask(acc, acc) != 0)
                return 1;
        }
        /* 64-byte ZMM tail */
        for (; x + 64u <= row_bytes; x += 64u) {
            __m512i d = _mm512_xor_si512(_mm512_loadu_si512(pa + x),
                                         _mm512_loadu_si512(pb + x));
            if (_mm512_test_epi64_mask(d, d) != 0)
                return 1;
        }
        /* 32-byte AVX2 tail */
        for (; x + 32u <= row_bytes; x += 32u) {
            __m256i d = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(pa + x)),
                                         _mm256_loadu_si256((const __m256i*)(pb + x)));
            if (!_mm256_testz_si256(d, d))
                return 1;
        }
        for (; x < row_bytes; ++x) {
            if (pa[x] != pb[x])
                return 1;
        }
    }
    return 0;
}

void tc_diff_row_tiles_avx512(const uint8_t* a, const uint8_t* b,
                              uint32_t width, uint8_t* dirty_row) {
    const uint32_t cols = (width + TC_TILE_SIZE - 1u) / TC_TILE_SIZE;
    for (uint32_t tx = 0; tx < cols; ++tx) {
        if (dirty_row[tx])
            continue;
        const uint32_t x0 = tx * TC_TILE_SIZE;
        const uint32_t tw = (width - x0 < TC_TILE_SIZE) ? (width - x0) : TC_TILE_SIZE;
        const uint32_t nbytes = tw * 4u;
        const uint8_t* pa = a + (size_t)x0 * 4u;
        const uint8_t* pb = b + (size_t)x0 * 4u;
        if (nbytes == 256u) {
            __m512i d0 = _mm512_xor_si512(_mm512_loadu_si512(pa +   0), _mm512_loadu_si512(pb +   0));
            __m512i d1 = _mm512_xor_si512(_mm512_loadu_si512(pa +  64), _mm512_loadu_si512(pb +  64));
            __m512i d2 = _mm512_xor_si512(_mm512_loadu_si512(pa + 128), _mm512_loadu_si512(pb + 128));
            __m512i d3 = _mm512_xor_si512(_mm512_loadu_si512(pa + 192), _mm512_loadu_si512(pb + 192));
            __m512i acc = _mm512_or_si512(_mm512_or_si512(d0, d1), _mm512_or_si512(d2, d3));
            if (_mm512_test_epi64_mask(acc, acc) != 0)
                dirty_row[tx] = 1u;
            continue;
        }
        uint32_t x = 0;
        for (; x + 32u <= nbytes; x += 32u) {
            __m256i d = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(pa + x)),
                                         _mm256_loadu_si256((const __m256i*)(pb + x)));
            if (!_mm256_testz_si256(d, d)) { dirty_row[tx] = 1u; break; }
        }
        if (!dirty_row[tx]) {
            for (; x < nbytes; ++x) {
                if (pa[x] != pb[x]) { dirty_row[tx] = 1u; break; }
            }
        }
    }
}

void tc_bgra_to_ycocgr_avx512(const uint8_t* bgra, uint32_t stride,
                              uint32_t w, uint32_t h,
                              uint8_t* y_out, int16_t* co_out, int16_t* cg_out,
                              uint8_t* a_out, int* all_opaque_out) {
    const __m512i mask_ff = _mm512_set1_epi32(0x000000FF);
    const __m256i mask_ff256 = _mm256_set1_epi32(0x000000FF);
    __m512i v_alpha_and = _mm512_set1_epi16(0x00FF);
    __m256i v_alpha_and256 = _mm256_set1_epi16(0x00FF);
    uint8_t scalar_alpha_and = 0xFFu;
    size_t idx = 0;

    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* row = bgra + (size_t)y * stride;
        uint32_t x = 0;
        /* 32 pixels (128 bytes) per iteration */
        for (; x + 32u <= w; x += 32u) {
            __m512i p0 = _mm512_loadu_si512(row + x * 4u);
            __m512i p1 = _mm512_loadu_si512(row + x * 4u + 64u);

            __m512i vB = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm512_cvtepi32_epi16(_mm512_and_si512(p0, mask_ff))),
                _mm512_cvtepi32_epi16(_mm512_and_si512(p1, mask_ff)), 1);
            __m512i vG = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm512_cvtepi32_epi16(_mm512_and_si512(_mm512_srli_epi32(p0, 8), mask_ff))),
                _mm512_cvtepi32_epi16(_mm512_and_si512(_mm512_srli_epi32(p1, 8), mask_ff)), 1);
            __m512i vR = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm512_cvtepi32_epi16(_mm512_and_si512(_mm512_srli_epi32(p0, 16), mask_ff))),
                _mm512_cvtepi32_epi16(_mm512_and_si512(_mm512_srli_epi32(p1, 16), mask_ff)), 1);
            __m512i vA = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm512_cvtepi32_epi16(_mm512_srli_epi32(p0, 24))),
                _mm512_cvtepi32_epi16(_mm512_srli_epi32(p1, 24)), 1);
            v_alpha_and = _mm512_and_si512(v_alpha_and, vA);

            __m512i vCo = _mm512_sub_epi16(vR, vB);
            __m512i vt  = _mm512_add_epi16(vB, _mm512_srai_epi16(vCo, 1));
            __m512i vCg = _mm512_sub_epi16(vG, vt);
            __m512i vY  = _mm512_add_epi16(vt, _mm512_srai_epi16(vCg, 1));

            _mm256_storeu_si256((__m256i*)(y_out + idx), _mm512_cvtepi16_epi8(vY));
            _mm512_storeu_si512(co_out + idx, vCo);
            _mm512_storeu_si512(cg_out + idx, vCg);
            if (a_out)
                _mm256_storeu_si256((__m256i*)(a_out + idx), _mm512_cvtepi16_epi8(vA));
            idx += 32u;
        }
        /* 16-pixel AVX2 tail (per simd-perf rule) */
        for (; x + 16u <= w; x += 16u) {
            __m256i p0 = _mm256_loadu_si256((const __m256i*)(row + x * 4u));
            __m256i p1 = _mm256_loadu_si256((const __m256i*)(row + x * 4u + 32u));
            __m256i vB = _mm256_permute4x64_epi64(
                _mm256_packs_epi32(_mm256_and_si256(p0, mask_ff256), _mm256_and_si256(p1, mask_ff256)), 0xD8);
            __m256i vG = _mm256_permute4x64_epi64(
                _mm256_packs_epi32(_mm256_and_si256(_mm256_srli_epi32(p0, 8), mask_ff256),
                                   _mm256_and_si256(_mm256_srli_epi32(p1, 8), mask_ff256)), 0xD8);
            __m256i vR = _mm256_permute4x64_epi64(
                _mm256_packs_epi32(_mm256_and_si256(_mm256_srli_epi32(p0, 16), mask_ff256),
                                   _mm256_and_si256(_mm256_srli_epi32(p1, 16), mask_ff256)), 0xD8);
            __m256i vA = _mm256_permute4x64_epi64(
                _mm256_packs_epi32(_mm256_srli_epi32(p0, 24), _mm256_srli_epi32(p1, 24)), 0xD8);
            v_alpha_and256 = _mm256_and_si256(v_alpha_and256, vA);

            __m256i vCo = _mm256_sub_epi16(vR, vB);
            __m256i vt  = _mm256_add_epi16(vB, _mm256_srai_epi16(vCo, 1));
            __m256i vCg = _mm256_sub_epi16(vG, vt);
            __m256i vY  = _mm256_add_epi16(vt, _mm256_srai_epi16(vCg, 1));

            __m256i y8 = _mm256_permute4x64_epi64(_mm256_packus_epi16(vY, vY), 0xD8);
            _mm_storeu_si128((__m128i*)(y_out + idx), _mm256_castsi256_si128(y8));
            _mm256_storeu_si256((__m256i*)(co_out + idx), vCo);
            _mm256_storeu_si256((__m256i*)(cg_out + idx), vCg);
            if (a_out) {
                __m256i a8 = _mm256_permute4x64_epi64(_mm256_packus_epi16(vA, vA), 0xD8);
                _mm_storeu_si128((__m128i*)(a_out + idx), _mm256_castsi256_si128(a8));
            }
            idx += 16u;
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
        const __mmask32 m512 = _mm512_cmpeq_epi16_mask(v_alpha_and, _mm512_set1_epi16(0x00FF));
        const __m256i eq256 = _mm256_cmpeq_epi16(v_alpha_and256, _mm256_set1_epi16(0x00FF));
        *all_opaque_out = (m512 == 0xFFFFFFFFu && _mm256_movemask_epi8(eq256) == -1 && scalar_alpha_and == 0xFFu) ? 1 : 0;
    }
}

void tc_ycocgr_to_bgra_avx512(const uint8_t* y_in, const int16_t* co_in,
                              const int16_t* cg_in, const uint8_t* a_in,
                              int all_opaque, uint32_t w, uint32_t h,
                              uint8_t* bgra_out, uint32_t stride) {
    const __m512i opaque_a = _mm512_set1_epi16(0x00FF);
    const __m256i opaque_a256 = _mm256_set1_epi16(0x00FF);
    const __m512i perm_lo = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    const __m512i perm_hi = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
    size_t idx = 0;

    for (uint32_t y = 0; y < h; ++y) {
        uint8_t* row = bgra_out + (size_t)y * stride;
        uint32_t x = 0;
        /* 32 pixels (128 bytes) per iteration */
        for (; x + 32u <= w; x += 32u) {
            __m512i vY  = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(y_in + idx)));
            __m512i vCo = _mm512_loadu_si512(co_in + idx);
            __m512i vCg = _mm512_loadu_si512(cg_in + idx);
            __m512i vA  = (all_opaque || !a_in)
                              ? opaque_a
                              : _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(a_in + idx)));

            __m512i vt = _mm512_sub_epi16(vY, _mm512_srai_epi16(vCg, 1));
            __m512i vG = _mm512_add_epi16(vCg, vt);
            __m512i vB = _mm512_sub_epi16(vt, _mm512_srai_epi16(vCo, 1));
            __m512i vR = _mm512_add_epi16(vB, vCo);

            const __m512i z512 = _mm512_setzero_si512();
            const __m512i m255 = _mm512_set1_epi16(255);
            vB = _mm512_min_epi16(_mm512_max_epi16(vB, z512), m255);
            vG = _mm512_min_epi16(_mm512_max_epi16(vG, z512), m255);
            vR = _mm512_min_epi16(_mm512_max_epi16(vR, z512), m255);

            __m512i bg16 = _mm512_or_si512(vB, _mm512_slli_epi16(vG, 8));
            __m512i ra16 = _mm512_or_si512(vR, _mm512_slli_epi16(vA, 8));
            __m512i lo   = _mm512_unpacklo_epi16(bg16, ra16);
            __m512i hi   = _mm512_unpackhi_epi16(bg16, ra16);

            __m512i out0 = _mm512_permutex2var_epi64(lo, perm_lo, hi);
            __m512i out1 = _mm512_permutex2var_epi64(lo, perm_hi, hi);

            _mm512_storeu_si512(row + x * 4u, out0);
            _mm512_storeu_si512(row + x * 4u + 64u, out1);
            idx += 32u;
        }
        /* 16-pixel AVX2 tail */
        for (; x + 16u <= w; x += 16u) {
            __m256i vY  = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(y_in + idx)));
            __m256i vCo = _mm256_loadu_si256((const __m256i*)(co_in + idx));
            __m256i vCg = _mm256_loadu_si256((const __m256i*)(cg_in + idx));
            __m256i vA  = (all_opaque || !a_in)
                              ? opaque_a256
                              : _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(a_in + idx)));

            __m256i vt = _mm256_sub_epi16(vY, _mm256_srai_epi16(vCg, 1));
            __m256i vG = _mm256_add_epi16(vCg, vt);
            __m256i vB = _mm256_sub_epi16(vt, _mm256_srai_epi16(vCo, 1));
            __m256i vR = _mm256_add_epi16(vB, vCo);

            const __m256i z256 = _mm256_setzero_si256();
            const __m256i m255_256 = _mm256_set1_epi16(255);
            vB = _mm256_min_epi16(_mm256_max_epi16(vB, z256), m255_256);
            vG = _mm256_min_epi16(_mm256_max_epi16(vG, z256), m255_256);
            vR = _mm256_min_epi16(_mm256_max_epi16(vR, z256), m255_256);

            __m256i bg16 = _mm256_or_si256(vB, _mm256_slli_epi16(vG, 8));
            __m256i ra16 = _mm256_or_si256(vR, _mm256_slli_epi16(vA, 8));
            __m256i lo   = _mm256_unpacklo_epi16(bg16, ra16);
            __m256i hi   = _mm256_unpackhi_epi16(bg16, ra16);
            __m256i out0 = _mm256_permute2x128_si256(lo, hi, 0x20);
            __m256i out1 = _mm256_permute2x128_si256(lo, hi, 0x31);

            _mm256_storeu_si256((__m256i*)(row + x * 4u), out0);
            _mm256_storeu_si256((__m256i*)(row + x * 4u + 32u), out1);
            idx += 16u;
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
