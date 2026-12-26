#include "tc_internal.h"

#include <string.h>

extern "C" {

int tc_tile_diff_scalar(const uint8_t* a, uint32_t stride_a,
                        const uint8_t* b, uint32_t stride_b,
                        uint32_t w, uint32_t h) {
    const uint32_t row_bytes = w * 4u;
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* pa = a + (size_t)y * stride_a;
        const uint8_t* pb = b + (size_t)y * stride_b;
        uint32_t x = 0;
        for (; x + 8u <= row_bytes; x += 8u) {
            uint64_t va, vb;
            memcpy(&va, pa + x, 8);
            memcpy(&vb, pb + x, 8);
            if (va != vb)
                return 1;
        }
        for (; x < row_bytes; ++x) {
            if (pa[x] != pb[x])
                return 1;
        }
    }
    return 0;
}

void tc_diff_row_tiles_scalar(const uint8_t* a, const uint8_t* b,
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
        uint32_t x = 0;
        for (; x + 8u <= nbytes; x += 8u) {
            uint64_t va, vb;
            memcpy(&va, pa + x, 8);
            memcpy(&vb, pb + x, 8);
            if (va != vb) { dirty_row[tx] = 1u; break; }
        }
        if (!dirty_row[tx]) {
            for (; x < nbytes; ++x) {
                if (pa[x] != pb[x]) { dirty_row[tx] = 1u; break; }
            }
        }
    }
}

void tc_bgra_to_ycocgr_scalar(const uint8_t* bgra, uint32_t stride,
                              uint32_t w, uint32_t h,
                              uint8_t* y_out, int16_t* co_out, int16_t* cg_out,
                              uint8_t* a_out, int* all_opaque_out) {
    uint8_t alpha_and = 0xFFu;
    size_t idx = 0;
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* row = bgra + (size_t)y * stride;
        for (uint32_t x = 0; x < w; ++x) {
            const int32_t B = row[x * 4u + 0u];
            const int32_t G = row[x * 4u + 1u];
            const int32_t R = row[x * 4u + 2u];
            const uint8_t A = row[x * 4u + 3u];
            alpha_and &= A;

            /* Exact reversible YCoCg-R lifting (Malvar & Sullivan) */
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
    if (all_opaque_out)
        *all_opaque_out = (alpha_and == 0xFFu) ? 1 : 0;
}

void tc_ycocgr_to_bgra_scalar(const uint8_t* y_in, const int16_t* co_in,
                              const int16_t* cg_in, const uint8_t* a_in,
                              int all_opaque, uint32_t w, uint32_t h,
                              uint8_t* bgra_out, uint32_t stride) {
    size_t idx = 0;
    for (uint32_t y = 0; y < h; ++y) {
        uint8_t* row = bgra_out + (size_t)y * stride;
        for (uint32_t x = 0; x < w; ++x) {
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

uint64_t tc_row_hash_scalar(const uint8_t* row, uint32_t nbytes) {
    /* Fast deterministic 64-bit mixing hash (wyhash/xxh-inspired, zero unaligned UB) */
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)nbytes * 0xBF58476D1CE4E5B9ULL);
    uint32_t i = 0;
    for (; i + 8u <= nbytes; i += 8u) {
        uint64_t v;
        memcpy(&v, row + i, 8);
        h ^= v;
        h *= 0x94D049BB133111EBULL;
        h ^= h >> 31;
    }
    if (i < nbytes) {
        uint64_t tail = 0;
        memcpy(&tail, row + i, nbytes - i);
        h ^= tail;
        h *= 0x94D049BB133111EBULL;
        h ^= h >> 31;
    }
    return h;
}

} /* extern "C" */
