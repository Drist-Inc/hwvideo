#include "tc_internal.h"

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>

extern "C" {

int tc_tile_diff_neon(const uint8_t* a, uint32_t stride_a,
                      const uint8_t* b, uint32_t stride_b,
                      uint32_t w, uint32_t h) {
    const uint32_t row_bytes = w * 4u;
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* pa = a + (size_t)y * stride_a;
        const uint8_t* pb = b + (size_t)y * stride_b;
        uint32_t x = 0;
        for (; x + 64u <= row_bytes; x += 64u) {
            uint8x16_t d0 = veorq_u8(vld1q_u8(pa + x +  0), vld1q_u8(pb + x +  0));
            uint8x16_t d1 = veorq_u8(vld1q_u8(pa + x + 16), vld1q_u8(pb + x + 16));
            uint8x16_t d2 = veorq_u8(vld1q_u8(pa + x + 32), vld1q_u8(pb + x + 32));
            uint8x16_t d3 = veorq_u8(vld1q_u8(pa + x + 48), vld1q_u8(pb + x + 48));
            uint8x16_t acc = vorrq_u8(vorrq_u8(d0, d1), vorrq_u8(d2, d3));
            if (vmaxvq_u32(vreinterpretq_u32_u8(acc)) != 0)
                return 1;
        }
        for (; x + 16u <= row_bytes; x += 16u) {
            uint8x16_t d = veorq_u8(vld1q_u8(pa + x), vld1q_u8(pb + x));
            if (vmaxvq_u32(vreinterpretq_u32_u8(d)) != 0)
                return 1;
        }
        for (; x < row_bytes; ++x) {
            if (pa[x] != pb[x])
                return 1;
        }
    }
    return 0;
}

void tc_diff_row_tiles_neon(const uint8_t* a, const uint8_t* b,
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
        for (; x + 64u <= nbytes; x += 64u) {
            uint8x16_t d0 = veorq_u8(vld1q_u8(pa + x +  0), vld1q_u8(pb + x +  0));
            uint8x16_t d1 = veorq_u8(vld1q_u8(pa + x + 16), vld1q_u8(pb + x + 16));
            uint8x16_t d2 = veorq_u8(vld1q_u8(pa + x + 32), vld1q_u8(pb + x + 32));
            uint8x16_t d3 = veorq_u8(vld1q_u8(pa + x + 48), vld1q_u8(pb + x + 48));
            uint8x16_t acc = vorrq_u8(vorrq_u8(d0, d1), vorrq_u8(d2, d3));
            if (vmaxvq_u32(vreinterpretq_u32_u8(acc)) != 0) { dirty_row[tx] = 1u; break; }
        }
        if (!dirty_row[tx]) {
            for (; x < nbytes; ++x) {
                if (pa[x] != pb[x]) { dirty_row[tx] = 1u; break; }
            }
        }
    }
}

void tc_bgra_to_ycocgr_neon(const uint8_t* bgra, uint32_t stride,
                            uint32_t w, uint32_t h,
                            uint8_t* y_out, int16_t* co_out, int16_t* cg_out,
                            uint8_t* a_out, int* all_opaque_out) {
    uint8x8_t v_alpha_and = vdup_n_u8(0xFFu);
    uint8_t scalar_alpha_and = 0xFFu;
    size_t idx = 0;

    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* row = bgra + (size_t)y * stride;
        uint32_t x = 0;
        for (; x + 8u <= w; x += 8u) {
            uint8x8x4_t px = vld4_u8(row + x * 4u);
            v_alpha_and = vand_u8(v_alpha_and, px.val[3]);

            int16x8_t vB = vreinterpretq_s16_u16(vmovl_u8(px.val[0]));
            int16x8_t vG = vreinterpretq_s16_u16(vmovl_u8(px.val[1]));
            int16x8_t vR = vreinterpretq_s16_u16(vmovl_u8(px.val[2]));

            int16x8_t vCo = vsubq_s16(vR, vB);
            int16x8_t vt  = vaddq_s16(vB, vshrq_n_s16(vCo, 1));
            int16x8_t vCg = vsubq_s16(vG, vt);
            int16x8_t vY  = vaddq_s16(vt, vshrq_n_s16(vCg, 1));

            vst1_u8(y_out + idx, vqmovun_s16(vY));
            vst1q_s16(co_out + idx, vCo);
            vst1q_s16(cg_out + idx, vCg);
            if (a_out)
                vst1_u8(a_out + idx, px.val[3]);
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
        *all_opaque_out = (vminv_u8(v_alpha_and) == 0xFFu && scalar_alpha_and == 0xFFu) ? 1 : 0;
    }
}

void tc_ycocgr_to_bgra_neon(const uint8_t* y_in, const int16_t* co_in,
                            const int16_t* cg_in, const uint8_t* a_in,
                            int all_opaque, uint32_t w, uint32_t h,
                            uint8_t* bgra_out, uint32_t stride) {
    const uint8x8_t opaque_a = vdup_n_u8(0xFFu);
    size_t idx = 0;

    for (uint32_t y = 0; y < h; ++y) {
        uint8_t* row = bgra_out + (size_t)y * stride;
        uint32_t x = 0;
        for (; x + 8u <= w; x += 8u) {
            int16x8_t vY  = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(y_in + idx)));
            int16x8_t vCo = vld1q_s16(co_in + idx);
            int16x8_t vCg = vld1q_s16(cg_in + idx);

            int16x8_t vt = vsubq_s16(vY, vshrq_n_s16(vCg, 1));
            int16x8_t vG = vaddq_s16(vCg, vt);
            int16x8_t vB = vsubq_s16(vt, vshrq_n_s16(vCo, 1));
            int16x8_t vR = vaddq_s16(vB, vCo);

            uint8x8x4_t out;
            out.val[0] = vqmovun_s16(vB);
            out.val[1] = vqmovun_s16(vG);
            out.val[2] = vqmovun_s16(vR);
            out.val[3] = (all_opaque || !a_in) ? opaque_a : vld1_u8(a_in + idx);
            vst4_u8(row + x * 4u, out);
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
