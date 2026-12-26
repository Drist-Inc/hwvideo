#ifndef TC_INTERNAL_H
#define TC_INTERNAL_H

#include "hwvideo/tilecodec.h"

#include <stddef.h>
#include <stdint.h>

#if defined(_MSC_VER)
#define TC_ALIGN64 __declspec(align(64))
#else
#define TC_ALIGN64 __attribute__((aligned(64)))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef int (*tc_tile_diff_fn)(const uint8_t* a, uint32_t stride_a,
                               const uint8_t* b, uint32_t stride_b,
                               uint32_t w, uint32_t h);

typedef void (*tc_bgra_to_ycocgr_fn)(const uint8_t* bgra, uint32_t stride,
                                     uint32_t w, uint32_t h,
                                     uint8_t* y_out, int16_t* co_out, int16_t* cg_out,
                                     uint8_t* a_out, int* all_opaque_out);

typedef void (*tc_ycocgr_to_bgra_fn)(const uint8_t* y_in, const int16_t* co_in,
                                     const int16_t* cg_in, const uint8_t* a_in,
                                     int all_opaque, uint32_t w, uint32_t h,
                                     uint8_t* bgra_out, uint32_t stride);

typedef uint64_t (*tc_row_hash_fn)(const uint8_t* row, uint32_t nbytes);

typedef void (*tc_diff_row_tiles_fn)(const uint8_t* a, const uint8_t* b,
                                     uint32_t width, uint8_t* dirty_row);

typedef struct tc_kernels {
    tc_tile_diff_fn      tile_diff;
    tc_diff_row_tiles_fn diff_row_tiles;
    tc_bgra_to_ycocgr_fn bgra_to_ycocgr;
    tc_ycocgr_to_bgra_fn ycocgr_to_bgra;
    tc_row_hash_fn       row_hash;
} tc_kernels_t;

const tc_kernels_t* tc_get_kernels(void);

/* Scalar reference kernels */
int      tc_tile_diff_scalar(const uint8_t* a, uint32_t stride_a,
                             const uint8_t* b, uint32_t stride_b,
                             uint32_t w, uint32_t h);
void     tc_diff_row_tiles_scalar(const uint8_t* a, const uint8_t* b,
                                  uint32_t width, uint8_t* dirty_row);
void     tc_bgra_to_ycocgr_scalar(const uint8_t* bgra, uint32_t stride,
                                  uint32_t w, uint32_t h,
                                  uint8_t* y_out, int16_t* co_out, int16_t* cg_out,
                                  uint8_t* a_out, int* all_opaque_out);
void     tc_ycocgr_to_bgra_scalar(const uint8_t* y_in, const int16_t* co_in,
                                  const int16_t* cg_in, const uint8_t* a_in,
                                  int all_opaque, uint32_t w, uint32_t h,
                                  uint8_t* bgra_out, uint32_t stride);
uint64_t tc_row_hash_scalar(const uint8_t* row, uint32_t nbytes);

#if defined(__x86_64__) || defined(_M_X64)
/* SSE2 kernels */
int      tc_tile_diff_sse2(const uint8_t* a, uint32_t stride_a,
                           const uint8_t* b, uint32_t stride_b,
                           uint32_t w, uint32_t h);
void     tc_diff_row_tiles_sse2(const uint8_t* a, const uint8_t* b,
                                uint32_t width, uint8_t* dirty_row);
void     tc_bgra_to_ycocgr_sse2(const uint8_t* bgra, uint32_t stride,
                                uint32_t w, uint32_t h,
                                uint8_t* y_out, int16_t* co_out, int16_t* cg_out,
                                uint8_t* a_out, int* all_opaque_out);
void     tc_ycocgr_to_bgra_sse2(const uint8_t* y_in, const int16_t* co_in,
                                const int16_t* cg_in, const uint8_t* a_in,
                                int all_opaque, uint32_t w, uint32_t h,
                                uint8_t* bgra_out, uint32_t stride);

/* AVX2 kernels */
int      tc_tile_diff_avx2(const uint8_t* a, uint32_t stride_a,
                           const uint8_t* b, uint32_t stride_b,
                           uint32_t w, uint32_t h);
void     tc_diff_row_tiles_avx2(const uint8_t* a, const uint8_t* b,
                                uint32_t width, uint8_t* dirty_row);
void     tc_bgra_to_ycocgr_avx2(const uint8_t* bgra, uint32_t stride,
                                uint32_t w, uint32_t h,
                                uint8_t* y_out, int16_t* co_out, int16_t* cg_out,
                                uint8_t* a_out, int* all_opaque_out);
void     tc_ycocgr_to_bgra_avx2(const uint8_t* y_in, const int16_t* co_in,
                                const int16_t* cg_in, const uint8_t* a_in,
                                int all_opaque, uint32_t w, uint32_t h,
                                uint8_t* bgra_out, uint32_t stride);

/* AVX-512 kernels */
int      tc_tile_diff_avx512(const uint8_t* a, uint32_t stride_a,
                             const uint8_t* b, uint32_t stride_b,
                             uint32_t w, uint32_t h);
void     tc_diff_row_tiles_avx512(const uint8_t* a, const uint8_t* b,
                                  uint32_t width, uint8_t* dirty_row);
void     tc_bgra_to_ycocgr_avx512(const uint8_t* bgra, uint32_t stride,
                                  uint32_t w, uint32_t h,
                                  uint8_t* y_out, int16_t* co_out, int16_t* cg_out,
                                  uint8_t* a_out, int* all_opaque_out);
void     tc_ycocgr_to_bgra_avx512(const uint8_t* y_in, const int16_t* co_in,
                                  const int16_t* cg_in, const uint8_t* a_in,
                                  int all_opaque, uint32_t w, uint32_t h,
                                  uint8_t* bgra_out, uint32_t stride);
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
int      tc_tile_diff_neon(const uint8_t* a, uint32_t stride_a,
                           const uint8_t* b, uint32_t stride_b,
                           uint32_t w, uint32_t h);
void     tc_diff_row_tiles_neon(const uint8_t* a, const uint8_t* b,
                                uint32_t width, uint8_t* dirty_row);
void     tc_bgra_to_ycocgr_neon(const uint8_t* bgra, uint32_t stride,
                                uint32_t w, uint32_t h,
                                uint8_t* y_out, int16_t* co_out, int16_t* cg_out,
                                uint8_t* a_out, int* all_opaque_out);
void     tc_ycocgr_to_bgra_neon(const uint8_t* y_in, const int16_t* co_in,
                                const int16_t* cg_in, const uint8_t* a_in,
                                int all_opaque, uint32_t w, uint32_t h,
                                uint8_t* bgra_out, uint32_t stride);
#endif

/* ---- Entropy codecs (tc_entropy.cpp) ---- */
size_t tc_rlelz4_compress(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_cap);
int    tc_rlelz4_decompress(const uint8_t* src, size_t src_len, uint8_t* dst, size_t expected_len);

size_t tc_rans4_compress(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_cap);
int    tc_rans4_decompress(const uint8_t* src, size_t src_len, uint8_t* dst, size_t expected_len);

#ifdef __cplusplus
}
#endif

#endif /* TC_INTERNAL_H */
