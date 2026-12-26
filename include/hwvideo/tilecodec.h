#ifndef TILECODEC_H
#define TILECODEC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TC_TILE_SIZE 64u
#define TC_MAGIC     0x34344354u /* "TC44" in little-endian byte order */
#define TC_VERSION   2u

typedef enum tc_tile_type {
    TC_TILE_SKIP       = 0, /* Unchanged from previous frame */
    TC_TILE_COPY_RECT  = 1, /* Bit-exact copy from previous frame at (x - dx, y - dy) */
    TC_TILE_UI_444     = 2, /* 4:4:4 YCoCg-R lossless / near-lossless UI/text tile */
    TC_TILE_VIDEO_RECT = 3  /* Dynamic natural video region routed to H.264/AV1 */
} tc_tile_type_t;

typedef enum tc_simd_level {
    TC_SIMD_SCALAR = 0,
    TC_SIMD_SSE2   = 1,
    TC_SIMD_AVX2   = 2,
    TC_SIMD_AVX512 = 3,
    TC_SIMD_NEON   = 4,
    TC_SIMD_AUTO   = 255
} tc_simd_level_t;

typedef enum tc_entropy_mode {
    TC_ENTROPY_AUTO = 0, /* Pick smaller of RLE-LZ4 and 4-way rANS per tile */
    TC_ENTROPY_LZ4  = 1, /* Ultra-fast RLE-0 + LZ4 hybrid */
    TC_ENTROPY_RANS = 2  /* High-compression 4-way interleaved rANS */
} tc_entropy_mode_t;

typedef enum tc_status {
    TC_OK                  =  0,
    TC_ERR_INVALID_ARG     = -1,
    TC_ERR_BUFFER_SMALL    = -2,
    TC_ERR_CORRUPT_DATA    = -3,
    TC_ERR_DIMENSION       = -4,
    TC_ERR_NOMEM           = -5,
    TC_ERR_NEED_KEYFRAME   = -6, /* Delta chain broken (base_seq != last_seq); last valid frame preserved */
    TC_ERR_NEED_BASE_FRAME = -7  /* Bypass or VIDEO_RECT frame requires a matching base_bgra frame */
} tc_status_t;

typedef struct tc_config {
    uint32_t width;
    uint32_t height;
    uint32_t max_frame_bytes;            /* 0 = unlimited; >0 = rate-control budget cap for RTP access unit */
    uint8_t  near_lossless_shift;        /* 0 = strictly 0-bit lossless 4:4:4; 1..2 = near-lossless */
    uint8_t  entropy_mode;               /* tc_entropy_mode_t */
    uint8_t  enable_scroll;              /* 1 = detect COPY_RECT(dx, dy) */
    uint8_t  enable_hybrid_video_routing;/* 1 = classify dynamic video tiles as TC_TILE_VIDEO_RECT */
    uint8_t  video_bypass_threshold_pct; /* 0 = disabled; e.g. 60 = full-frame video/game bypass to H.264/AV1 */
    uint8_t  num_threads;                /* 0 or 1 = single-threaded; >1 = deterministic tile pool */
} tc_config_t;

typedef struct tc_frame_stats {
    uint32_t total_tiles;
    uint32_t skip_tiles;
    uint32_t copy_rect_tiles;
    uint32_t ui_444_tiles;
    uint32_t video_rect_tiles;
    uint32_t needs_refresh_tiles; /* Tiles still awaiting progressive lossless refresh */
    uint32_t encoded_bytes;
    int16_t  dominant_scroll_dx;
    int16_t  dominant_scroll_dy;
    uint8_t  bypass_video; /* 1 = full-frame video/game bypass (route 100% to H.264/AV1) */
    double   diff_ms;
    double   scroll_ms;
    double   classify_ms;
    double   encode_ms;
} tc_frame_stats_t;

typedef struct tc_encoder tc_encoder_t;
typedef struct tc_decoder tc_decoder_t;

/* ---- Runtime CPU Dispatch (RTCD) ---- */
tc_simd_level_t tc_detect_simd(void);
void            tc_set_simd_override(tc_simd_level_t level);
tc_simd_level_t tc_active_simd(void);
const char*     tc_simd_name(tc_simd_level_t level);

/* ---- Utility ---- */
static inline uint32_t tc_tile_cols(uint32_t width) {
    return (width + TC_TILE_SIZE - 1u) / TC_TILE_SIZE;
}
static inline uint32_t tc_tile_rows(uint32_t height) {
    return (height + TC_TILE_SIZE - 1u) / TC_TILE_SIZE;
}
size_t tc_max_encoded_size(uint32_t width, uint32_t height);

/* ---- Encoder ---- */
tc_encoder_t* tc_encoder_create(const tc_config_t* cfg);
void          tc_encoder_destroy(tc_encoder_t* enc);
void          tc_encoder_reset(tc_encoder_t* enc);
void          tc_encoder_set_max_frame_bytes(tc_encoder_t* enc, uint32_t max_frame_bytes);

/*
 * Encodes a BGRA8 frame (stride >= width * 4).
 * out_stats and out_tile_map (length tc_tile_cols(w) * tc_tile_rows(h)) are optional (may be NULL).
 */
int tc_encode_frame(tc_encoder_t* enc,
                    const uint8_t* bgra,
                    uint32_t stride,
                    uint8_t* dst,
                    size_t dst_cap,
                    size_t* out_size,
                    tc_frame_stats_t* out_stats,
                    tc_tile_type_t* out_tile_map);

/* ---- Decoder ---- */
tc_decoder_t* tc_decoder_create(uint32_t width, uint32_t height);
void          tc_decoder_destroy(tc_decoder_t* dec);
void          tc_decoder_reset(tc_decoder_t* dec);

/* Returns 1 if delta chain was broken by packet loss/reordering and decoder awaits a keyframe. */
int            tc_decoder_needs_keyframe(const tc_decoder_t* dec);
uint32_t       tc_decoder_last_seq(const tc_decoder_t* dec);

/* Returns the decoder's persistent BGRA8 framebuffer (zero-copy access after decode). */
const uint8_t* tc_decoder_framebuffer(const tc_decoder_t* dec, uint32_t* out_stride);

/*
 * Decodes a tile packet into bgra_out (stride >= width * 4), or in-place into the decoder's
 * persistent framebuffer if bgra_out == NULL (zero full-frame memcpy!).
 * SKIP and COPY_RECT tiles read from the decoder's internal previous frame buffer.
 * VIDEO_RECT tiles leave previous pixels intact unless tc_composite_over_base is used.
 */
int tc_decode_frame(tc_decoder_t* dec,
                    const uint8_t* src,
                    size_t src_size,
                    uint8_t* bgra_out,
                    uint32_t stride,
                    tc_tile_type_t* out_tile_map);

/*
 * Hybrid compositor decode:
 * - TC_TILE_VIDEO_RECT tiles are copied from base_bgra (e.g., decoded H.264/AV1 frame).
 * - TC_TILE_UI_444, TC_TILE_COPY_RECT, and TC_TILE_SKIP tiles use the crisp 4:4:4 tile state.
 */
int tc_composite_over_base(tc_decoder_t* dec,
                           const uint8_t* src,
                           size_t src_size,
                           const uint8_t* base_bgra,
                           uint32_t base_stride,
                           uint8_t* out_bgra,
                           uint32_t out_stride,
                           tc_tile_type_t* out_tile_map);

/* ---- Direct SIMD Kernel Entry Points (for Layer 1/2 validation & benchmarking) ---- */
int      tc_kernel_tile_diff(const uint8_t* a, uint32_t stride_a,
                             const uint8_t* b, uint32_t stride_b,
                             uint32_t w, uint32_t h);

void     tc_kernel_diff_row_tiles(const uint8_t* a, const uint8_t* b,
                                  uint32_t width, uint8_t* dirty_row);

void     tc_kernel_bgra_to_ycocgr(const uint8_t* bgra, uint32_t stride,
                                  uint32_t w, uint32_t h,
                                  uint8_t* y_out, int16_t* co_out, int16_t* cg_out,
                                  uint8_t* a_out, int* all_opaque_out);

void     tc_kernel_ycocgr_to_bgra(const uint8_t* y_in, const int16_t* co_in,
                                  const int16_t* cg_in, const uint8_t* a_in,
                                  int all_opaque, uint32_t w, uint32_t h,
                                  uint8_t* bgra_out, uint32_t stride);

uint64_t tc_kernel_row_hash(const uint8_t* row, uint32_t nbytes);

#ifdef __cplusplus
}
#endif

#endif /* TILECODEC_H */
