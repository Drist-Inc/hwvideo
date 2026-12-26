#include "tc_internal.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <new>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline void write_u16(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

inline uint16_t read_u16(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

inline void write_u32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

inline uint32_t read_u32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* Frame header flags */
static constexpr uint8_t kFlagKeyframe    = 1u << 0;
static constexpr uint8_t kFlagBypassVideo = 1u << 1;
static constexpr uint8_t kFlagHasCopyRect = 1u << 2;

/* UI_444 tile payload submodes */
static constexpr uint8_t kSubSolid  = 0; /* 4 bytes BGRA */
static constexpr uint8_t kSubRaw    = 1; /* Raw YCoCg-R / BGRA bytes */
static constexpr uint8_t kSubRleLz4 = 2; /* Left-delta + RLE-LZ4 */
static constexpr uint8_t kSubRans4  = 3; /* Left-delta + 4-way rANS */

static constexpr size_t kFrameHeaderSize = 24; /* magic(4) ver(1) flags(1) q(1) rsv(1) w(2) h(2) num_records(4) frame_seq(4) base_seq(4) */

/*
 * Reversible Left-predictor + ZigZag packing for a 64x64 (or partial w x h) tile:
 * - Y (uint8_t): wrapping byte delta d = Y[i] - pred -> 100% lossless in 8 bits!
 * - Co, Cg (int16_t in [-255, 255]): delta d = C[i] - pred in [-510, 510].
 *   ZigZag zz = (d << 1) ^ (d >> 31) in [0, 1020].
 *   We emit zz_lo (uint8_t) for all N pixels, and ONLY if any zz >= 256,
 *   we emit a compact packed 2-bit-per-pixel hi-plane (ceil(N/4) bytes)!
 *   In typical UI/text tiles >98% of pixels have |d| <= 127 so hi-plane is all zeros or tiny.
 */
struct TileScratch {
    TC_ALIGN64 uint8_t  y[TC_TILE_SIZE * TC_TILE_SIZE];
    TC_ALIGN64 int16_t  co[TC_TILE_SIZE * TC_TILE_SIZE];
    TC_ALIGN64 int16_t  cg[TC_TILE_SIZE * TC_TILE_SIZE];
    TC_ALIGN64 uint8_t  a[TC_TILE_SIZE * TC_TILE_SIZE];
    /* Packed symbol buffer before entropy coding:
     * header(1): bit0 = all_opaque, bit1 = has_co_hi, bit2 = has_cg_hi
     * followed by: y_delta[N], co_lo[N], cg_lo[N], [co_hi[(N+3)/4]], [cg_hi[(N+3)/4]], [a_delta[N]]
     * Max size for 64x64: 1 + 4096*4 + 1024*2 = 18433 bytes
     */
    TC_ALIGN64 uint8_t  sym[20480];
    TC_ALIGN64 uint8_t  lz4_buf[24576];
    TC_ALIGN64 uint8_t  rans_buf[24576];
};

static bool tile_is_solid(const uint8_t* bgra, uint32_t stride, uint32_t w, uint32_t h, uint8_t solid_px[4]) {
    uint32_t first;
    std::memcpy(&first, bgra, 4);
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* row = bgra + (size_t)y * stride;
        for (uint32_t x = 0; x < w; ++x) {
            uint32_t px;
            std::memcpy(&px, row + x * 4u, 4);
            if (px != first)
                return false;
        }
    }
    std::memcpy(solid_px, &first, 4);
    return true;
}

/*
 * Fast spatial content classifier for a tile:
 * Distinguishes crisp UI/text/IDE (high flat-run ratio OR sharp bimodal edges)
 * from natural video/games (low flat-run ratio + continuous multi-level gradients).
 * Returns true if the tile looks like natural photographic/3D video texture.
 */
static bool tile_looks_like_video(const uint8_t* bgra, uint32_t stride, uint32_t w, uint32_t h) {
    if (w < 16 || h < 16)
        return false;

    /* Sample every 2nd row for speed (~2 us per tile) */
    uint32_t total_pairs = 0;
    uint32_t exact_runs  = 0;
    uint32_t soft_grad   = 0; /* 1 <= |d| <= 24: natural texture / video shading */
    uint32_t sharp_edges = 0; /* |d| > 48: text/UI strokes */

    for (uint32_t y = 0; y < h; y += 2) {
        const uint8_t* row = bgra + (size_t)y * stride;
        uint32_t prev;
        std::memcpy(&prev, row, 4);
        for (uint32_t x = 1; x < w; ++x) {
            uint32_t cur;
            std::memcpy(&cur, row + x * 4u, 4);
            ++total_pairs;
            if (cur == prev) {
                ++exact_runs;
            } else {
                const int db = (int)(cur & 0xFFu) - (int)(prev & 0xFFu);
                const int dg = (int)((cur >> 8) & 0xFFu) - (int)((prev >> 8) & 0xFFu);
                const int dr = (int)((cur >> 16) & 0xFFu) - (int)((prev >> 16) & 0xFFu);
                const int ad = std::abs(db) + std::abs(dg) + std::abs(dr);
                if (ad <= 45)
                    ++soft_grad;
                else if (ad >= 120)
                    ++sharp_edges;
            }
            prev = cur;
        }
    }

    if (total_pairs == 0)
        return false;

    const uint32_t flat_pct = (exact_runs * 100u) / total_pairs;
    const uint32_t soft_pct = (soft_grad * 100u) / total_pairs;
    const uint32_t sharp_pct = (sharp_edges * 100u) / total_pairs;

    /* UI/text has lots of exact flat runs (>25%) or strong sharp text strokes with flat background.
     * Natural video/games have very few exact pixel runs (<18%) and high continuous gradient (>45%). */
    return (flat_pct < 18u && soft_pct >= 45u && sharp_pct < 20u);
}

static size_t pack_ycocgr_deltas(const TileScratch& sc, uint32_t w, uint32_t h,
                                 int all_opaque, uint8_t q_shift, uint8_t* out) {
    const size_t N = (size_t)w * h;
    const size_t hi_bytes = (N + 3u) / 4u;

    uint8_t* y_dst = out + 1;
    uint8_t* co_lo = y_dst + N;
    uint8_t* cg_lo = co_lo + N;

    uint8_t co_hi_tmp[TC_TILE_SIZE * TC_TILE_SIZE / 4u] = {};
    uint8_t cg_hi_tmp[TC_TILE_SIZE * TC_TILE_SIZE / 4u] = {};
    bool has_co_hi = false;
    bool has_cg_hi = false;

    for (uint32_t row = 0; row < h; ++row) {
        const size_t base = (size_t)row * w;
        uint8_t prev_y = (row > 0) ? sc.y[base - w] : 0;
        int16_t prev_co = (row > 0) ? (int16_t)(sc.co[base - w] >> q_shift) : 0;
        int16_t prev_cg = (row > 0) ? (int16_t)(sc.cg[base - w] >> q_shift) : 0;
        for (uint32_t col = 0; col < w; ++col) {
            const size_t i = base + col;
            const uint8_t cy = sc.y[i];
            y_dst[i] = (uint8_t)(cy - prev_y);
            prev_y = cy;

            const int16_t cco = (int16_t)(sc.co[i] >> q_shift);
            const int32_t dco = (int32_t)cco - (int32_t)prev_co;
            prev_co = cco;
            const uint32_t zz_co = (uint32_t)((dco << 1) ^ (dco >> 31));
            co_lo[i] = (uint8_t)(zz_co & 0xFFu);
            const uint32_t hi_co = (zz_co >> 8) & 0x3u;
            if (hi_co) {
                has_co_hi = true;
                co_hi_tmp[i >> 2] |= (uint8_t)(hi_co << ((i & 3u) * 2u));
            }

            const int16_t ccg = (int16_t)(sc.cg[i] >> q_shift);
            const int32_t dcg = (int32_t)ccg - (int32_t)prev_cg;
            prev_cg = ccg;
            const uint32_t zz_cg = (uint32_t)((dcg << 1) ^ (dcg >> 31));
            cg_lo[i] = (uint8_t)(zz_cg & 0xFFu);
            const uint32_t hi_cg = (zz_cg >> 8) & 0x3u;
            if (hi_cg) {
                has_cg_hi = true;
                cg_hi_tmp[i >> 2] |= (uint8_t)(hi_cg << ((i & 3u) * 2u));
            }
        }
    }

    uint8_t flags = 0;
    if (all_opaque) flags |= 1u << 0;
    if (has_co_hi)  flags |= 1u << 1;
    if (has_cg_hi)  flags |= 1u << 2;
    out[0] = flags;

    size_t pos = 1u + 3u * N;
    if (has_co_hi) {
        std::memcpy(out + pos, co_hi_tmp, hi_bytes);
        pos += hi_bytes;
    }
    if (has_cg_hi) {
        std::memcpy(out + pos, cg_hi_tmp, hi_bytes);
        pos += hi_bytes;
    }
    if (!all_opaque) {
        uint8_t prev_a = 0xFFu;
        for (size_t i = 0; i < N; ++i) {
            out[pos + i] = (uint8_t)(sc.a[i] - prev_a);
            prev_a = sc.a[i];
        }
        pos += N;
    }
    return pos;
}

static int unpack_ycocgr_deltas(const uint8_t* in, size_t in_len, uint32_t w, uint32_t h,
                                uint8_t q_shift, TileScratch& sc, int* all_opaque_out) {
    const size_t N = (size_t)w * h;
    const size_t hi_bytes = (N + 3u) / 4u;
    if (in_len < 1u + 3u * N)
        return TC_ERR_CORRUPT_DATA;

    const uint8_t flags = in[0];
    const bool all_opaque = (flags & 1u) != 0;
    const bool has_co_hi  = (flags & 2u) != 0;
    const bool has_cg_hi  = (flags & 4u) != 0;

    size_t expected = 1u + 3u * N + (has_co_hi ? hi_bytes : 0) + (has_cg_hi ? hi_bytes : 0) + (all_opaque ? 0 : N);
    if (in_len != expected)
        return TC_ERR_CORRUPT_DATA;

    const uint8_t* y_src = in + 1;
    const uint8_t* co_lo = y_src + N;
    const uint8_t* cg_lo = co_lo + N;
    size_t pos = 1u + 3u * N;
    const uint8_t* co_hi = has_co_hi ? (in + pos) : nullptr;
    if (has_co_hi) pos += hi_bytes;
    const uint8_t* cg_hi = has_cg_hi ? (in + pos) : nullptr;
    if (has_cg_hi) pos += hi_bytes;
    const uint8_t* a_src = all_opaque ? nullptr : (in + pos);

    for (uint32_t row = 0; row < h; ++row) {
        const size_t base = (size_t)row * w;
        uint8_t prev_y  = (row > 0) ? sc.y[base - w] : 0;
        int16_t prev_co = (row > 0) ? (int16_t)(sc.co[base - w] >> q_shift) : 0;
        int16_t prev_cg = (row > 0) ? (int16_t)(sc.cg[base - w] >> q_shift) : 0;
        for (uint32_t col = 0; col < w; ++col) {
            const size_t i = base + col;
            prev_y = (uint8_t)(prev_y + y_src[i]);
            sc.y[i] = prev_y;

            uint32_t zz_co = co_lo[i];
            if (co_hi)
                zz_co |= ((uint32_t)((co_hi[i >> 2] >> ((i & 3u) * 2u)) & 0x3u)) << 8;
            const int32_t dco = (int32_t)(zz_co >> 1) ^ -(int32_t)(zz_co & 1u);
            prev_co = (int16_t)(prev_co + dco);
            sc.co[i] = (int16_t)(prev_co << q_shift);

            uint32_t zz_cg = cg_lo[i];
            if (cg_hi)
                zz_cg |= ((uint32_t)((cg_hi[i >> 2] >> ((i & 3u) * 2u)) & 0x3u)) << 8;
            const int32_t dcg = (int32_t)(zz_cg >> 1) ^ -(int32_t)(zz_cg & 1u);
            prev_cg = (int16_t)(prev_cg + dcg);
            sc.cg[i] = (int16_t)(prev_cg << q_shift);
        }
    }

    if (!all_opaque) {
        uint8_t prev_a = 0xFFu;
        for (size_t i = 0; i < N; ++i) {
            prev_a = (uint8_t)(prev_a + a_src[i]);
            sc.a[i] = prev_a;
        }
    }
    *all_opaque_out = all_opaque ? 1 : 0;
    return TC_OK;
}

struct EncodedTileResult {
    tc_tile_type_t type = TC_TILE_SKIP;
    int16_t dx = 0;
    int16_t dy = 0;
    uint8_t submode = 0;
    uint32_t raw_len = 0;
    std::vector<uint8_t> payload;
};

static void encode_ui444_tile(const tc_kernels_t* k,
                              const uint8_t* tile_ptr, uint32_t stride,
                              uint32_t tw, uint32_t th,
                              uint8_t q_shift, uint8_t entropy_mode,
                              TileScratch& sc, EncodedTileResult& out) {
    out.type = TC_TILE_UI_444;
    uint8_t solid_px[4];
    if (tile_is_solid(tile_ptr, stride, tw, th, solid_px)) {
        out.submode = kSubSolid;
        out.raw_len = 4;
        out.payload.assign(solid_px, solid_px + 4);
        return;
    }

    int all_opaque = 1;
    k->bgra_to_ycocgr(tile_ptr, stride, tw, th, sc.y, sc.co, sc.cg, sc.a, &all_opaque);
    const size_t sym_len = pack_ycocgr_deltas(sc, tw, th, all_opaque, q_shift, sc.sym);
    out.raw_len = (uint32_t)sym_len;

    size_t lz4_len = 0;
    size_t rans_len = 0;
    if (entropy_mode == TC_ENTROPY_LZ4 || entropy_mode == TC_ENTROPY_AUTO)
        lz4_len = tc_rlelz4_compress(sc.sym, sym_len, sc.lz4_buf, sizeof(sc.lz4_buf));
    if (entropy_mode == TC_ENTROPY_RANS ||
        (entropy_mode == TC_ENTROPY_AUTO && (lz4_len == 0 || lz4_len > sym_len / 5u)))
        rans_len = tc_rans4_compress(sc.sym, sym_len, sc.rans_buf, sizeof(sc.rans_buf));

    /* Pick smallest representation (zero expansion guarantee via RAW fallback) */
    size_t best_len = sym_len;
    uint8_t best_sub = kSubRaw;
    const uint8_t* best_ptr = sc.sym;

    if (lz4_len > 0 && lz4_len < best_len) {
        best_len = lz4_len;
        best_sub = kSubRleLz4;
        best_ptr = sc.lz4_buf;
    }
    if (rans_len > 0 && rans_len < best_len) {
        best_len = rans_len;
        best_sub = kSubRans4;
        best_ptr = sc.rans_buf;
    }

    out.submode = best_sub;
    out.payload.assign(best_ptr, best_ptr + best_len);
}

/* Per-tile reference quality state (P1-1: prevents VIDEO_RECT from permanently polluting lossless ref) */
static constexpr uint8_t kStateExact        = 0;
static constexpr uint8_t kStateVideo        = 1;
static constexpr uint8_t kStateNeedsRefresh = 2;

/* Row hash bucket for O(1) vertical scroll candidate discovery */
static constexpr uint32_t kHashBuckets = 4096u;

} // namespace

struct tc_encoder {
    tc_config_t cfg{};
    uint32_t cols = 0;
    uint32_t rows = 0;
    uint32_t num_tiles = 0;
    uint32_t prev_stride = 0;
    bool has_prev = false;
    bool in_bypass = false;
    bool row_index_valid = false;
    uint32_t frame_seq = 0;
    uint32_t consecutive_video_frames = 0;
    uint64_t prev_probe_hashes[24] = {};

    std::vector<uint8_t> prev_bgra;
    std::vector<uint8_t> tile_state;        /* kStateExact / kStateVideo / kStateNeedsRefresh */
    std::vector<uint8_t> tile_video_streak; /* consecutive dynamic-video frames per tile */
    std::vector<uint64_t> prev_row_hashes;  /* distributed hash per row y of prev_bgra */
    std::vector<int32_t>  hash_head;        /* bucket -> y */
    std::vector<int32_t>  hash_next;        /* y -> next y */
    std::vector<EncodedTileResult> tile_results;

    /* Pre-allocated per-frame scratch buffers (zero heap allocations in hot path) */
    std::vector<uint8_t> dirty_buf;
    std::vector<int16_t> tile_dx_buf;
    std::vector<int16_t> tile_dy_buf;
    std::vector<uint8_t> is_copy_buf;
    std::vector<tc_tile_type_t> tmap_buf;
    std::vector<uint32_t> ui_encode_list_buf;
};

struct tc_decoder {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t cols = 0;
    uint32_t rows = 0;
    uint32_t stride = 0;
    bool has_prev = false;
    bool needs_keyframe = false;
    uint32_t last_seq = 0;
    std::vector<uint8_t> prev_bgra;
    std::vector<uint8_t> curr_bgra;
    std::vector<uint8_t> seen_tid;
    std::vector<uint8_t> staged_tiles; /* Up to 64 tiles * 16 KB for atomic in-place commit */
};

extern "C" {

size_t tc_max_encoded_size(uint32_t width, uint32_t height) {
    const size_t tiles = (size_t)tc_tile_cols(width) * tc_tile_rows(height);
    /* Worst case: every tile is RAW 4:4:4 (~18.5 KB) + 8-byte record header */
    return kFrameHeaderSize + tiles * 20480u + 1024u;
}

tc_encoder_t* tc_encoder_create(const tc_config_t* cfg) {
    if (!cfg || cfg->width == 0 || cfg->height == 0 || cfg->width > 16384 || cfg->height > 16384)
        return nullptr;
    auto* enc = new (std::nothrow) tc_encoder();
    if (!enc)
        return nullptr;
    enc->cfg = *cfg;
    if (enc->cfg.near_lossless_shift > 2)
        enc->cfg.near_lossless_shift = 2;
    enc->cols = tc_tile_cols(cfg->width);
    enc->rows = tc_tile_rows(cfg->height);
    enc->num_tiles = enc->cols * enc->rows;
    enc->prev_stride = ((cfg->width * 4u) + 63u) & ~63u;
    try {
        enc->prev_bgra.resize((size_t)enc->prev_stride * cfg->height, 0);
        enc->tile_state.resize(enc->num_tiles, kStateNeedsRefresh);
        enc->tile_video_streak.resize(enc->num_tiles, 0);
        enc->prev_row_hashes.resize(cfg->height, 0);
        enc->hash_head.resize(kHashBuckets, -1);
        enc->hash_next.resize(cfg->height, -1);
        enc->tile_results.resize(enc->num_tiles);
        enc->dirty_buf.resize(enc->num_tiles, 0);
        enc->tile_dx_buf.resize(enc->num_tiles, 0);
        enc->tile_dy_buf.resize(enc->num_tiles, 0);
        enc->is_copy_buf.resize(enc->num_tiles, 0);
        enc->tmap_buf.resize(enc->num_tiles, TC_TILE_SKIP);
        enc->ui_encode_list_buf.reserve(enc->num_tiles);
    } catch (...) {
        delete enc;
        return nullptr;
    }
    return enc;
}

void tc_encoder_destroy(tc_encoder_t* enc) {
    delete enc;
}

void tc_encoder_reset(tc_encoder_t* enc) {
    if (!enc)
        return;
    enc->has_prev = false;
    enc->in_bypass = false;
    enc->row_index_valid = false;
    enc->consecutive_video_frames = 0;
    std::memset(enc->prev_probe_hashes, 0, sizeof(enc->prev_probe_hashes));
    std::fill(enc->tile_state.begin(), enc->tile_state.end(), kStateNeedsRefresh);
    std::fill(enc->tile_video_streak.begin(), enc->tile_video_streak.end(), 0);
}

void tc_encoder_set_max_frame_bytes(tc_encoder_t* enc, uint32_t max_frame_bytes) {
    if (enc)
        enc->cfg.max_frame_bytes = max_frame_bytes;
}

/* Compute a 4-span distributed row hash (at 15%, 35%, 55%, 75% of width) and skip uniform/blank rows */
static bool hash_row_distributed(const tc_kernels_t* k, const uint8_t* row, uint32_t W, uint64_t& out_hash) {
    const uint32_t row_bytes = W * 4u;
    if (row_bytes <= 256u) {
        /* Check if constant pixel */
        uint32_t p0;
        std::memcpy(&p0, row, 4);
        bool all_same = true;
        for (uint32_t x = 4u; x < row_bytes; x += 4u) {
            uint32_t px;
            std::memcpy(&px, row + x, 4);
            if (px != p0) { all_same = false; break; }
        }
        if (all_same) return false;
        out_hash = k->row_hash(row, row_bytes);
        return true;
    }

    /* 8 distributed 64-byte spans across the row (512 bytes = 128 pixels) for high uniqueness */
    uint32_t p0;
    std::memcpy(&p0, row + ((row_bytes * 10u / 100u) & ~3u), 4);
    bool all_same = true;
    uint64_t h = 0x517CC1B727220A95ULL;
    for (int s = 0; s < 8; ++s) {
        const uint32_t pct = (uint32_t)(8 + s * 11); /* 8%, 19%, 30%, 41%, 52%, 63%, 74%, 85% */
        const uint32_t off = std::min((row_bytes * pct / 100u) & ~3u, row_bytes - 64u);
        const uint8_t* sp = row + off;
        if (all_same) {
            for (uint32_t x = 0; x < 64u; x += 4u) {
                uint32_t px;
                std::memcpy(&px, sp + x, 4);
                if (px != p0) { all_same = false; break; }
            }
        }
        h ^= k->row_hash(sp, 64u) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    }
    if (all_same)
        return false;
    out_hash = h;
    return true;
}

static void build_prev_row_index(tc_encoder_t* enc, const tc_kernels_t* k) {
    std::fill(enc->hash_head.begin(), enc->hash_head.end(), -1);
    uint64_t prev_h = 0;
    for (uint32_t y = 0; y < enc->cfg.height; ++y) {
        uint64_t h = 0;
        if (hash_row_distributed(k, enc->prev_bgra.data() + (size_t)y * enc->prev_stride, enc->cfg.width, h)) {
            enc->prev_row_hashes[y] = h;
            /* Only index vertical transition rows (h != prev_h) to avoid glyph-body aliasing! */
            if (y == 0 || h != prev_h) {
                const uint32_t bucket = (uint32_t)(h & (kHashBuckets - 1u));
                enc->hash_next[y] = enc->hash_head[bucket];
                enc->hash_head[bucket] = (int32_t)y;
            } else {
                enc->hash_next[y] = -1;
            }
            prev_h = h;
        } else {
            enc->prev_row_hashes[y] = 0;
            enc->hash_next[y] = -1;
            prev_h = 0;
        }
    }
}

/* Single unified bypass transition helper (P0-5: guarantees identical state machine for both paths) */
static int emit_bypass_frame(tc_encoder_t* enc,
                             uint8_t* dst,
                             size_t* out_size,
                             tc_frame_stats_t& stats,
                             tc_frame_stats_t* out_stats,
                             tc_tile_type_t* out_tile_map) {
    const uint32_t W = enc->cfg.width;
    const uint32_t H = enc->cfg.height;
    const uint32_t total = enc->num_tiles;

    enc->in_bypass = true;
    enc->has_prev = false;
    enc->row_index_valid = false;
    ++enc->consecutive_video_frames;
    std::fill(enc->tile_state.begin(), enc->tile_state.end(), kStateVideo);

    stats.bypass_video = 1;
    stats.ui_444_tiles = 0;
    stats.copy_rect_tiles = 0;
    stats.skip_tiles = 0;
    stats.video_rect_tiles = total;
    stats.needs_refresh_tiles = 0;
    stats.encoded_bytes = (uint32_t)kFrameHeaderSize;
    stats.encode_ms = 0.0;

    if (out_tile_map)
        std::fill(out_tile_map, out_tile_map + total, TC_TILE_VIDEO_RECT);

    const uint32_t cur_seq = ++enc->frame_seq;
    write_u32(dst + 0, TC_MAGIC);
    dst[4] = (uint8_t)TC_VERSION;
    dst[5] = kFlagBypassVideo;
    dst[6] = enc->cfg.near_lossless_shift;
    dst[7] = 0;
    write_u16(dst + 8,  (uint16_t)W);
    write_u16(dst + 10, (uint16_t)H);
    write_u32(dst + 12, 0u);
    write_u32(dst + 16, cur_seq);
    write_u32(dst + 20, 0u);
    *out_size = kFrameHeaderSize;
    if (out_stats)
        *out_stats = stats;
    return TC_OK;
}

static bool copy_src_region_is_exact(const tc_encoder_t* enc,
                                     uint32_t sx, uint32_t sy, uint32_t tw, uint32_t th) {
    const uint32_t tx0 = sx / TC_TILE_SIZE;
    const uint32_t ty0 = sy / TC_TILE_SIZE;
    const uint32_t tx1 = (sx + tw - 1u) / TC_TILE_SIZE;
    const uint32_t ty1 = (sy + th - 1u) / TC_TILE_SIZE;
    for (uint32_t ty = ty0; ty <= ty1; ++ty) {
        for (uint32_t tx = tx0; tx <= tx1; ++tx) {
            if (enc->tile_state[ty * enc->cols + tx] != kStateExact)
                return false;
        }
    }
    return true;
}

int tc_encode_frame(tc_encoder_t* enc,
                    const uint8_t* bgra,
                    uint32_t stride,
                    uint8_t* dst,
                    size_t dst_cap,
                    size_t* out_size,
                    tc_frame_stats_t* out_stats,
                    tc_tile_type_t* out_tile_map) {
    if (!enc || !bgra || !dst || !out_size)
        return TC_ERR_INVALID_ARG;
    if (stride < enc->cfg.width * 4u)
        return TC_ERR_INVALID_ARG;
    if (dst_cap < kFrameHeaderSize)
        return TC_ERR_BUFFER_SMALL;

    const tc_kernels_t* k = tc_get_kernels();
    const uint32_t W = enc->cfg.width;
    const uint32_t H = enc->cfg.height;
    const uint32_t cols = enc->cols;
    const uint32_t rows = enc->rows;
    const uint32_t total = enc->num_tiles;

    tc_frame_stats_t stats{};
    stats.total_tiles = total;

    /* ---- Stage 0: Ultra-fast <0.15ms Early-Probe Fullscreen Video/Game Bypass ---- */
    if (enc->cfg.enable_hybrid_video_routing && enc->cfg.video_bypass_threshold_pct > 0 &&
        (enc->has_prev || enc->in_bypass) && cols >= 6u && rows >= 4u) {
        const auto t_p0 = Clock::now();
        uint32_t video_probes = 0;
        uint32_t dirty_probes = 0;
        uint64_t cur_hashes[24];
        int pi = 0;
        for (uint32_t gy = 0; gy < 4u; ++gy) {
            const uint32_t ty = (gy * rows + rows / 8u) / 4u;
            const uint32_t y0 = ty * TC_TILE_SIZE;
            const uint32_t th = std::min<uint32_t>(TC_TILE_SIZE, H - y0);
            for (uint32_t gx = 0; gx < 6u; ++gx, ++pi) {
                const uint32_t tx = (gx * cols + cols / 12u) / 6u;
                const uint32_t x0 = tx * TC_TILE_SIZE;
                const uint32_t tw = std::min<uint32_t>(TC_TILE_SIZE, W - x0);
                const uint8_t* tp = bgra + (size_t)y0 * stride + x0 * 4u;
                const uint64_t h = k->row_hash(tp + (size_t)(th / 2u) * stride, tw * 4u);
                cur_hashes[pi] = h;
                const bool changed = enc->in_bypass
                    ? (h != enc->prev_probe_hashes[pi])
                    : (k->tile_diff(tp, stride, enc->prev_bgra.data() + (size_t)y0 * enc->prev_stride + x0 * 4u,
                                    enc->prev_stride, tw, th) != 0);
                if (changed) {
                    ++dirty_probes;
                    if (tile_looks_like_video(tp, stride, tw, th))
                        ++video_probes;
                }
            }
        }
        std::memcpy(enc->prev_probe_hashes, cur_hashes, sizeof(cur_hashes));
        if (video_probes * 100u >= 24u * (uint32_t)enc->cfg.video_bypass_threshold_pct && dirty_probes >= 14u) {
            stats.classify_ms = ms_since(t_p0);
            return emit_bypass_frame(enc, dst, out_size, stats, out_stats, out_tile_map);
        }
        if (enc->in_bypass) {
            /* Exited fullscreen video/game -> force clean 4:4:4 keyframe refresh */
            enc->in_bypass = false;
            enc->has_prev = false;
            enc->row_index_valid = false;
        }
    } else if (enc->in_bypass) {
        /* Exiting bypass on small resolutions (< 6x4 tiles) also forces independent keyframe (P0-5) */
        enc->in_bypass = false;
        enc->has_prev = false;
        enc->row_index_valid = false;
    }

    const bool is_keyframe = !enc->has_prev;

    /* ---- Stage 1: Linear Row-Major SIMD Dirty-Tile Diff (Zero thread-spawn, 100% prefetcher-friendly) ---- */
    const auto t_diff0 = Clock::now();
    auto& dirty = enc->dirty_buf;
    std::memset(dirty.data(), is_keyframe ? 1 : 0, total);
    uint32_t dirty_count = is_keyframe ? total : 0u;

    if (!is_keyframe) {
        for (uint32_t ty = 0; ty < rows; ++ty) {
            const uint32_t y0 = ty * TC_TILE_SIZE;
            const uint32_t th = std::min<uint32_t>(TC_TILE_SIZE, H - y0);
            uint8_t* dirty_row = dirty.data() + (size_t)ty * cols;
            for (uint32_t r = 0; r < th; ++r) {
                const uint8_t* pa = bgra + (size_t)(y0 + r) * stride;
                const uint8_t* pb = enc->prev_bgra.data() + (size_t)(y0 + r) * enc->prev_stride;
                k->diff_row_tiles(pa, pb, W, dirty_row);
            }
        }
        for (uint32_t i = 0; i < total; ++i)
            dirty_count += dirty[i];
    }
    stats.diff_ms = ms_since(t_diff0);

    /* ---- Stage 2: Scroll / Block-Copy Detector (COPY_RECT(dx, dy)) ---- */
    const auto t_scroll0 = Clock::now();
    auto& tile_dx = enc->tile_dx_buf;
    auto& tile_dy = enc->tile_dy_buf;
    auto& is_copy = enc->is_copy_buf;
    std::memset(is_copy.data(), 0, total);

    if (!is_keyframe && enc->cfg.enable_scroll && dirty_count >= 4u) {
        if (!enc->row_index_valid) {
            build_prev_row_index(enc, k);
            enc->row_index_valid = true;
        }
        /* Vote for vertical scroll dy using sampled non-blank rows across frame */
        struct Cand { int16_t dx; int16_t dy; uint32_t votes; };
        Cand cands[32] = {};
        uint32_t num_cands = 0;

        auto add_vote = [&](int16_t dx, int16_t dy, uint32_t weight) {
            if (dx == 0 && dy == 0)
                return;
            for (uint32_t i = 0; i < num_cands; ++i) {
                if (cands[i].dx == dx && cands[i].dy == dy) {
                    cands[i].votes += weight;
                    return;
                }
            }
            if (num_cands < 32u) {
                cands[num_cands++] = {dx, dy, weight};
            } else {
                uint32_t min_i = 0;
                for (uint32_t i = 1; i < 32u; ++i)
                    if (cands[i].votes < cands[min_i].votes) min_i = i;
                if (weight > cands[min_i].votes)
                    cands[min_i] = {dx, dy, weight};
            }
        };

        const uint32_t step_y = std::max<uint32_t>(1u, H / 128u);
        for (uint32_t y0 = 1u; y0 < H; y0 += step_y) {
            /* Advance up to 8 rows to land on a vertical transition row (h(y) != h(y-1)) */
            uint64_t h = 0;
            uint32_t y = y0;
            bool found_edge = false;
            uint64_t h_prev = 0;
            hash_row_distributed(k, bgra + (size_t)(y0 - 1u) * stride, W, h_prev);
            for (uint32_t off = 0; off < 8u && y0 + off < H; ++off) {
                uint64_t hc = 0;
                if (hash_row_distributed(k, bgra + (size_t)(y0 + off) * stride, W, hc)) {
                    if (hc != h_prev) {
                        h = hc;
                        y = y0 + off;
                        found_edge = true;
                        break;
                    }
                    h_prev = hc;
                } else {
                    h_prev = 0;
                }
            }
            if (!found_edge)
                continue;
            const uint32_t bucket = (uint32_t)(h & (kHashBuckets - 1u));
            int32_t py = enc->hash_head[bucket];
            int32_t best_py = -1;
            int32_t best_abs_dy = 2048;
            int nmatch = 0;
            int probes = 0;
            while (py >= 0 && probes < 64) {
                if (enc->prev_row_hashes[py] == h) {
                    const int32_t dy = (int32_t)y - py;
                    const int32_t ady = std::abs(dy);
                    if (ady > 0 && ady < best_abs_dy) {
                        best_abs_dy = ady;
                        best_py = py;
                    }
                    ++nmatch;
                }
                py = enc->hash_next[py];
                ++probes;
            }
            if (best_py >= 0) {
                const uint32_t w_vote = (nmatch == 1) ? 8u : (nmatch <= 4) ? 3u : 1u;
                add_vote(0, (int16_t)((int32_t)y - best_py), w_vote);
            }
        }

        /* Also probe horizontal scroll on a middle dirty tile if vertical votes are weak */
        uint32_t best_votes = 0;
        for (uint32_t i = 0; i < num_cands; ++i)
            best_votes = std::max(best_votes, cands[i].votes);

        if (best_votes < 6u && W >= 128u) {
            const uint32_t mid_y = H / 2u;
            const uint32_t probe_x = W / 3u;
            const uint32_t probe_w = std::min<uint32_t>(32u, W - probe_x);
            const uint8_t* cur_p = bgra + (size_t)mid_y * stride + probe_x * 4u;
            const uint8_t* prv_row = enc->prev_bgra.data() + (size_t)mid_y * enc->prev_stride;
            const int32_t max_dx = std::min<int32_t>(256, (int32_t)probe_x);
            for (int32_t dx = -max_dx; dx <= max_dx; dx += 4) {
                if (dx == 0) continue;
                const int32_t sx = (int32_t)probe_x - dx;
                if (sx < 0 || (uint32_t)sx + probe_w > W) continue;
                if (std::memcmp(cur_p, prv_row + (size_t)sx * 4u, probe_w * 4u) == 0) {
                    add_vote((int16_t)dx, 0, 10u);
                    break;
                }
            }
        }

        /* Insertion sort small candidate array */
        for (uint32_t i = 1; i < num_cands; ++i) {
            Cand key = cands[i];
            uint32_t j = i;
            while (j > 0 && cands[j - 1].votes < key.votes) {
                cands[j] = cands[j - 1];
                --j;
            }
            cands[j] = key;
        }
        const uint32_t try_n = std::min<uint32_t>(num_cands, 4u);

        if (try_n > 0) {
            uint32_t best_matches = 0;
            for (uint32_t ci = 0; ci < try_n; ++ci) {
                const int16_t dx = cands[ci].dx;
                const int16_t dy = cands[ci].dy;
                uint32_t matched = 0;
                for (uint32_t ty = 0; ty < rows; ++ty) {
                    const uint32_t y0 = ty * TC_TILE_SIZE;
                    const uint32_t th = std::min<uint32_t>(TC_TILE_SIZE, H - y0);
                    const int32_t sy = (int32_t)y0 - (int32_t)dy;
                    if (sy < 0 || (uint32_t)sy + th > H)
                        continue;
                    for (uint32_t tx = 0; tx < cols; ++tx) {
                        const uint32_t tid = ty * cols + tx;
                        if (!dirty[tid] || is_copy[tid])
                            continue;
                        const uint32_t x0 = tx * TC_TILE_SIZE;
                        const uint32_t tw = std::min<uint32_t>(TC_TILE_SIZE, W - x0);
                        const int32_t sx = (int32_t)x0 - (int32_t)dx;
                        if (sx < 0 || (uint32_t)sx + tw > W)
                            continue;
                        /* P1-1: Never COPY_RECT from a lossy VIDEO_RECT / NeedsRefresh region! */
                        if (!copy_src_region_is_exact(enc, (uint32_t)sx, (uint32_t)sy, tw, th))
                            continue;
                        if (k->tile_diff(bgra + (size_t)y0 * stride + x0 * 4u, stride,
                                         enc->prev_bgra.data() + (size_t)sy * enc->prev_stride + (size_t)sx * 4u,
                                         enc->prev_stride, tw, th) == 0) {
                            is_copy[tid] = 1u;
                            tile_dx[tid] = dx;
                            tile_dy[tid] = dy;
                            ++matched;
                        }
                    }
                }
                if (matched > best_matches) {
                    best_matches = matched;
                    stats.dominant_scroll_dx = dx;
                    stats.dominant_scroll_dy = dy;
                }
            }
        }
    }
    stats.scroll_ms = ms_since(t_scroll0);

    /* ---- Stage 3: Hybrid Classifier (SKIP / COPY_RECT / UI_444 / VIDEO_RECT + Video Bypass) ---- */
    const auto t_cls0 = Clock::now();
    auto& tmap = enc->tmap_buf;
    auto& ui_encode_list = enc->ui_encode_list_buf;
    ui_encode_list.clear();

    for (uint32_t ty = 0; ty < rows; ++ty) {
        const uint32_t y0 = ty * TC_TILE_SIZE;
        const uint32_t th = std::min<uint32_t>(TC_TILE_SIZE, H - y0);
        for (uint32_t tx = 0; tx < cols; ++tx) {
            const uint32_t tid = ty * cols + tx;
            if (!dirty[tid]) {
                enc->tile_video_streak[tid] = 0;
                /* P1-1: Only SKIP if tile reference is Exact. If it was Video, refresh to Exact! */
                if (enc->tile_state[tid] == kStateExact) {
                    tmap[tid] = TC_TILE_SKIP;
                    ++stats.skip_tiles;
                } else {
                    enc->tile_state[tid] = kStateNeedsRefresh;
                    tmap[tid] = TC_TILE_UI_444;
                    ++stats.ui_444_tiles;
                    ui_encode_list.push_back(tid);
                }
                continue;
            }
            if (is_copy[tid]) {
                tmap[tid] = TC_TILE_COPY_RECT;
                enc->tile_video_streak[tid] = 0;
                ++stats.copy_rect_tiles;
                continue;
            }
            const uint32_t x0 = tx * TC_TILE_SIZE;
            const uint32_t tw = std::min<uint32_t>(TC_TILE_SIZE, W - x0);
            if (enc->cfg.enable_hybrid_video_routing && !is_keyframe &&
                tile_looks_like_video(bgra + (size_t)y0 * stride + x0 * 4u, stride, tw, th)) {
                if (enc->tile_video_streak[tid] < 255u)
                    ++enc->tile_video_streak[tid];
                tmap[tid] = TC_TILE_VIDEO_RECT;
                ++stats.video_rect_tiles;
            } else {
                enc->tile_video_streak[tid] = 0;
                tmap[tid] = TC_TILE_UI_444;
                ++stats.ui_444_tiles;
                ui_encode_list.push_back(tid);
            }
        }
    }
    stats.classify_ms = ms_since(t_cls0);

    /* Fast full-frame video/game bypass check (unified state machine via emit_bypass_frame, P0-5) */
    const bool bypass_video =
        enc->cfg.enable_hybrid_video_routing &&
        enc->cfg.video_bypass_threshold_pct > 0 &&
        !is_keyframe &&
        (stats.video_rect_tiles * 100u >= total * (uint32_t)enc->cfg.video_bypass_threshold_pct);

    if (bypass_video) {
        return emit_bypass_frame(enc, dst, out_size, stats, out_stats, out_tile_map);
    }
    enc->consecutive_video_frames = 0;

    /* ---- Stage 4: Encode UI_444 tiles (budget-aware early stop so deferred tiles don't waste CPU!) ---- */
    const auto t_enc0 = Clock::now();
    const uint32_t num_ui = (uint32_t)ui_encode_list.size();
    const size_t budget = (enc->cfg.max_frame_bytes > 0)
                              ? std::min<size_t>(dst_cap, enc->cfg.max_frame_bytes)
                              : dst_cap;

    /* Compute exact non-UI record overhead upfront (8B per COPY_RECT, 4B per VIDEO_RECT) */
    size_t fixed_non_ui_bytes = kFrameHeaderSize;
    for (uint32_t tid = 0; tid < total; ++tid) {
        if (tmap[tid] == TC_TILE_COPY_RECT) fixed_non_ui_bytes += 8u;
        else if (tmap[tid] == TC_TILE_VIDEO_RECT) fixed_non_ui_bytes += 4u;
    }

    auto encode_range = [&](uint32_t begin_idx, uint32_t end_idx) {
        TileScratch sc;
        for (uint32_t idx = begin_idx; idx < end_idx; ++idx) {
            const uint32_t tid = ui_encode_list[idx];
            const uint32_t ty = tid / cols;
            const uint32_t tx = tid % cols;
            const uint32_t x0 = tx * TC_TILE_SIZE;
            const uint32_t y0 = ty * TC_TILE_SIZE;
            const uint32_t tw = std::min<uint32_t>(TC_TILE_SIZE, W - x0);
            const uint32_t th = std::min<uint32_t>(TC_TILE_SIZE, H - y0);
            encode_ui444_tile(k, bgra + (size_t)y0 * stride + x0 * 4u, stride,
                              tw, th, enc->cfg.near_lossless_shift, enc->cfg.entropy_mode,
                              sc, enc->tile_results[tid]);
        }
    };

    uint32_t encoded_ui_count = num_ui;
    if (enc->cfg.max_frame_bytes > 0 && num_ui > 0) {
        /* Encode in small batches and stop once budget is filled — avoids wasted entropy work on 4K! */
        size_t est_bytes = fixed_non_ui_bytes;
        uint32_t idx = 0;
        while (idx < num_ui) {
            const uint32_t batch_end = std::min<uint32_t>(idx + 32u, num_ui);
            encode_range(idx, batch_end);
            for (uint32_t j = idx; j < batch_end; ++j) {
                const uint32_t tid = ui_encode_list[j];
                const size_t rec_sz = 8u + enc->tile_results[tid].payload.size();
                const size_t rem_video_reserve = (size_t)(num_ui - j - 1u) * 4u;
                if (est_bytes + rec_sz + rem_video_reserve > budget) {
                    /* Demote j..num_ui-1 directly without entropy-encoding the rest! */
                    for (uint32_t d = j; d < num_ui; ++d) {
                        const uint32_t dtid = ui_encode_list[d];
                        tmap[dtid] = TC_TILE_VIDEO_RECT;
                        enc->tile_state[dtid] = kStateNeedsRefresh;
                    }
                    encoded_ui_count = j;
                    idx = num_ui;
                    break;
                }
                est_bytes += rec_sz;
            }
            if (idx < num_ui)
                idx = batch_end;
        }
    } else {
        const uint32_t nthreads = (enc->cfg.num_threads > 1u && num_ui >= 16u)
                                      ? std::min<uint32_t>(enc->cfg.num_threads, 16u)
                                      : 1u;
        if (nthreads == 1u) {
            encode_range(0, num_ui);
        } else {
            std::vector<std::thread> threads;
            threads.reserve(nthreads - 1u);
            const uint32_t chunk = (num_ui + nthreads - 1u) / nthreads;
            for (uint32_t t = 1; t < nthreads; ++t) {
                const uint32_t b = std::min(t * chunk, num_ui);
                const uint32_t e = std::min((t + 1u) * chunk, num_ui);
                if (b < e)
                    threads.emplace_back(encode_range, b, e);
            }
            encode_range(0, std::min(chunk, num_ui));
            for (auto& th : threads)
                th.join();
        }
    }
    (void)encoded_ui_count;

    /* ---- Stage 5: Deterministic Bitstream Serialization + Strict Budget Enforcement ---- */
    /* Precompute exact remaining non-SKIP bytes for every suffix so budget is 100% guaranteed (P0-3) */
    size_t suffix_fixed_bytes = 0;
    for (uint32_t tid = 0; tid < total; ++tid) {
        if (tmap[tid] == TC_TILE_COPY_RECT) suffix_fixed_bytes += 8u;
        else if (tmap[tid] == TC_TILE_VIDEO_RECT) suffix_fixed_bytes += 4u;
        else if (tmap[tid] == TC_TILE_UI_444) suffix_fixed_bytes += 4u; /* worst-case fallback */
    }

    size_t op = kFrameHeaderSize;
    uint32_t num_records = 0;
    stats.ui_444_tiles = 0;
    stats.video_rect_tiles = 0;
    stats.copy_rect_tiles = 0;
    stats.skip_tiles = 0;
    stats.needs_refresh_tiles = 0;

    for (uint32_t tid = 0; tid < total; ++tid) {
        tc_tile_type_t tt = tmap[tid];
        if (tt == TC_TILE_SKIP) {
            ++stats.skip_tiles;
            continue;
        }
        const size_t my_min = (tt == TC_TILE_COPY_RECT) ? 8u : 4u;
        suffix_fixed_bytes -= my_min;

        if (tt == TC_TILE_UI_444) {
            const auto& r = enc->tile_results[tid];
            const size_t rec_size = 8u + r.payload.size();
            if (enc->cfg.max_frame_bytes > 0 && op + rec_size + suffix_fixed_bytes > budget) {
                tt = TC_TILE_VIDEO_RECT;
                tmap[tid] = TC_TILE_VIDEO_RECT;
                enc->tile_state[tid] = kStateNeedsRefresh;
            } else {
                if (op + rec_size > budget) return TC_ERR_BUFFER_SMALL;
                write_u16(dst + op, (uint16_t)tid);
                dst[op + 2] = (uint8_t)TC_TILE_UI_444;
                dst[op + 3] = r.submode;
                write_u16(dst + op + 4, (uint16_t)r.raw_len);
                write_u16(dst + op + 6, (uint16_t)r.payload.size());
                std::memcpy(dst + op + 8, r.payload.data(), r.payload.size());
                op += rec_size;
                enc->tile_state[tid] = kStateExact;
                ++stats.ui_444_tiles;
                ++num_records;
                continue;
            }
        }

        if (tt == TC_TILE_VIDEO_RECT) {
            if (op + 4u > budget) return TC_ERR_BUFFER_SMALL;
            write_u16(dst + op, (uint16_t)tid);
            dst[op + 2] = (uint8_t)TC_TILE_VIDEO_RECT;
            dst[op + 3] = 0u;
            op += 4u;
            if (enc->tile_state[tid] == kStateNeedsRefresh)
                ++stats.needs_refresh_tiles;
            else
                enc->tile_state[tid] = kStateVideo;
            ++stats.video_rect_tiles;
            ++num_records;
        } else if (tt == TC_TILE_COPY_RECT) {
            if (op + 8u > budget) return TC_ERR_BUFFER_SMALL;
            write_u16(dst + op, (uint16_t)tid);
            dst[op + 2] = (uint8_t)TC_TILE_COPY_RECT;
            dst[op + 3] = 0u;
            write_u16(dst + op + 4, (uint16_t)tile_dx[tid]);
            write_u16(dst + op + 6, (uint16_t)tile_dy[tid]);
            op += 8u;
            enc->tile_state[tid] = kStateExact;
            ++stats.copy_rect_tiles;
            ++num_records;
        }
    }

    const uint32_t prev_seq = is_keyframe ? 0u : enc->frame_seq;
    const uint32_t cur_seq  = ++enc->frame_seq;

    write_u32(dst + 0, TC_MAGIC);
    dst[4] = (uint8_t)TC_VERSION;
    dst[5] = (uint8_t)((is_keyframe ? kFlagKeyframe : 0u) | (stats.copy_rect_tiles > 0 ? kFlagHasCopyRect : 0u));
    dst[6] = enc->cfg.near_lossless_shift;
    dst[7] = 0u;
    write_u16(dst + 8,  (uint16_t)W);
    write_u16(dst + 10, (uint16_t)H);
    write_u32(dst + 12, num_records);
    write_u32(dst + 16, cur_seq);
    write_u32(dst + 20, prev_seq);

    stats.encode_ms = ms_since(t_enc0);
    stats.encoded_bytes = (uint32_t)op;

    /* Update ONLY dirty tiles in reference frame; defer row-index rebuild lazily until scroll check! */
    if (dirty_count > 0) {
        if (is_keyframe || dirty_count * 2u >= total) {
            for (uint32_t y = 0; y < H; ++y)
                std::memcpy(enc->prev_bgra.data() + (size_t)y * enc->prev_stride,
                            bgra + (size_t)y * stride, W * 4u);
        } else {
            for (uint32_t ty = 0; ty < rows; ++ty) {
                const uint32_t y0 = ty * TC_TILE_SIZE;
                const uint32_t th = std::min<uint32_t>(TC_TILE_SIZE, H - y0);
                for (uint32_t tx = 0; tx < cols; ++tx) {
                    if (!dirty[ty * cols + tx])
                        continue;
                    const uint32_t x0 = tx * TC_TILE_SIZE;
                    const uint32_t tw = std::min<uint32_t>(TC_TILE_SIZE, W - x0);
                    for (uint32_t r = 0; r < th; ++r) {
                        std::memcpy(enc->prev_bgra.data() + (size_t)(y0 + r) * enc->prev_stride + x0 * 4u,
                                    bgra + (size_t)(y0 + r) * stride + x0 * 4u,
                                    tw * 4u);
                    }
                }
            }
        }
        enc->row_index_valid = false;
        enc->has_prev = true;
    }

    *out_size = op;
    if (out_stats)
        *out_stats = stats;
    if (out_tile_map)
        std::memcpy(out_tile_map, tmap.data(), total * sizeof(tc_tile_type_t));
    return TC_OK;
}

tc_decoder_t* tc_decoder_create(uint32_t width, uint32_t height) {
    if (width == 0 || height == 0 || width > 16384 || height > 16384)
        return nullptr;
    auto* dec = new (std::nothrow) tc_decoder();
    if (!dec)
        return nullptr;
    dec->width = width;
    dec->height = height;
    dec->cols = tc_tile_cols(width);
    dec->rows = tc_tile_rows(height);
    dec->stride = ((width * 4u) + 63u) & ~63u;
    try {
        dec->prev_bgra.resize((size_t)dec->stride * height, 0);
        dec->curr_bgra.resize((size_t)dec->stride * height, 0);
        dec->seen_tid.resize((size_t)dec->cols * dec->rows, 0);
        dec->staged_tiles.resize(64u * TC_TILE_SIZE * TC_TILE_SIZE * 4u, 0);
    } catch (...) {
        delete dec;
        return nullptr;
    }
    return dec;
}

void tc_decoder_destroy(tc_decoder_t* dec) {
    delete dec;
}

void tc_decoder_reset(tc_decoder_t* dec) {
    if (!dec)
        return;
    dec->has_prev = false;
    dec->needs_keyframe = false;
    dec->last_seq = 0;
    std::fill(dec->prev_bgra.begin(), dec->prev_bgra.end(), 0);
    std::fill(dec->curr_bgra.begin(), dec->curr_bgra.end(), 0);
}

int tc_decoder_needs_keyframe(const tc_decoder_t* dec) {
    return (dec && dec->needs_keyframe) ? 1 : 0;
}

uint32_t tc_decoder_last_seq(const tc_decoder_t* dec) {
    return dec ? dec->last_seq : 0u;
}

const uint8_t* tc_decoder_framebuffer(const tc_decoder_t* dec, uint32_t* out_stride) {
    if (!dec)
        return nullptr;
    if (out_stride)
        *out_stride = dec->stride;
    return dec->prev_bgra.data();
}

static int decode_impl(tc_decoder_t* dec,
                       const uint8_t* src,
                       size_t src_size,
                       const uint8_t* base_bgra,
                       uint32_t base_stride,
                       uint8_t* bgra_out,
                       uint32_t out_stride,
                       tc_tile_type_t* out_tile_map) {
    if (!dec || !src)
        return TC_ERR_INVALID_ARG;
    if (bgra_out && out_stride < dec->width * 4u)
        return TC_ERR_INVALID_ARG;
    if (base_bgra && base_stride < dec->width * 4u)
        return TC_ERR_INVALID_ARG;
    if (src_size < kFrameHeaderSize)
        return TC_ERR_CORRUPT_DATA;

    if (read_u32(src + 0) != TC_MAGIC || src[4] != TC_VERSION)
        return TC_ERR_CORRUPT_DATA;

    const uint8_t flags       = src[5];
    const uint8_t q_shift     = src[6];
    const uint32_t w          = read_u16(src + 8);
    const uint32_t h          = read_u16(src + 10);
    const uint32_t num_recs   = read_u32(src + 12);
    const uint32_t frame_seq  = read_u32(src + 16);
    const uint32_t base_seq   = read_u32(src + 20);

    if (w != dec->width || h != dec->height || q_shift > 2u)
        return TC_ERR_DIMENSION;

    const uint32_t cols = dec->cols;
    const uint32_t rows = dec->rows;
    const uint32_t total = cols * rows;

    if (flags & kFlagBypassVideo) {
        if (num_recs != 0 || src_size != kFrameHeaderSize)
            return TC_ERR_CORRUPT_DATA;
        /* Fullscreen video/game bypass: discard stale UI overlay so old UI never ghosts over H.264/AV1! */
        dec->has_prev = false;
        dec->needs_keyframe = false;
        dec->last_seq = 0;
        if (out_tile_map) {
            for (uint32_t i = 0; i < total; ++i)
                out_tile_map[i] = TC_TILE_VIDEO_RECT;
        }
        /* P0-4: Never return TC_OK with uninitialized output when base_bgra is missing! */
        if (!base_bgra)
            return TC_ERR_NEED_BASE_FRAME;
        for (uint32_t y = 0; y < h; ++y) {
            std::memcpy(dec->prev_bgra.data() + (size_t)y * dec->stride, base_bgra + (size_t)y * base_stride, w * 4u);
            if (bgra_out)
                std::memcpy(bgra_out + (size_t)y * out_stride, base_bgra + (size_t)y * base_stride, w * 4u);
        }
        return TC_OK;
    }

    const bool is_keyframe = (flags & kFlagKeyframe) != 0;
    if (!is_keyframe) {
        /* Delta-chain integrity check: NEVER apply delta/COPY_RECT on a mismatched base! */
        if (!dec->has_prev || dec->needs_keyframe || base_seq != dec->last_seq) {
            dec->needs_keyframe = true;
            return TC_ERR_NEED_KEYFRAME;
        }
    }

    /* ---- Pass 1: Strict Wire Validation (zero framebuffer mutation before full validation, P0-6 & P2) ---- */
    const bool use_double_buf = (flags & kFlagHasCopyRect) != 0;
    if (is_keyframe && (use_double_buf || num_recs != total))
        return TC_ERR_CORRUPT_DATA;
    if (num_recs > total)
        return TC_ERR_CORRUPT_DATA;

    std::memset(dec->seen_tid.data(), 0, total);
    size_t scan_ip = kFrameHeaderSize;
    for (uint32_t r = 0; r < num_recs; ++r) {
        if (scan_ip + 4u > src_size)
            return TC_ERR_CORRUPT_DATA;
        const uint32_t tid = read_u16(src + scan_ip);
        const uint8_t type = src[scan_ip + 2];
        const uint8_t sub  = src[scan_ip + 3];
        scan_ip += 4u;
        if (tid >= total || dec->seen_tid[tid])
            return TC_ERR_CORRUPT_DATA;
        dec->seen_tid[tid] = 1u;

        const uint32_t ty = tid / cols;
        const uint32_t tx = tid % cols;
        const uint32_t x0 = tx * TC_TILE_SIZE;
        const uint32_t y0 = ty * TC_TILE_SIZE;
        const uint32_t tw = std::min<uint32_t>(TC_TILE_SIZE, w - x0);
        const uint32_t th = std::min<uint32_t>(TC_TILE_SIZE, h - y0);

        if (type == TC_TILE_VIDEO_RECT) {
            /* P0-4: VIDEO_RECT without a matching base_bgra frame MUST fail cleanly before commit! */
            if (!base_bgra)
                return TC_ERR_NEED_BASE_FRAME;
            continue;
        } else if (type == TC_TILE_COPY_RECT) {
            if (!use_double_buf || is_keyframe || scan_ip + 4u > src_size)
                return TC_ERR_CORRUPT_DATA;
            const int16_t dx = (int16_t)read_u16(src + scan_ip);
            const int16_t dy = (int16_t)read_u16(src + scan_ip + 2);
            scan_ip += 4u;
            const int32_t sx = (int32_t)x0 - (int32_t)dx;
            const int32_t sy = (int32_t)y0 - (int32_t)dy;
            if (sx < 0 || sy < 0 || (uint32_t)sx + tw > w || (uint32_t)sy + th > h)
                return TC_ERR_CORRUPT_DATA;
        } else if (type == TC_TILE_UI_444) {
            if (scan_ip + 4u > src_size)
                return TC_ERR_CORRUPT_DATA;
            const uint32_t raw_len  = read_u16(src + scan_ip);
            const uint32_t comp_len = read_u16(src + scan_ip + 2);
            scan_ip += 4u;
            if (scan_ip + comp_len > src_size)
                return TC_ERR_CORRUPT_DATA;
            if (sub == kSubSolid) {
                if (comp_len != 4u) return TC_ERR_CORRUPT_DATA;
            } else if (sub == kSubRaw) {
                if (comp_len != raw_len || raw_len > sizeof(TileScratch::sym)) return TC_ERR_CORRUPT_DATA;
            } else if (sub == kSubRleLz4 || sub == kSubRans4) {
                if (raw_len > sizeof(TileScratch::sym)) return TC_ERR_CORRUPT_DATA;
            } else {
                return TC_ERR_CORRUPT_DATA;
            }
            scan_ip += comp_len;
        } else {
            return TC_ERR_CORRUPT_DATA;
        }
    }
    /* Exact payload consumption check (zero trailing garbage) */
    if (scan_ip != src_size)
        return TC_ERR_CORRUPT_DATA;

    /* ---- Pass 2: Transactional Decode (100% atomic: dec->prev_bgra NEVER mutated on any error!) ---- */
    const bool stage_small = (!use_double_buf && num_recs <= 64u);
    uint8_t* dst_fb = stage_small ? nullptr : dec->curr_bgra.data();
    if (!stage_small) {
        if (!is_keyframe && dec->has_prev)
            std::memcpy(dec->curr_bgra.data(), dec->prev_bgra.data(), (size_t)dec->stride * h);
        else if (!is_keyframe)
            std::fill(dec->curr_bgra.begin(), dec->curr_bgra.end(), 0);
    }

    struct StagedEntry { uint32_t x0, y0, tw, th, slot; };
    StagedEntry staged_meta[64];
    uint32_t staged_count = 0;

    const tc_kernels_t* k = tc_get_kernels();
    TileScratch sc;
    size_t ip = kFrameHeaderSize;

    for (uint32_t r = 0; r < num_recs; ++r) {
        const uint32_t tid = read_u16(src + ip);
        const uint8_t type = src[ip + 2];
        const uint8_t sub  = src[ip + 3];
        ip += 4u;

        const uint32_t ty = tid / cols;
        const uint32_t tx = tid % cols;
        const uint32_t x0 = tx * TC_TILE_SIZE;
        const uint32_t y0 = ty * TC_TILE_SIZE;
        const uint32_t tw = std::min<uint32_t>(TC_TILE_SIZE, w - x0);
        const uint32_t th = std::min<uint32_t>(TC_TILE_SIZE, h - y0);

        uint8_t* tile_dst = nullptr;
        uint32_t tile_dst_stride = 0;
        if (stage_small) {
            const uint32_t slot = staged_count++;
            staged_meta[slot] = {x0, y0, tw, th, slot};
            tile_dst = dec->staged_tiles.data() + (size_t)slot * TC_TILE_SIZE * TC_TILE_SIZE * 4u;
            tile_dst_stride = tw * 4u;
        } else {
            tile_dst = dst_fb + (size_t)y0 * dec->stride + x0 * 4u;
            tile_dst_stride = dec->stride;
        }

        if (type == TC_TILE_VIDEO_RECT) {
            if (base_bgra) {
                for (uint32_t row = 0; row < th; ++row) {
                    std::memcpy(tile_dst + (size_t)row * tile_dst_stride,
                                base_bgra + (size_t)(y0 + row) * base_stride + x0 * 4u,
                                tw * 4u);
                }
            } else if (stage_small) {
                /* Preserve existing prev_bgra pixels if no base_bgra supplied */
                for (uint32_t row = 0; row < th; ++row) {
                    std::memcpy(tile_dst + (size_t)row * tile_dst_stride,
                                dec->prev_bgra.data() + (size_t)(y0 + row) * dec->stride + x0 * 4u,
                                tw * 4u);
                }
            }
            continue;
        }

        if (type == TC_TILE_COPY_RECT) {
            const int16_t dx = (int16_t)read_u16(src + ip);
            const int16_t dy = (int16_t)read_u16(src + ip + 2);
            ip += 4u;
            const int32_t sx = (int32_t)x0 - (int32_t)dx;
            const int32_t sy = (int32_t)y0 - (int32_t)dy;
            for (uint32_t row = 0; row < th; ++row) {
                std::memcpy(tile_dst + (size_t)row * tile_dst_stride,
                            dec->prev_bgra.data() + (size_t)(sy + (int32_t)row) * dec->stride + (size_t)sx * 4u,
                            tw * 4u);
            }
            continue;
        }

        if (type == TC_TILE_UI_444) {
            const uint32_t raw_len  = read_u16(src + ip);
            const uint32_t comp_len = read_u16(src + ip + 2);
            ip += 4u;
            const uint8_t* payload = src + ip;
            ip += comp_len;

            if (sub == kSubSolid) {
                uint32_t px;
                std::memcpy(&px, payload, 4);
                for (uint32_t row = 0; row < th; ++row) {
                    uint8_t* dst_row = tile_dst + (size_t)row * tile_dst_stride;
                    for (uint32_t col = 0; col < tw; ++col)
                        std::memcpy(dst_row + col * 4u, &px, 4);
                }
                continue;
            }

            const uint8_t* sym_ptr = nullptr;
            if (sub == kSubRaw) {
                sym_ptr = payload;
            } else if (sub == kSubRleLz4) {
                if (tc_rlelz4_decompress(payload, comp_len, sc.sym, raw_len) != TC_OK)
                    return TC_ERR_CORRUPT_DATA;
                sym_ptr = sc.sym;
            } else if (sub == kSubRans4) {
                if (tc_rans4_decompress(payload, comp_len, sc.sym, raw_len) != TC_OK)
                    return TC_ERR_CORRUPT_DATA;
                sym_ptr = sc.sym;
            }

            int all_opaque = 1;
            const int rc = unpack_ycocgr_deltas(sym_ptr, raw_len, tw, th, q_shift, sc, &all_opaque);
            if (rc != TC_OK)
                return rc;

            k->ycocgr_to_bgra(sc.y, sc.co, sc.cg, sc.a, all_opaque, tw, th, tile_dst, tile_dst_stride);
            continue;
        }
    }

    /* ---- Atomic Commit: all records validated & decoded cleanly! ---- */
    if (stage_small) {
        for (uint32_t i = 0; i < staged_count; ++i) {
            const auto& e = staged_meta[i];
            const uint8_t* src_t = dec->staged_tiles.data() + (size_t)e.slot * TC_TILE_SIZE * TC_TILE_SIZE * 4u;
            for (uint32_t row = 0; row < e.th; ++row) {
                std::memcpy(dec->prev_bgra.data() + (size_t)(e.y0 + row) * dec->stride + e.x0 * 4u,
                            src_t + (size_t)row * e.tw * 4u,
                            e.tw * 4u);
            }
        }
    } else {
        dec->prev_bgra.swap(dec->curr_bgra);
    }

    if (out_tile_map) {
        for (uint32_t i = 0; i < total; ++i)
            out_tile_map[i] = TC_TILE_SKIP;
        size_t map_ip = kFrameHeaderSize;
        for (uint32_t r = 0; r < num_recs; ++r) {
            const uint32_t tid = read_u16(src + map_ip);
            const uint8_t type = src[map_ip + 2];
            out_tile_map[tid] = (tc_tile_type_t)type;
            map_ip += 4u;
            if (type == TC_TILE_COPY_RECT) map_ip += 4u;
            else if (type == TC_TILE_UI_444) {
                const uint32_t comp_len = read_u16(src + map_ip + 2);
                map_ip += 4u + comp_len;
            }
        }
    }

    dec->has_prev = true;
    dec->needs_keyframe = false;
    dec->last_seq = frame_seq;

    if (bgra_out) {
        for (uint32_t y = 0; y < h; ++y)
            std::memcpy(bgra_out + (size_t)y * out_stride, dec->prev_bgra.data() + (size_t)y * dec->stride, w * 4u);
    }
    return TC_OK;
}

int tc_decode_frame(tc_decoder_t* dec,
                    const uint8_t* src,
                    size_t src_size,
                    uint8_t* bgra_out,
                    uint32_t stride,
                    tc_tile_type_t* out_tile_map) {
    return decode_impl(dec, src, src_size, nullptr, 0, bgra_out, stride, out_tile_map);
}

int tc_composite_over_base(tc_decoder_t* dec,
                           const uint8_t* src,
                           size_t src_size,
                           const uint8_t* base_bgra,
                           uint32_t base_stride,
                           uint8_t* out_bgra,
                           uint32_t out_stride,
                           tc_tile_type_t* out_tile_map) {
    return decode_impl(dec, src, src_size, base_bgra, base_stride, out_bgra, out_stride, out_tile_map);
}

} /* extern "C" */
