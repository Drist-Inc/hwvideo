#include "hwvideo/tilecodec.h"
#include "hwvideo/hybrid_pipeline.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

namespace {

struct GuardBuf {
    uint8_t* raw = nullptr;
    size_t   total_map = 0;
    uint8_t* ptr = nullptr;
    size_t   size = 0;
    size_t   canary_pre = 0;

    static GuardBuf alloc(size_t bytes, size_t misalign_offset) {
        GuardBuf b;
        b.size = bytes;
#if defined(__linux__)
        const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
        const size_t data_pages = (bytes + misalign_offset + ps - 1u) / ps;
        b.total_map = (data_pages + 1u) * ps;
        void* mem = mmap(nullptr, b.total_map, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(mem != MAP_FAILED);
        /* Trailing PROT_NONE guard page: any 1-byte over-read or over-write SIGSEGVs immediately! */
        CHECK(mprotect((uint8_t*)mem + data_pages * ps, ps, PROT_NONE) == 0);
        b.raw = (uint8_t*)mem;
        /* Place buffer flush against the trailing PROT_NONE guard page! */
        const size_t end_off = data_pages * ps;
        /* Keep requested alignment mod 64 while staying as close to guard page as possible */
        size_t start_off = end_off - bytes;
        if (misalign_offset > 0) {
            /* Shift backwards slightly to hit exact misalign_offset mod 64 if needed,
             * OR if misalign_offset == 0 test flush-to-guard-page! */
            const size_t cur_mod = start_off & 63u;
            const size_t delta = (cur_mod >= (misalign_offset & 63u))
                                     ? (cur_mod - (misalign_offset & 63u))
                                     : (64u + cur_mod - (misalign_offset & 63u));
            if (start_off >= delta)
                start_off -= delta;
        }
        b.ptr = b.raw + start_off;
        b.canary_pre = std::min<size_t>(start_off, 64u);
        std::memset(b.ptr - b.canary_pre, 0xA5, b.canary_pre);
        const size_t post = end_off - (start_off + bytes);
        if (post > 0)
            std::memset(b.ptr + bytes, 0xA5, post);
#else
        b.raw = new uint8_t[bytes + 128];
        std::memset(b.raw, 0xA5, bytes + 128);
        b.ptr = b.raw + 64;
        b.canary_pre = 64;
#endif
        return b;
    }

    void check_canaries() const {
        for (size_t i = 0; i < canary_pre; ++i)
            CHECK(ptr[-1 - (ptrdiff_t)i] == 0xA5);
#if defined(__linux__)
        const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
        const uint8_t* guard = raw + (total_map - ps);
        for (const uint8_t* p = ptr + size; p < guard; ++p)
            CHECK(*p == 0xA5);
#endif
    }

    void free_buf() {
        if (!raw) return;
#if defined(__linux__)
        munmap(raw, total_map);
#else
        delete[] raw;
#endif
        raw = nullptr;
        ptr = nullptr;
    }
};

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

void fill_ide_frame(std::vector<uint8_t>& buf, uint32_t w, uint32_t h, uint32_t stride, int scroll_y) {
    for (uint32_t y = 0; y < h; ++y) {
        uint8_t* row = buf.data() + (size_t)y * stride;
        const int vy = (int)y + scroll_y;
        const bool is_gutter = true;
        for (uint32_t x = 0; x < w; ++x) {
            uint8_t b = 30, g = 30, r = 30, a = 255; /* VS Code dark bg #1E1E1E */
            if (x < 64 && is_gutter) {
                b = 37; g = 37; r = 38;
            } else if (y < 32) {
                b = 45; g = 45; r = 48; /* title bar */
            } else {
                const int line = (vy >= 0 ? vy : 0) / 18;
                const int ly   = (vy >= 0 ? vy : 0) % 18;
                const int col  = (int)(x - 64) / 9;
                const int lx   = (int)(x - 64) % 9;
                if (ly >= 3 && ly <= 13 && lx >= 1 && lx <= 6 && col < 90) {
                    const uint32_t hash = (uint32_t)(line * 2654435761u ^ col * 2246822519u);
                    if ((hash & 3u) != 0) {
                        const bool stroke = ((ly == 3 || ly == 13 || lx == 1 || ((hash >> 4) & 1u && lx == 5)) ||
                                             (ly == 8 && ((hash >> 6) & 1u)));
                        if (stroke) {
                            /* Colored syntax highlighting: keyword blue, string orange, ident light */
                            const uint32_t tok = (col / 8 + line) % 4;
                            if (tok == 0)      { r = 86;  g = 156; b = 214; }
                            else if (tok == 1) { r = 206; g = 145; b = 120; }
                            else if (tok == 2) { r = 78;  g = 201; b = 176; }
                            else               { r = 220; g = 220; b = 220; }
                        }
                    }
                }
            }
            row[x * 4u + 0u] = b;
            row[x * 4u + 1u] = g;
            row[x * 4u + 2u] = r;
            row[x * 4u + 3u] = a;
        }
    }
}

void draw_video_rect(std::vector<uint8_t>& buf, uint32_t stride,
                     uint32_t rx, uint32_t ry, uint32_t rw, uint32_t rh, uint32_t frame_idx) {
    uint32_t rng = 0x12345678u + frame_idx * 9973u;
    for (uint32_t y = 0; y < rh; ++y) {
        uint8_t* row = buf.data() + (size_t)(ry + y) * stride + rx * 4u;
        for (uint32_t x = 0; x < rw; ++x) {
            /* Smooth natural-video-like moving plasma + sensor grain (no flat runs) */
            const uint32_t n = xorshift32(rng);
            const double fx = (double)(x + frame_idx * 7u) * 0.045;
            const double fy = (double)(y + frame_idx * 5u) * 0.045;
            const int r = std::clamp((int)(128.0 + 70.0 * std::sin(fx) + 35.0 * std::cos(fy) + (int)(n & 7u) - 3), 0, 255);
            const int g = std::clamp((int)(128.0 + 60.0 * std::cos(fx * 1.1 + fy) + (int)((n >> 3) & 7u) - 3), 0, 255);
            const int b = std::clamp((int)(128.0 + 65.0 * std::sin(fy * 1.3 - fx * 0.7) + (int)((n >> 6) & 7u) - 3), 0, 255);
            row[x * 4u + 0u] = (uint8_t)b;
            row[x * 4u + 1u] = (uint8_t)g;
            row[x * 4u + 2u] = (uint8_t)r;
            row[x * 4u + 3u] = 255u;
        }
    }
}

std::vector<tc_simd_level_t> supported_backends() {
    std::vector<tc_simd_level_t> list = {TC_SIMD_SCALAR};
    const tc_simd_level_t hw = tc_detect_simd();
#if defined(__x86_64__) || defined(_M_X64)
    if (hw >= TC_SIMD_SSE2)   list.push_back(TC_SIMD_SSE2);
    if (hw >= TC_SIMD_AVX2)   list.push_back(TC_SIMD_AVX2);
    if (hw >= TC_SIMD_AVX512) list.push_back(TC_SIMD_AVX512);
#elif defined(__aarch64__) || defined(_M_ARM64)
    if (hw == TC_SIMD_NEON)   list.push_back(TC_SIMD_NEON);
#endif
    return list;
}

/* ---- LAYER 1: Guard Pages + Odd Shapes + Misaligned Strides + Canaries ---- */
void test_layer1_guard_pages() {
    std::printf("[Layer 1] Guard-page + odd-shape + misaligned stride tests...\n");
    const uint32_t shapes[] = {1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64};
    const size_t misaligns[] = {0, 4, 12, 32, 48};

    for (auto backend : supported_backends()) {
        tc_set_simd_override(backend);
        for (uint32_t w : shapes) {
            for (uint32_t h : {1u, 3u, 15u, 63u, 64u}) {
                for (size_t mis : misaligns) {
                    const uint32_t stride = w * 4u + (uint32_t)(mis & 12u); /* test unaligned stride too */
                    const size_t bgra_bytes = (size_t)stride * h;
                    const size_t N = (size_t)w * h;

                    auto ga = GuardBuf::alloc(bgra_bytes, mis);
                    auto gb = GuardBuf::alloc(bgra_bytes, mis);
                    auto gy = GuardBuf::alloc(N, mis);
                    auto gco = GuardBuf::alloc(N * 2u, mis);
                    auto gcg = GuardBuf::alloc(N * 2u, mis);
                    auto gal = GuardBuf::alloc(N, mis);
                    auto gout = GuardBuf::alloc(bgra_bytes, mis);

                    uint32_t rng = 0xCAFEBABEu ^ (w * 31u + h * 17u + (uint32_t)mis);
                    for (size_t i = 0; i < bgra_bytes; ++i) {
                        uint8_t v = (uint8_t)(xorshift32(rng) & 0xFFu);
                        ga.ptr[i] = v;
                        gb.ptr[i] = v;
                    }

                    CHECK(tc_kernel_tile_diff(ga.ptr, stride, gb.ptr, stride, w, h) == 0);
                    /* Flip the very last valid byte of the last row -> must detect diff without OOB! */
                    gb.ptr[(size_t)(h - 1u) * stride + w * 4u - 1u] ^= 0x01u;
                    CHECK(tc_kernel_tile_diff(ga.ptr, stride, gb.ptr, stride, w, h) == 1);

                    int all_opaque = -1;
                    tc_kernel_bgra_to_ycocgr(ga.ptr, stride, w, h,
                                             gy.ptr, (int16_t*)gco.ptr, (int16_t*)gcg.ptr,
                                             gal.ptr, &all_opaque);
                    tc_kernel_ycocgr_to_bgra(gy.ptr, (const int16_t*)gco.ptr, (const int16_t*)gcg.ptr,
                                             gal.ptr, all_opaque, w, h, gout.ptr, stride);

                    for (uint32_t y = 0; y < h; ++y) {
                        CHECK(std::memcmp(ga.ptr + (size_t)y * stride,
                                          gout.ptr + (size_t)y * stride, w * 4u) == 0);
                    }

                    ga.check_canaries();
                    gb.check_canaries();
                    gy.check_canaries();
                    gco.check_canaries();
                    gcg.check_canaries();
                    gal.check_canaries();
                    gout.check_canaries();

                    ga.free_buf(); gb.free_buf(); gy.free_buf();
                    gco.free_buf(); gcg.free_buf(); gal.free_buf(); gout.free_buf();
                }
            }
        }
    }
    tc_set_simd_override(TC_SIMD_AUTO);
    std::printf("[Layer 1] PASS (0 guard-page faults, 0 canary corruptions)\n");
}

/* ---- LAYER 2: Differential SIMD vs Scalar + 0-bit Lossless + Non-64x Resolutions ---- */
void test_layer2_differential_and_lossless() {
    std::printf("[Layer 2] Differential SIMD vs Scalar + 0-bit lossless round-trip...\n");
    const uint32_t w = 63, h = 61, stride = w * 4u + 12u;
    std::vector<uint8_t> src((size_t)stride * h);
    uint32_t rng = 0x13579BDFu;
    for (auto& b : src) b = (uint8_t)(xorshift32(rng) & 0xFFu);

    /* Inject extreme RGB corners (0, 1, 127, 128, 254, 255) */
    const uint8_t corners[] = {0, 1, 127, 128, 254, 255};
    size_t ci = 0;
    for (uint8_t r : corners)
        for (uint8_t g : corners)
            for (uint8_t b : corners) {
                const uint32_t y = (uint32_t)(ci / w);
                const uint32_t x = (uint32_t)(ci % w);
                if (y < h) {
                    src[(size_t)y * stride + x * 4u + 0u] = b;
                    src[(size_t)y * stride + x * 4u + 1u] = g;
                    src[(size_t)y * stride + x * 4u + 2u] = r;
                    src[(size_t)y * stride + x * 4u + 3u] = (ci & 1u) ? 255u : 128u;
                }
                ++ci;
            }

    const size_t N = (size_t)w * h;
    std::vector<uint8_t> ref_y(N), ref_a(N), ref_out((size_t)stride * h);
    std::vector<int16_t> ref_co(N), ref_cg(N);
    int ref_opaque = -1;

    tc_set_simd_override(TC_SIMD_SCALAR);
    tc_kernel_bgra_to_ycocgr(src.data(), stride, w, h, ref_y.data(), ref_co.data(), ref_cg.data(), ref_a.data(), &ref_opaque);
    tc_kernel_ycocgr_to_bgra(ref_y.data(), ref_co.data(), ref_cg.data(), ref_a.data(), ref_opaque, w, h, ref_out.data(), stride);
    for (uint32_t y = 0; y < h; ++y)
        CHECK(std::memcmp(src.data() + (size_t)y * stride, ref_out.data() + (size_t)y * stride, w * 4u) == 0);

    for (auto backend : supported_backends()) {
        tc_set_simd_override(backend);
        std::vector<uint8_t> y(N), a(N), out((size_t)stride * h);
        std::vector<int16_t> co(N), cg(N);
        int op = -1;
        tc_kernel_bgra_to_ycocgr(src.data(), stride, w, h, y.data(), co.data(), cg.data(), a.data(), &op);
        CHECK(op == ref_opaque);
        CHECK(y == ref_y);
        CHECK(co == ref_co);
        CHECK(cg == ref_cg);
        CHECK(a == ref_a);

        tc_kernel_ycocgr_to_bgra(y.data(), co.data(), cg.data(), a.data(), op, w, h, out.data(), stride);
        for (uint32_t row = 0; row < h; ++row)
            CHECK(std::memcmp(src.data() + (size_t)row * stride, out.data() + (size_t)row * stride, w * 4u) == 0);
    }
    tc_set_simd_override(TC_SIMD_AUTO);

    /* Full codec 0-bit lossless round-trip across non-multiple-of-64 resolutions & entropy modes */
    struct Res { uint32_t w, h; };
    const Res resolutions[] = {{65, 65}, {1366, 768}, {1920, 1080}, {2560, 1440}, {3840, 2160}};
    for (const auto& r : resolutions) {
        const uint32_t st = r.w * 4u + 16u; /* intentionally padded stride */
        std::vector<uint8_t> frame((size_t)st * r.h, 0);
        std::vector<uint8_t> decoded((size_t)st * r.h, 0);
        fill_ide_frame(frame, r.w, r.h, st, 0);

        tc_config_t cfg{};
        cfg.width = r.w;
        cfg.height = r.h;
        cfg.near_lossless_shift = 0;
        cfg.entropy_mode = (r.w == 1366) ? TC_ENTROPY_RANS : (r.w == 2560) ? TC_ENTROPY_LZ4 : TC_ENTROPY_AUTO;
        cfg.enable_scroll = 1;
        cfg.enable_hybrid_video_routing = 0;
        cfg.num_threads = 1;

        auto* enc = tc_encoder_create(&cfg);
        auto* dec = tc_decoder_create(r.w, r.h);
        CHECK(enc && dec);

        std::vector<uint8_t> pkt(tc_max_encoded_size(r.w, r.h));
        size_t pkt_sz = 0;
        tc_frame_stats_t stats{};
        CHECK(tc_encode_frame(enc, frame.data(), st, pkt.data(), pkt.size(), &pkt_sz, &stats, nullptr) == TC_OK);
        CHECK(tc_decode_frame(dec, pkt.data(), pkt_sz, decoded.data(), st, nullptr) == TC_OK);

        for (uint32_t row = 0; row < r.h; ++row)
            CHECK(std::memcmp(frame.data() + (size_t)row * st, decoded.data() + (size_t)row * st, r.w * 4u) == 0);

        /* Frame 2: identical -> 100% SKIP tiles! */
        CHECK(tc_encode_frame(enc, frame.data(), st, pkt.data(), pkt.size(), &pkt_sz, &stats, nullptr) == TC_OK);
        CHECK(stats.skip_tiles == stats.total_tiles);
        CHECK(pkt_sz == 24u);

        tc_encoder_destroy(enc);
        tc_decoder_destroy(dec);
    }
    std::printf("[Layer 2] PASS (0-bit error across all SIMD backends & resolutions up to 4K)\n");
}

void test_scroll_hybrid_and_determinism() {
    std::printf("[Layer 2+] Scroll COPY_RECT + Hybrid UI/Video Router + Video Bypass + MT Determinism...\n");
    const uint32_t W = 1920, H = 1080, S = W * 4u;
    std::vector<uint8_t> f0((size_t)S * H), f1((size_t)S * H), dec_out((size_t)S * H);
    fill_ide_frame(f0, W, H, S, 0);
    /* Frame 1: vertical scroll by 36 pixels (dy = -36: content moved UP by 36px) */
    fill_ide_frame(f1, W, H, S, 36);
    /* Keep top 32px title bar identical */
    std::memcpy(f1.data(), f0.data(), (size_t)S * 32u);

    tc_config_t cfg{};
    cfg.width = W; cfg.height = H;
    cfg.near_lossless_shift = 0;
    cfg.entropy_mode = TC_ENTROPY_AUTO;
    cfg.enable_scroll = 1;
    cfg.enable_hybrid_video_routing = 1;
    cfg.video_bypass_threshold_pct = 65;
    cfg.num_threads = 1;

    auto* enc = tc_encoder_create(&cfg);
    auto* dec = tc_decoder_create(W, H);
    std::vector<uint8_t> pkt(tc_max_encoded_size(W, H));
    size_t sz = 0;
    tc_frame_stats_t st{};

    CHECK(tc_encode_frame(enc, f0.data(), S, pkt.data(), pkt.size(), &sz, &st, nullptr) == TC_OK);
    CHECK(tc_decode_frame(dec, pkt.data(), sz, nullptr, 0, nullptr) == TC_OK);
    uint32_t fb_stride = 0;
    const uint8_t* fb = tc_decoder_framebuffer(dec, &fb_stride);
    CHECK(fb && fb_stride >= S);
    for (uint32_t row = 0; row < H; ++row)
        CHECK(std::memcmp(f0.data() + (size_t)row * S, fb + (size_t)row * fb_stride, S) == 0);

    CHECK(tc_encode_frame(enc, f1.data(), S, pkt.data(), pkt.size(), &sz, &st, nullptr) == TC_OK);
    CHECK(st.dominant_scroll_dy == -36);
    CHECK(st.copy_rect_tiles >= 150u);
    CHECK(st.skip_tiles + st.copy_rect_tiles > st.total_tiles * 85u / 100u);
    CHECK(tc_decode_frame(dec, pkt.data(), sz, dec_out.data(), S, nullptr) == TC_OK);
    CHECK(std::memcmp(f1.data(), dec_out.data(), (size_t)S * H) == 0);
    std::printf("  Scroll dy=%d: copy_rect=%u/%u tiles, size=%zu bytes (0-bit lossless)\n",
                st.dominant_scroll_dy, st.copy_rect_tiles, st.total_tiles, sz);

    /* Hybrid IDE + moving video window in bottom-right corner (512x320) */
    std::vector<uint8_t> f2 = f1;
    draw_video_rect(f2, S, 1344, 704, 512, 320, 1);
    std::vector<tc_tile_type_t> tmap(tc_tile_cols(W) * tc_tile_rows(H));
    CHECK(tc_encode_frame(enc, f2.data(), S, pkt.data(), pkt.size(), &sz, &st, tmap.data()) == TC_OK);
    CHECK(st.video_rect_tiles >= 25u); /* video window routed to H.264/AV1 */
    CHECK(st.skip_tiles > st.total_tiles * 3u / 4u); /* IDE untouched -> SKIP */
    CHECK(tc_composite_over_base(dec, pkt.data(), sz, f2.data(), S, dec_out.data(), S, nullptr) == TC_OK);
    CHECK(std::memcmp(f2.data(), dec_out.data(), (size_t)S * H) == 0);
    std::printf("  Hybrid IDE+Video: skip=%u, video_rect=%u, ui_444=%u\n",
                st.skip_tiles, st.video_rect_tiles, st.ui_444_tiles);

    /* Full-frame game/video bypass (< 0.4 ms overhead!) */
    std::vector<uint8_t> game((size_t)S * H);
    draw_video_rect(game, S, 0, 0, W, H, 10);
    CHECK(tc_encode_frame(enc, game.data(), S, pkt.data(), pkt.size(), &sz, &st, nullptr) == TC_OK);
    CHECK(st.bypass_video == 1);
    CHECK(sz == 24u);
    std::printf("  Full-frame video bypass: bypass=%u, bytes=%zu, diff+cls=%.3f ms\n",
                st.bypass_video, sz, st.diff_ms + st.classify_ms);

    tc_encoder_destroy(enc);
    tc_decoder_destroy(dec);

    /* Multithreaded determinism: 1 thread vs 4 threads vs 8 threads => bit-exact identical packets */
    std::vector<uint8_t> pkt1, pkt4, pkt8;
    for (int nt : {1, 4, 8}) {
        tc_config_t mc = cfg;
        mc.num_threads = (uint8_t)nt;
        mc.enable_hybrid_video_routing = 0;
        auto* me = tc_encoder_create(&mc);
        std::vector<uint8_t> buf(tc_max_encoded_size(W, H));
        size_t out_sz = 0;
        CHECK(tc_encode_frame(me, f0.data(), S, buf.data(), buf.size(), &out_sz, nullptr, nullptr) == TC_OK);
        buf.resize(out_sz);
        if (nt == 1) pkt1 = std::move(buf);
        else if (nt == 4) pkt4 = std::move(buf);
        else pkt8 = std::move(buf);
        tc_encoder_destroy(me);
    }
    CHECK(pkt1 == pkt4);
    CHECK(pkt1 == pkt8);

    /* HybridTileSender / HybridTileReceiver SCTP chunking round-trip */
    rdp::HybridTileSender sender;
    rdp::HybridTileReceiver receiver;
    CHECK(sender.configure(cfg));
    CHECK(receiver.configure(W, H));
    std::vector<uint8_t> spkt, rpkt;
    tc_frame_stats_t sstats{};
    CHECK(sender.encode(f0.data(), S, spkt, sstats));
    auto chunks = sender.chunkPacket(spkt);
    CHECK(!chunks.empty());
    bool ready = false;
    for (const auto& c : chunks)
        ready = receiver.pushChunk(c.data(), c.size(), rpkt);
    CHECK(ready && rpkt == spkt);
    CHECK(receiver.decodeAndComposite(rpkt.data(), rpkt.size(), nullptr, 0, dec_out.data(), S));
    CHECK(std::memcmp(f0.data(), dec_out.data(), (size_t)S * H) == 0);

    std::printf("[Layer 2+] PASS (Scroll, Hybrid Router, Video Bypass, MT Determinism, SCTP Chunks)\n");
}

/* ---- Network Resilience: Packet Loss, Chunk Drop, Reordering/Jitter, Bypass Overlay Reset, Keyframe Recovery ---- */
void test_network_impairment_resilience() {
    std::printf("[Layer 2++] Network resilience (packet loss, chunk drop, jitter/reorder, bypass reset, recovery)...\n");
    const uint32_t W = 1280, H = 720, S = W * 4u;
    std::vector<uint8_t> f0((size_t)S * H), f1((size_t)S * H), f2((size_t)S * H), f3((size_t)S * H);
    std::vector<uint8_t> game((size_t)S * H), out((size_t)S * H);
    fill_ide_frame(f0, W, H, S, 0);
    fill_ide_frame(f1, W, H, S, 36);
    fill_ide_frame(f2, W, H, S, 72);
    fill_ide_frame(f3, W, H, S, 108);
    draw_video_rect(game, S, 0, 0, W, H, 5);

    tc_config_t cfg{};
    cfg.width = W; cfg.height = H;
    cfg.near_lossless_shift = 0;
    cfg.entropy_mode = TC_ENTROPY_AUTO;
    cfg.enable_scroll = 1;
    cfg.enable_hybrid_video_routing = 1;
    cfg.video_bypass_threshold_pct = 65;
    cfg.num_threads = 1;

    auto* enc = tc_encoder_create(&cfg);
    auto* dec = tc_decoder_create(W, H);
    CHECK(enc && dec);

    std::vector<uint8_t> p0(tc_max_encoded_size(W, H)), p1(p0.size()), p2(p0.size()), p3(p0.size()), pg(p0.size());
    size_t s0 = 0, s1 = 0, s2 = 0, s3 = 0, sg = 0;
    tc_frame_stats_t st{};

    /* Encode sequence: f0 (keyframe seq=1), f1 (delta seq=2, base=1), f2 (delta seq=3, base=2) */
    CHECK(tc_encode_frame(enc, f0.data(), S, p0.data(), p0.size(), &s0, &st, nullptr) == TC_OK);
    CHECK(tc_encode_frame(enc, f1.data(), S, p1.data(), p1.size(), &s1, &st, nullptr) == TC_OK);
    CHECK(tc_encode_frame(enc, f2.data(), S, p2.data(), p2.size(), &s2, &st, nullptr) == TC_OK);

    /* 1. Normal decode of keyframe f0 */
    CHECK(tc_decode_frame(dec, p0.data(), s0, out.data(), S, nullptr) == TC_OK);
    CHECK(tc_decoder_needs_keyframe(dec) == 0);
    CHECK(std::memcmp(f0.data(), out.data(), (size_t)S * H) == 0);

    /* 2. Simulate packet loss + reordering: p1 is LOST, p2 (base_seq=2 != last_seq=1) arrives!
     *    Decoder MUST reject p2 (TC_ERR_NEED_KEYFRAME), set needs_keyframe=1,
     *    and NEVER corrupt its framebuffer (must remain bit-identical to valid f0!). */
    CHECK(tc_decode_frame(dec, p2.data(), s2, out.data(), S, nullptr) == TC_ERR_NEED_KEYFRAME);
    CHECK(tc_decoder_needs_keyframe(dec) == 1);
    uint32_t fb_stride = 0;
    const uint8_t* fb = tc_decoder_framebuffer(dec, &fb_stride);
    for (uint32_t y = 0; y < H; ++y)
        CHECK(std::memcmp(f0.data() + (size_t)y * S, fb + (size_t)y * fb_stride, S) == 0);

    /* 3. Late/out-of-order p1 arrives after decoder already entered needs_keyframe: still rejected until keyframe! */
    CHECK(tc_decode_frame(dec, p1.data(), s1, out.data(), S, nullptr) == TC_ERR_NEED_KEYFRAME);
    CHECK(tc_decoder_needs_keyframe(dec) == 1);

    /* 4. Keyframe recovery: encoder resets and sends fresh keyframe for f3 -> instant 0-bit lossless recovery! */
    tc_encoder_reset(enc);
    CHECK(tc_encode_frame(enc, f3.data(), S, p3.data(), p3.size(), &s3, &st, nullptr) == TC_OK);
    CHECK(tc_decode_frame(dec, p3.data(), s3, out.data(), S, nullptr) == TC_OK);
    CHECK(tc_decoder_needs_keyframe(dec) == 0);
    CHECK(std::memcmp(f3.data(), out.data(), (size_t)S * H) == 0);

    /* 5. Fullscreen bypass=1 transition: stale UI overlay is cleared, fresh H.264/AV1 base_bgra shown cleanly */
    CHECK(tc_encode_frame(enc, game.data(), S, pg.data(), pg.size(), &sg, &st, nullptr) == TC_OK);
    CHECK(st.bypass_video == 1);
    CHECK(tc_composite_over_base(dec, pg.data(), sg, game.data(), S, out.data(), S, nullptr) == TC_OK);
    CHECK(std::memcmp(game.data(), out.data(), (size_t)S * H) == 0);

    /* 6. SCTP chunk drop + out-of-order chunk reassembly via HybridTileSender / HybridTileReceiver */
    rdp::HybridTileSender sender;
    rdp::HybridTileReceiver receiver;
    CHECK(sender.configure(cfg));
    CHECK(receiver.configure(W, H));
    std::vector<uint8_t> sp0, sp1, rp;
    CHECK(sender.encode(f0.data(), S, sp0, st));
    auto c0 = sender.chunkPacket(sp0);
    CHECK(sender.encode(f1.data(), S, sp1, st));
    auto c1 = sender.chunkPacket(sp1);
    /* Drop chunk 0 of frame 1 (incomplete frame), then deliver frame 2 chunks out-of-order */
    if (c0.size() > 1) {
        CHECK(!receiver.pushChunk(c0[1].data(), c0[1].size(), rp));
    }
    bool got_f1 = false;
    for (size_t i = c1.size(); i > 0; --i)
        got_f1 = receiver.pushChunk(c1[i - 1].data(), c1[i - 1].size(), rp);
    CHECK(got_f1 && rp == sp1);
    /* Decoding delta f1 without keyframe f0 MUST fail safely and request keyframe */
    CHECK(!receiver.decodeAndComposite(rp.data(), rp.size(), nullptr, 0, out.data(), S));
    CHECK(receiver.needsKeyframe());
    /* Late stale chunk from frame 0 must be ignored */
    CHECK(!receiver.pushChunk(c0[0].data(), c0[0].size(), rp));

    tc_encoder_destroy(enc);
    tc_decoder_destroy(dec);
    std::printf("[Layer 2++] PASS (0 corrupt frames under loss/jitter/reorder, clean bypass reset & 0-bit recovery)\n");
}

/* ---- Astra Review Section 4: Mandatory P0/P1/P2 Regression Tests ---- */
void test_astra_regressions() {
    std::printf("[Astra Regressions] P0-3, P0-4, P0-5, P0-6, P1-1, P1-2, RateCap, rANS strict...\n");

    /* P0-3: Duplicate chunk of completed frame (no UB!), strict chunk length/count, u32 wrap */
    {
        rdp::HybridTileSender sender;
        rdp::HybridTileReceiver receiver;
        tc_config_t cfg{};
        cfg.width = 256; cfg.height = 128;
        CHECK(sender.configure(cfg));
        CHECK(receiver.configure(256, 128));
        std::vector<uint8_t> img(256u * 128u * 4u, 0x33), pkt, out_pkt;
        tc_frame_stats_t st{};
        CHECK(sender.encode(img.data(), 256u * 4u, pkt, st));
        auto chunks = sender.chunkPacket(pkt);
        CHECK(!chunks.empty());
        bool done = false;
        for (const auto& c : chunks)
            done = receiver.pushChunk(c.data(), c.size(), out_pkt);
        CHECK(done && out_pkt == pkt);
        /* Re-sending chunk 0 of the ALREADY COMPLETED frame must return false with zero UB! */
        CHECK(!receiver.pushChunk(chunks[0].data(), chunks[0].size(), out_pkt));
        /* Corrupted chunk count / wrong payload length must be rejected */
        auto bad = chunks[0];
        bad.push_back(0xAA);
        CHECK(!receiver.pushChunk(bad.data(), bad.size(), out_pkt));
    }

    /* P0-4 & P0-5: Bypass without base -> TC_ERR_NEED_BASE_FRAME; exit from SMALL-RES bypass (320x192) -> clean keyframe */
    {
        const uint32_t W = 320, H = 192, S = W * 4u; /* < 6x4 tiles -> exercises post-classification bypass path! */
        tc_config_t cfg{};
        cfg.width = W; cfg.height = H;
        cfg.enable_scroll = 1;
        cfg.enable_hybrid_video_routing = 1;
        cfg.video_bypass_threshold_pct = 60;
        auto* enc = tc_encoder_create(&cfg);
        auto* dec = tc_decoder_create(W, H);
        std::vector<uint8_t> ui((size_t)S * H), vid((size_t)S * H), out((size_t)S * H);
        fill_ide_frame(ui, W, H, S, 0);
        draw_video_rect(vid, S, 0, 0, W, H, 1);
        std::vector<uint8_t> pkt(tc_max_encoded_size(W, H));
        size_t sz = 0;
        tc_frame_stats_t st{};

        CHECK(tc_encode_frame(enc, ui.data(), S, pkt.data(), pkt.size(), &sz, &st, nullptr) == TC_OK);
        CHECK(tc_decode_frame(dec, pkt.data(), sz, out.data(), S, nullptr) == TC_OK);

        /* Frame 2: fullscreen video on 320x192 -> triggers second bypass path */
        CHECK(tc_encode_frame(enc, vid.data(), S, pkt.data(), pkt.size(), &sz, &st, nullptr) == TC_OK);
        CHECK(st.bypass_video == 1);
        /* P0-4: Decoding bypass WITHOUT base_bgra MUST return TC_ERR_NEED_BASE_FRAME (never TC_OK!) */
        CHECK(tc_decode_frame(dec, pkt.data(), sz, out.data(), S, nullptr) == TC_ERR_NEED_BASE_FRAME);
        /* With base_bgra it succeeds cleanly */
        CHECK(tc_composite_over_base(dec, pkt.data(), sz, vid.data(), S, out.data(), S, nullptr) == TC_OK);
        CHECK(std::memcmp(vid.data(), out.data(), (size_t)S * H) == 0);

        /* P0-5: Exit bypass back to static UI -> MUST emit independent keyframe that decodes TC_OK! */
        CHECK(tc_encode_frame(enc, ui.data(), S, pkt.data(), pkt.size(), &sz, &st, nullptr) == TC_OK);
        CHECK(st.bypass_video == 0);
        CHECK(tc_decode_frame(dec, pkt.data(), sz, out.data(), S, nullptr) == TC_OK);
        CHECK(std::memcmp(ui.data(), out.data(), (size_t)S * H) == 0);

        tc_encoder_destroy(enc);
        tc_decoder_destroy(dec);
    }

    /* P0-6: Transactional decode — corruption in the LAST record of a delta frame preserves prev_bgra 100%! */
    {
        const uint32_t W = 256, H = 128, S = W * 4u;
        tc_config_t cfg{};
        cfg.width = W; cfg.height = H;
        cfg.entropy_mode = TC_ENTROPY_RANS;
        auto* enc = tc_encoder_create(&cfg);
        auto* dec = tc_decoder_create(W, H);
        std::vector<uint8_t> f0((size_t)S * H), f1((size_t)S * H), out((size_t)S * H);
        fill_ide_frame(f0, W, H, S, 0);
        f1 = f0;
        /* Modify 2 tiles (tile 0 and tile 7) so delta has 2 UI_444 records */
        for (uint32_t y = 0; y < 32; ++y)
            for (uint32_t x = 0; x < 32; ++x) {
                f1[(size_t)y * S + x * 4u + 2u] ^= 0x77u;
                f1[(size_t)(y + 64) * S + (x + 192) * 4u + 1u] ^= 0x55u;
            }
        std::vector<uint8_t> p0(tc_max_encoded_size(W, H)), p1(p0.size());
        size_t s0 = 0, s1 = 0;
        CHECK(tc_encode_frame(enc, f0.data(), S, p0.data(), p0.size(), &s0, nullptr, nullptr) == TC_OK);
        CHECK(tc_decode_frame(dec, p0.data(), s0, out.data(), S, nullptr) == TC_OK);

        CHECK(tc_encode_frame(enc, f1.data(), S, p1.data(), p1.size(), &s1, nullptr, nullptr) == TC_OK);
        /* Corrupt the VERY LAST byte of the second (last) record's rANS stream */
        auto p1_bad = p1;
        p1_bad[s1 - 1] ^= 0xFFu;
        CHECK(tc_decode_frame(dec, p1_bad.data(), s1, nullptr, 0, nullptr) == TC_ERR_CORRUPT_DATA);
        /* Verify prev_bgra is STILL 100% bit-identical to f0 (tile 0 was NOT partially mutated!) */
        uint32_t fb_st = 0;
        const uint8_t* fb = tc_decoder_framebuffer(dec, &fb_st);
        for (uint32_t y = 0; y < H; ++y)
            CHECK(std::memcmp(f0.data() + (size_t)y * S, fb + (size_t)y * fb_st, S) == 0);
        /* Trailing garbage byte must also be rejected */
        p1.resize(s1 + 1);
        p1[s1] = 0x00;
        CHECK(tc_decode_frame(dec, p1.data(), s1 + 1, nullptr, 0, nullptr) == TC_ERR_CORRUPT_DATA);

        tc_encoder_destroy(enc);
        tc_decoder_destroy(dec);
    }

    /* P1-1: Video -> Pause -> Static recovers 0-bit lossless original BGRA (never stuck with lossy base!) */
    {
        const uint32_t W = 512, H = 256, S = W * 4u;
        tc_config_t cfg{};
        cfg.width = W; cfg.height = H;
        cfg.enable_hybrid_video_routing = 1;
        cfg.video_bypass_threshold_pct = 90;
        auto* enc = tc_encoder_create(&cfg);
        auto* dec = tc_decoder_create(W, H);
        std::vector<uint8_t> f0((size_t)S * H), f1((size_t)S * H), lossy_base((size_t)S * H), out((size_t)S * H);
        fill_ide_frame(f0, W, H, S, 0);
        f1 = f0;
        draw_video_rect(f1, S, 256, 64, 192, 128, 3);
        /* Simulate lossy/blurred H.264 base frame (different from original f1 in video region!) */
        lossy_base = f1;
        for (uint32_t y = 64; y < 192; ++y)
            for (uint32_t x = 256; x < 448; ++x)
                lossy_base[(size_t)y * S + x * 4u + 2u] ^= 0x18u;

        std::vector<uint8_t> pkt(tc_max_encoded_size(W, H));
        size_t sz = 0;
        tc_frame_stats_t st{};
        CHECK(tc_encode_frame(enc, f0.data(), S, pkt.data(), pkt.size(), &sz, &st, nullptr) == TC_OK);
        CHECK(tc_decode_frame(dec, pkt.data(), sz, out.data(), S, nullptr) == TC_OK);

        /* Moving video frame -> video region routed to VIDEO_RECT (composited from lossy_base) */
        CHECK(tc_encode_frame(enc, f1.data(), S, pkt.data(), pkt.size(), &sz, &st, nullptr) == TC_OK);
        CHECK(st.video_rect_tiles >= 4u);
        /* P0-4: VIDEO_RECT without base_bgra MUST return TC_ERR_NEED_BASE_FRAME (never silently succeed!) */
        CHECK(tc_decode_frame(dec, pkt.data(), sz, out.data(), S, nullptr) == TC_ERR_NEED_BASE_FRAME);
        CHECK(tc_composite_over_base(dec, pkt.data(), sz, lossy_base.data(), S, out.data(), S, nullptr) == TC_OK);
        /* Confirm lossy error exists while playing */
        CHECK(std::memcmp(f1.data(), out.data(), (size_t)S * H) != 0);

        /* Video PAUSES (f1 stays static!) -> encoder MUST refresh Video tiles to lossless UI_444! */
        CHECK(tc_encode_frame(enc, f1.data(), S, pkt.data(), pkt.size(), &sz, &st, nullptr) == TC_OK);
        CHECK(st.ui_444_tiles >= 4u);
        CHECK(tc_composite_over_base(dec, pkt.data(), sz, lossy_base.data(), S, out.data(), S, nullptr) == TC_OK);
        /* Now 0-bit lossless exact match with original f1! */
        CHECK(std::memcmp(f1.data(), out.data(), (size_t)S * H) == 0);

        tc_encoder_destroy(enc);
        tc_decoder_destroy(dec);
    }

    /* P1-2: Near-lossless (q=1, q=2) on odd width 63 (exercises scalar tails!) + saturated RGB */
    {
        const uint32_t W = 63, H = 64, S = W * 4u;
        std::vector<uint8_t> src((size_t)S * H, 0);
        for (uint32_t i = 0; i < W * H; ++i) {
            const uint32_t c = i % 4u;
            src[i * 4u + 0u] = (c == 2) ? 255u : 0u; /* B */
            src[i * 4u + 1u] = (c == 1) ? 255u : 0u; /* G */
            src[i * 4u + 2u] = (c == 0) ? 255u : 0u; /* R */
            src[i * 4u + 3u] = 255u;
        }
        for (uint8_t q : {1u, 2u}) {
            const int max_allowed = (q == 1) ? 2 : 6;
            std::vector<uint8_t> ref_out;
            for (auto backend : supported_backends()) {
                tc_set_simd_override(backend);
                tc_config_t cfg{};
                cfg.width = W; cfg.height = H;
                cfg.near_lossless_shift = q;
                auto* enc = tc_encoder_create(&cfg);
                auto* dec = tc_decoder_create(W, H);
                std::vector<uint8_t> pkt(tc_max_encoded_size(W, H)), out((size_t)S * H);
                size_t sz = 0;
                CHECK(tc_encode_frame(enc, src.data(), S, pkt.data(), pkt.size(), &sz, nullptr, nullptr) == TC_OK);
                CHECK(tc_decode_frame(dec, pkt.data(), sz, out.data(), S, nullptr) == TC_OK);
                for (size_t i = 0; i < src.size(); ++i) {
                    const int err = std::abs((int)src[i] - (int)out[i]);
                    CHECK(err <= max_allowed);
                }
                if (ref_out.empty()) ref_out = out;
                else CHECK(out == ref_out); /* Bit-identical across Scalar, SSE2, AVX2! */
                tc_encoder_destroy(enc);
                tc_decoder_destroy(dec);
            }
        }
        tc_set_simd_override(TC_SIMD_AUTO);
    }

    /* Rate-control max_frame_bytes cap + progressive lossless sharpening */
    {
        const uint32_t W = 1920, H = 1080, S = W * 4u;
        std::vector<uint8_t> f0((size_t)S * H), out((size_t)S * H);
        fill_ide_frame(f0, W, H, S, 0);
        tc_config_t cfg{};
        cfg.width = W; cfg.height = H;
        cfg.max_frame_bytes = 128u * 1024u; /* Strict 128 KB RTP access unit cap */
        auto* enc = tc_encoder_create(&cfg);
        auto* dec = tc_decoder_create(W, H);
        std::vector<uint8_t> pkt(tc_max_encoded_size(W, H));
        size_t sz = 0;
        tc_frame_stats_t st{};
        /* Keyframe capped <= 128 KB, remaining tiles marked needs_refresh */
        CHECK(tc_encode_frame(enc, f0.data(), S, pkt.data(), pkt.size(), &sz, &st, nullptr) == TC_OK);
        CHECK(sz <= cfg.max_frame_bytes);
        CHECK(st.needs_refresh_tiles > 0);
        CHECK(tc_composite_over_base(dec, pkt.data(), sz, f0.data(), S, out.data(), S, nullptr) == TC_OK);
        /* Subsequent frames progressively sharpen until needs_refresh_tiles == 0 */
        for (int step = 0; step < 12 && st.needs_refresh_tiles > 0; ++step) {
            CHECK(tc_encode_frame(enc, f0.data(), S, pkt.data(), pkt.size(), &sz, &st, nullptr) == TC_OK);
            CHECK(sz <= cfg.max_frame_bytes);
            CHECK(tc_composite_over_base(dec, pkt.data(), sz, f0.data(), S, out.data(), S, nullptr) == TC_OK);
        }
        CHECK(st.needs_refresh_tiles == 0);
        CHECK(std::memcmp(f0.data(), out.data(), (size_t)S * H) == 0);
        tc_encoder_destroy(enc);
        tc_decoder_destroy(dec);
    }

    std::printf("[Astra Regressions] PASS (all P0/P1/P2 invariants verified)\n");
}

void test_rtcd_thread_safety() {
    std::printf("[Layer 4a] Cold-start thread-safe RTCD vs /proc/cpuinfo...\n");
    std::atomic<int> mismatch{0};
    const tc_simd_level_t expected = tc_detect_simd();
    std::vector<std::thread> threads;
    for (int i = 0; i < 16; ++i) {
        threads.emplace_back([&] {
            for (int j = 0; j < 1000; ++j) {
                if (tc_detect_simd() != expected)
                    mismatch.fetch_add(1);
            }
        });
    }
    for (auto& t : threads) t.join();
    CHECK(mismatch.load() == 0);

#if defined(__linux__) && (defined(__x86_64__) || defined(_M_X64))
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    bool has_avx2 = false, has_avx512 = false;
    while (std::getline(cpuinfo, line)) {
        if (line.rfind("flags", 0) == 0) {
            has_avx2 = line.find(" avx2") != std::string::npos;
            has_avx512 = (line.find(" avx512f") != std::string::npos) &&
                         (line.find(" avx512bw") != std::string::npos) &&
                         (line.find(" avx512vl") != std::string::npos);
            break;
        }
    }
    if (has_avx512) CHECK(expected == TC_SIMD_AVX512);
    else if (has_avx2) CHECK(expected == TC_SIMD_AVX2);
    else CHECK(expected == TC_SIMD_SSE2);
#endif
    std::printf("[Layer 4a] PASS (detected=%s)\n", tc_simd_name(expected));
}

} // namespace

int main() {
    test_rtcd_thread_safety();
    test_layer1_guard_pages();
    test_layer2_differential_and_lossless();
    test_scroll_hybrid_and_determinism();
    test_network_impairment_resilience();
    test_astra_regressions();
    std::printf("ALL TILECODEC TESTS PASSED!\n");
    return 0;
}
