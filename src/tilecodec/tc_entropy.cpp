#include "tc_internal.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace {

inline uint32_t read_u32_le(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline void write_u16_le(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

inline uint16_t read_u16_le(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

inline void write_u32_le(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

/* ---- LZ4-compatible block compressor (with fast zero-run & pattern matching) ---- */
static constexpr uint32_t kLz4HashBits = 12;
static constexpr uint32_t kLz4HashSize = 1u << kLz4HashBits;

inline uint32_t lz4_hash4(uint32_t v) {
    return (v * 2654435761u) >> (32u - kLz4HashBits);
}

/* ---- 4-way interleaved rANS (order-0, 12-bit probability scale) ---- */
static constexpr uint32_t kRansProbBits = 12;
static constexpr uint32_t kRansScale    = 1u << kRansProbBits; /* 4096 */
static constexpr uint32_t kRansL        = 1u << 23;

} // namespace

extern "C" {

size_t tc_rlelz4_compress(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_cap) {
    if (!src || !dst || dst_cap == 0)
        return 0;
    if (src_len == 0)
        return 0;

    uint32_t htab[kLz4HashSize];
    std::memset(htab, 0xFF, sizeof(htab));

    size_t ip = 0;
    size_t anchor = 0;
    size_t op = 0;
    const size_t mflimit = (src_len >= 12) ? (src_len - 12) : 0;
    const size_t matchlimit = (src_len >= 5) ? (src_len - 5) : 0;

    while (ip < mflimit) {
        uint32_t seq = read_u32_le(src + ip);
        uint32_t h = lz4_hash4(seq);
        uint32_t ref = htab[h];
        htab[h] = (uint32_t)ip;

        if (ref == 0xFFFFFFFFu || ip - ref > 65535u || ip == ref || read_u32_le(src + ref) != seq) {
            ++ip;
            continue;
        }

        /* Found a match of at least 4 bytes */
        size_t match_len = 4;
        while (ip + match_len < matchlimit && src[ref + match_len] == src[ip + match_len])
            ++match_len;

        const size_t lit_len = ip - anchor;
        const size_t ml_code = match_len - 4;

        /* Estimate worst-case bytes needed for this sequence */
        const size_t need = 1 + (lit_len / 255 + 1) + lit_len + 2 + (ml_code / 255 + 1);
        if (op + need > dst_cap)
            return 0;

        uint8_t* token = dst + op++;
        uint8_t tok_lit = (lit_len >= 15) ? 15u : (uint8_t)lit_len;
        uint8_t tok_ml  = (ml_code >= 15) ? 15u : (uint8_t)ml_code;
        *token = (uint8_t)((tok_lit << 4) | tok_ml);

        if (lit_len >= 15) {
            size_t rem = lit_len - 15;
            while (rem >= 255) {
                dst[op++] = 255u;
                rem -= 255;
            }
            dst[op++] = (uint8_t)rem;
        }
        if (lit_len > 0) {
            std::memcpy(dst + op, src + anchor, lit_len);
            op += lit_len;
        }

        const uint16_t offset = (uint16_t)(ip - ref);
        write_u16_le(dst + op, offset);
        op += 2;

        if (ml_code >= 15) {
            size_t rem = ml_code - 15;
            while (rem >= 255) {
                dst[op++] = 255u;
                rem -= 255;
            }
            dst[op++] = (uint8_t)rem;
        }

        ip += match_len;
        anchor = ip;
        if (ip < mflimit) {
            htab[lz4_hash4(read_u32_le(src + ip - 2))] = (uint32_t)(ip - 2);
        }
    }

    /* Final literals */
    const size_t last_lit = src_len - anchor;
    const size_t need = 1 + (last_lit / 255 + 1) + last_lit;
    if (op + need > dst_cap)
        return 0;

    dst[op++] = (uint8_t)(((last_lit >= 15) ? 15u : last_lit) << 4);
    if (last_lit >= 15) {
        size_t rem = last_lit - 15;
        while (rem >= 255) {
            dst[op++] = 255u;
            rem -= 255;
        }
        dst[op++] = (uint8_t)rem;
    }
    if (last_lit > 0) {
        std::memcpy(dst + op, src + anchor, last_lit);
        op += last_lit;
    }
    return op;
}

int tc_rlelz4_decompress(const uint8_t* src, size_t src_len, uint8_t* dst, size_t expected_len) {
    if (!src || !dst)
        return TC_ERR_INVALID_ARG;
    if (expected_len == 0)
        return (src_len == 0) ? TC_OK : TC_ERR_CORRUPT_DATA;

    size_t ip = 0;
    size_t op = 0;

    while (ip < src_len) {
        const uint8_t token = src[ip++];
        size_t lit_len = token >> 4;
        if (lit_len == 15) {
            uint8_t s;
            do {
                if (ip >= src_len)
                    return TC_ERR_CORRUPT_DATA;
                s = src[ip++];
                lit_len += s;
            } while (s == 255);
        }
        if (ip + lit_len > src_len || op + lit_len > expected_len)
            return TC_ERR_CORRUPT_DATA;
        if (lit_len > 0) {
            std::memcpy(dst + op, src + ip, lit_len);
            ip += lit_len;
            op += lit_len;
        }
        if (ip == src_len)
            break;

        if (ip + 2 > src_len)
            return TC_ERR_CORRUPT_DATA;
        const uint16_t offset = read_u16_le(src + ip);
        ip += 2;
        if (offset == 0 || offset > op)
            return TC_ERR_CORRUPT_DATA;

        size_t match_len = (token & 0x0Fu) + 4u;
        if ((token & 0x0Fu) == 15) {
            uint8_t s;
            do {
                if (ip >= src_len)
                    return TC_ERR_CORRUPT_DATA;
                s = src[ip++];
                match_len += s;
            } while (s == 255);
        }
        if (op + match_len > expected_len)
            return TC_ERR_CORRUPT_DATA;

        size_t ref = op - offset;
        if (offset == 1) {
            std::memset(dst + op, dst[ref], match_len);
            op += match_len;
        } else {
            for (size_t i = 0; i < match_len; ++i)
                dst[op + i] = dst[ref + i];
            op += match_len;
        }
    }

    return (op == expected_len) ? TC_OK : TC_ERR_CORRUPT_DATA;
}

size_t tc_rans4_compress(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_cap) {
    if (!src || !dst || src_len == 0)
        return 0;

    uint32_t counts[256] = {};
    for (size_t i = 0; i < src_len; ++i)
        ++counts[src[i]];

    uint32_t active = 0;
    int single_sym = -1;
    for (int s = 0; s < 256; ++s) {
        if (counts[s] > 0) {
            ++active;
            single_sym = s;
        }
    }

    /* Fast path: constant stream (1 unique byte) -> 2 bytes total! */
    if (active == 1) {
        if (dst_cap < 2)
            return 0;
        dst[0] = 1u; /* K = 1 */
        dst[1] = (uint8_t)single_sym;
        return 2;
    }

    /* Normalize frequencies to sum == kRansScale (4096), every active symbol >= 1 */
    uint16_t freq[256] = {};
    uint32_t sum = 0;
    int max_sym = 0;
    uint32_t max_count = 0;
    for (int s = 0; s < 256; ++s) {
        if (counts[s] > 0) {
            uint32_t f = (uint32_t)(((uint64_t)counts[s] * kRansScale) / src_len);
            if (f == 0)
                f = 1;
            freq[s] = (uint16_t)f;
            sum += f;
            if (counts[s] > max_count) {
                max_count = counts[s];
                max_sym = s;
            }
        }
    }

    /* Adjust rounding error so sum == kRansScale exactly */
    while (sum > kRansScale) {
        /* Subtract from symbols with freq > 1, preferring largest */
        int best = -1;
        uint16_t best_f = 1;
        for (int s = 0; s < 256; ++s) {
            if (freq[s] > best_f) {
                best_f = freq[s];
                best = s;
            }
        }
        if (best < 0)
            return 0;
        const uint32_t diff = std::min<uint32_t>(sum - kRansScale, freq[best] - 1u);
        freq[best] = (uint16_t)(freq[best] - diff);
        sum -= diff;
    }
    if (sum < kRansScale) {
        freq[max_sym] = (uint16_t)(freq[max_sym] + (kRansScale - sum));
        sum = kRansScale;
    }

    uint16_t cum[256] = {};
    uint16_t running = 0;
    for (int s = 0; s < 256; ++s) {
        cum[s] = running;
        running = (uint16_t)(running + freq[s]);
    }

    /* Header: 1 byte (K, where 0 means 256) + K * 3 bytes (sym, freq_u16) + 16 bytes (4 states) */
    const size_t header_size = 1u + (size_t)active * 3u + 16u;
    if (header_size >= dst_cap)
        return 0;

    /* Encode backwards into stack buffer (zero heap alloc for tile payloads <= 24 KB) */
    const size_t max_body = dst_cap - header_size;
    uint8_t stack_rev[24576];
    std::vector<uint8_t> heap_rev;
    uint8_t* rev = stack_rev;
    if (max_body > sizeof(stack_rev)) {
        heap_rev.resize(max_body);
        rev = heap_rev.data();
    }
    size_t pos = max_body;

    uint32_t state[4] = {kRansL, kRansL, kRansL, kRansL};
    for (size_t i = src_len; i > 0; --i) {
        const size_t idx = i - 1;
        const uint8_t sym = src[idx];
        const uint32_t f = freq[sym];
        const uint32_t c = cum[sym];
        uint32_t x = state[idx & 3u];
        const uint32_t x_max = ((kRansL >> kRansProbBits) << 8) * f;
        while (x >= x_max) {
            if (pos == 0)
                return 0;
            rev[--pos] = (uint8_t)(x & 0xFFu);
            x >>= 8;
        }
        state[idx & 3u] = ((x / f) << kRansProbBits) + (x % f) + c;
    }

    const size_t body_len = max_body - pos;
    if (header_size + body_len > dst_cap)
        return 0;

    size_t op = 0;
    dst[op++] = (active == 256u) ? 0u : (uint8_t)active;
    for (int s = 0; s < 256; ++s) {
        if (freq[s] > 0) {
            dst[op++] = (uint8_t)s;
            write_u16_le(dst + op, freq[s]);
            op += 2;
        }
    }
    for (int k = 0; k < 4; ++k) {
        write_u32_le(dst + op, state[k]);
        op += 4;
    }
    if (body_len > 0) {
        std::memcpy(dst + op, rev + pos, body_len);
        op += body_len;
    }
    return op;
}

int tc_rans4_decompress(const uint8_t* src, size_t src_len, uint8_t* dst, size_t expected_len) {
    if (!src || !dst || src_len == 0)
        return TC_ERR_INVALID_ARG;
    if (expected_len == 0)
        return TC_OK;

    const uint32_t active = (src[0] == 0u) ? 256u : (uint32_t)src[0];
    if (active == 1u) {
        if (src_len != 2)
            return TC_ERR_CORRUPT_DATA;
        std::memset(dst, src[1], expected_len);
        return TC_OK;
    }

    const size_t header_size = 1u + (size_t)active * 3u + 16u;
    if (src_len < header_size)
        return TC_ERR_CORRUPT_DATA;

    uint16_t freq[256] = {};
    uint16_t cum[256] = {};
    uint8_t  slot_sym[kRansScale];

    size_t ip = 1;
    uint32_t sum = 0;
    for (uint32_t k = 0; k < active; ++k) {
        const uint8_t s = src[ip++];
        const uint16_t f = read_u16_le(src + ip);
        ip += 2;
        if (f == 0 || sum + f > kRansScale || freq[s] != 0)
            return TC_ERR_CORRUPT_DATA;
        freq[s] = f;
        cum[s] = (uint16_t)sum;
        std::memset(slot_sym + sum, s, f);
        sum += f;
    }
    if (sum != kRansScale)
        return TC_ERR_CORRUPT_DATA;

    uint32_t state[4];
    for (int k = 0; k < 4; ++k) {
        state[k] = read_u32_le(src + ip);
        ip += 4;
        if (state[k] < kRansL)
            return TC_ERR_CORRUPT_DATA;
    }

    const uint8_t* ptr = src + ip;
    const uint8_t* end = src + src_len;

    for (size_t i = 0; i < expected_len; ++i) {
        uint32_t x = state[i & 3u];
        const uint32_t slot = x & (kRansScale - 1u);
        const uint8_t sym = slot_sym[slot];
        x = (uint32_t)freq[sym] * (x >> kRansProbBits) + slot - cum[sym];
        while (x < kRansL) {
            if (ptr >= end)
                return TC_ERR_CORRUPT_DATA;
            x = (x << 8) | *ptr++;
        }
        state[i & 3u] = x;
        dst[i] = sym;
    }

    /* Strict validation: entire body consumed and all 4 rANS states returned to initial kRansL */
    if (ptr != end)
        return TC_ERR_CORRUPT_DATA;
    for (int k = 0; k < 4; ++k) {
        if (state[k] != kRansL)
            return TC_ERR_CORRUPT_DATA;
    }

    return TC_OK;
}

} /* extern "C" */
