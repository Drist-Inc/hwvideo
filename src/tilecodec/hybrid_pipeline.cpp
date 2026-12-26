#include "hwvideo/hybrid_pipeline.hpp"

#include <algorithm>
#include <cstring>

namespace rdp {

namespace {
inline void put_u16(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}
inline uint16_t get_u16(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
inline void put_u32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}
inline uint32_t get_u32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
} // namespace

HybridTileSender::~HybridTileSender() {
    tc_encoder_destroy(m_enc);
}

bool HybridTileSender::configure(const tc_config_t& cfg) {
    if (m_enc && m_cfg.width == cfg.width && m_cfg.height == cfg.height &&
        m_cfg.near_lossless_shift == cfg.near_lossless_shift &&
        m_cfg.entropy_mode == cfg.entropy_mode &&
        m_cfg.enable_scroll == cfg.enable_scroll &&
        m_cfg.enable_hybrid_video_routing == cfg.enable_hybrid_video_routing &&
        m_cfg.video_bypass_threshold_pct == cfg.video_bypass_threshold_pct &&
        m_cfg.num_threads == cfg.num_threads) {
        return true;
    }
    tc_encoder_destroy(m_enc);
    m_enc = tc_encoder_create(&cfg);
    if (!m_enc)
        return false;
    m_cfg = cfg;
    return true;
}

void HybridTileSender::reset() {
    if (m_enc)
        tc_encoder_reset(m_enc);
}

bool HybridTileSender::encode(const uint8_t* bgra, uint32_t stride,
                              std::vector<uint8_t>& out_packet,
                              tc_frame_stats_t& out_stats) {
    if (!m_enc)
        return false;
    const size_t cap = tc_max_encoded_size(m_cfg.width, m_cfg.height);
    if (m_scratch.size() < cap)
        m_scratch.resize(cap);
    size_t written = 0;
    const int rc = tc_encode_frame(m_enc, bgra, stride, m_scratch.data(), m_scratch.size(),
                                   &written, &out_stats, nullptr);
    if (rc != TC_OK)
        return false;
    out_packet.assign(m_scratch.data(), m_scratch.data() + written);
    return true;
}

std::vector<std::vector<uint8_t>> HybridTileSender::chunkPacket(const std::vector<uint8_t>& packet) {
    std::vector<std::vector<uint8_t>> chunks;
    if (packet.empty())
        return chunks;
    const uint32_t fid = ++m_frame_id;
    const uint16_t count = (uint16_t)((packet.size() + kMaxChunkPayload - 1u) / kMaxChunkPayload);
    chunks.reserve(count);
    for (uint16_t i = 0; i < count; ++i) {
        const size_t off = (size_t)i * kMaxChunkPayload;
        const size_t len = std::min(kMaxChunkPayload, packet.size() - off);
        std::vector<uint8_t> buf(kChunkHeaderSize + len);
        put_u32(buf.data() + 0, fid);
        put_u16(buf.data() + 4, i);
        put_u16(buf.data() + 6, count);
        put_u32(buf.data() + 8, (uint32_t)packet.size());
        std::memcpy(buf.data() + kChunkHeaderSize, packet.data() + off, len);
        chunks.push_back(std::move(buf));
    }
    return chunks;
}

HybridTileReceiver::~HybridTileReceiver() {
    tc_decoder_destroy(m_dec);
}

bool HybridTileReceiver::configure(uint32_t width, uint32_t height) {
    if (m_dec && m_width == width && m_height == height)
        return true;
    tc_decoder_destroy(m_dec);
    m_dec = tc_decoder_create(width, height);
    if (!m_dec)
        return false;
    m_width = width;
    m_height = height;
    return true;
}

void HybridTileReceiver::reset() {
    if (m_dec)
        tc_decoder_reset(m_dec);
    m_has_frame_id = false;
    m_frame_complete = false;
    m_cur_frame_id = 0;
    m_expected_chunks = 0;
    m_received_chunks = 0;
    m_expected_bytes = 0;
    m_reassembly.clear();
    m_chunk_seen.clear();
}

bool HybridTileReceiver::pushChunk(const uint8_t* data, size_t size, std::vector<uint8_t>& out_packet) {
    if (!data || size < HybridTileSender::kChunkHeaderSize)
        return false;
    const uint32_t fid = get_u32(data + 0);
    const uint16_t idx = get_u16(data + 4);
    const uint16_t cnt = get_u16(data + 6);
    const uint32_t tot = get_u32(data + 8);
    if (cnt == 0 || idx >= cnt || tot == 0 || tot > 64u * 1024u * 1024u)
        return false;

    /* Strict chunk count & exact positional payload length invariants (P0-3) */
    const uint32_t expected_cnt = (tot + (uint32_t)HybridTileSender::kMaxChunkPayload - 1u) /
                                  (uint32_t)HybridTileSender::kMaxChunkPayload;
    if ((uint32_t)cnt != expected_cnt)
        return false;

    const size_t payload_len = size - HybridTileSender::kChunkHeaderSize;
    const size_t off = (size_t)idx * HybridTileSender::kMaxChunkPayload;
    const size_t expected_len = (idx + 1u < cnt)
                                    ? HybridTileSender::kMaxChunkPayload
                                    : (size_t)tot - off;
    if (payload_len != expected_len || off + payload_len > tot)
        return false;

    if (!m_has_frame_id || fid != m_cur_frame_id) {
        /* Wrap-around safe uint32_t sequence comparison */
        if (m_has_frame_id && (int32_t)(fid - m_cur_frame_id) < 0)
            return false;
        m_has_frame_id = true;
        m_frame_complete = false;
        m_cur_frame_id = fid;
        m_expected_chunks = cnt;
        m_received_chunks = 0;
        m_expected_bytes = tot;
        m_reassembly.assign(tot, 0);
        m_chunk_seen.assign(cnt, 0);
    } else {
        /* Reject duplicate/late chunks for an already completed frame (prevents UB on empty m_chunk_seen!) */
        if (m_frame_complete || cnt != m_expected_chunks || tot != m_expected_bytes ||
            m_chunk_seen.size() != cnt || m_reassembly.size() != tot)
            return false;
    }

    if (!m_chunk_seen[idx]) {
        std::memcpy(m_reassembly.data() + off, data + HybridTileSender::kChunkHeaderSize, payload_len);
        m_chunk_seen[idx] = 1;
        ++m_received_chunks;
    }

    if (m_received_chunks == m_expected_chunks) {
        out_packet = std::move(m_reassembly);
        m_reassembly.clear();
        m_chunk_seen.clear();
        m_received_chunks = 0;
        m_frame_complete = true;
        return true;
    }
    return false;
}

bool HybridTileReceiver::decodeAndComposite(const uint8_t* packet, size_t packet_size,
                                            const uint8_t* base_bgra, uint32_t base_stride,
                                            uint8_t* out_bgra, uint32_t out_stride) {
    if (!m_dec)
        return false;
    const int rc = base_bgra
        ? tc_composite_over_base(m_dec, packet, packet_size, base_bgra, base_stride, out_bgra, out_stride, nullptr)
        : tc_decode_frame(m_dec, packet, packet_size, out_bgra, out_stride, nullptr);
    return rc == TC_OK;
}

bool HybridTileReceiver::needsKeyframe() const {
    return tc_decoder_needs_keyframe(m_dec) != 0;
}

} // namespace rdp
