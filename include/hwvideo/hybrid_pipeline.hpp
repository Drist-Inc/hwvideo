#pragma once

#include "hwvideo/tilecodec.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace rdp {

/*
 * Qt-free, WebRTC-free Hybrid Tile Screen Pipeline wrapper.
 *
 * Wire chunking for SCTP DataChannel (max 60 KB per message):
 *   Header (12 bytes): frame_id(u32), chunk_idx(u16), chunk_count(u16), total_bytes(u32)
 */
class HybridTileSender {
public:
    static constexpr size_t kMaxChunkPayload = 56 * 1024;
    static constexpr size_t kChunkHeaderSize = 12;

    HybridTileSender() = default;
    ~HybridTileSender();

    HybridTileSender(const HybridTileSender&) = delete;
    HybridTileSender& operator=(const HybridTileSender&) = delete;

    bool configure(const tc_config_t& cfg);
    void reset();

    /* Encodes BGRA8 frame into raw tile packet + optional SCTP chunks. */
    bool encode(const uint8_t* bgra, uint32_t stride,
                std::vector<uint8_t>& out_packet,
                tc_frame_stats_t& out_stats);

    std::vector<std::vector<uint8_t>> chunkPacket(const std::vector<uint8_t>& packet);

    uint32_t width() const { return m_cfg.width; }
    uint32_t height() const { return m_cfg.height; }

private:
    tc_config_t m_cfg{};
    tc_encoder_t* m_enc = nullptr;
    uint32_t m_frame_id = 0;
    std::vector<uint8_t> m_scratch;
};

class HybridTileReceiver {
public:
    HybridTileReceiver() = default;
    ~HybridTileReceiver();

    HybridTileReceiver(const HybridTileReceiver&) = delete;
    HybridTileReceiver& operator=(const HybridTileReceiver&) = delete;

    bool configure(uint32_t width, uint32_t height);
    void reset();

    /* Feeds a single SCTP chunk; returns true and fills out_packet when a complete frame is reassembled. */
    bool pushChunk(const uint8_t* data, size_t size, std::vector<uint8_t>& out_packet);

    /* Decodes & composites 4:4:4 UI/COPY_RECT/SKIP tiles over optional H.264/AV1 base BGRA frame. */
    bool decodeAndComposite(const uint8_t* packet, size_t packet_size,
                            const uint8_t* base_bgra, uint32_t base_stride,
                            uint8_t* out_bgra, uint32_t out_stride);

    bool needsKeyframe() const;
    uint32_t width() const { return m_width; }
    uint32_t height() const { return m_height; }

private:
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    tc_decoder_t* m_dec = nullptr;

    bool m_has_frame_id = false;
    bool m_frame_complete = false;
    uint32_t m_cur_frame_id = 0;
    uint16_t m_expected_chunks = 0;
    uint16_t m_received_chunks = 0;
    uint32_t m_expected_bytes = 0;
    std::vector<uint8_t> m_reassembly;
    std::vector<uint8_t> m_chunk_seen;
};

} // namespace rdp
