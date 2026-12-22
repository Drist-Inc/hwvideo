#include "hwvideo/bitstream.hpp"
#include "test_check.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace hwvideo;

int main() {
    // Empty and short buffers
    HWVIDEO_CHECK(find_annex_b_nalus({}).empty());
    HWVIDEO_CHECK(!h264_has_idr({}));
    HWVIDEO_CHECK(!h264_has_sps({}));
    HWVIDEO_CHECK(!h264_has_sps_pps({}));

    const std::array<uint8_t, 2> too_short{0x00, 0x00};
    HWVIDEO_CHECK(find_annex_b_nalus(too_short).empty());

    const std::array<uint8_t, 6> garbage{0x12, 0x34, 0x00, 0x00, 0x02, 0xFF};
    HWVIDEO_CHECK(find_annex_b_nalus(garbage).empty());

    // 4-byte SPS + 3-byte PPS + 4-byte IDR
    const std::vector<uint8_t> keyframe{
        0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x1E,
        0x00, 0x00, 0x01, 0x68, 0xCE, 0x3C, 0x80,
        0x00, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x21,
    };
    const auto nalus = find_annex_b_nalus(keyframe);
    HWVIDEO_CHECK(nalus.size() == 3);
    HWVIDEO_CHECK((nalus[0] == NaluSpan{0, 4, 4}));
    HWVIDEO_CHECK((nalus[1] == NaluSpan{8, 11, 4}));
    HWVIDEO_CHECK((nalus[2] == NaluSpan{15, 19, 4}));
    HWVIDEO_CHECK(h264_nalu_type(keyframe[nalus[0].payload_offset]) == kH264NaluSps);
    HWVIDEO_CHECK(h264_nalu_type(keyframe[nalus[1].payload_offset]) == kH264NaluPps);
    HWVIDEO_CHECK(h264_nalu_type(keyframe[nalus[2].payload_offset]) == kH264NaluIdr);
    HWVIDEO_CHECK(h264_has_idr(keyframe));
    HWVIDEO_CHECK(h264_has_sps(keyframe));
    HWVIDEO_CHECK(h264_has_sps_pps(keyframe));

    // Non-IDR P-slice with AUD & SEI
    const std::vector<uint8_t> delta{
        0x00, 0x00, 0x00, 0x01, 0x09, 0x10,
        0x00, 0x00, 0x01, 0x06, 0x05, 0x01, 0xAA,
        0x00, 0x00, 0x00, 0x01, 0x41, 0x9A, 0x22, 0x33,
    };
    HWVIDEO_CHECK(find_annex_b_nalus(delta).size() == 3);
    HWVIDEO_CHECK(!h264_has_idr(delta));
    HWVIDEO_CHECK(!h264_has_sps(delta));
    HWVIDEO_CHECK(!h264_has_sps_pps(delta));

    // SPS without PPS
    const std::vector<uint8_t> sps_only{0x00, 0x00, 0x01, 0x67, 0x64, 0x00, 0x28};
    HWVIDEO_CHECK(h264_has_sps(sps_only));
    HWVIDEO_CHECK(!h264_has_sps_pps(sps_only));
    HWVIDEO_CHECK(!h264_has_idr(sps_only));

    // Start code with empty payload at end of stream
    const std::vector<uint8_t> trailing_sc{0x00, 0x00, 0x00, 0x01};
    const auto empty_nalu = find_annex_b_nalus(trailing_sc);
    HWVIDEO_CHECK(empty_nalu.size() == 1);
    HWVIDEO_CHECK(empty_nalu[0].payload_size == 0);
    HWVIDEO_CHECK(!h264_has_idr(trailing_sc));

    // Leading garbage before first start code + trailing zeros before 4-byte/3-byte start codes
    const std::vector<uint8_t> padded{
        0xFF, 0xEE,
        0x00, 0x00, 0x01, 0x41, 0x11, 0x00, 0x00,
        0x00, 0x00, 0x01, 0x65, 0x88,
    };
    const auto padded_nalus = find_annex_b_nalus(padded);
    HWVIDEO_CHECK(padded_nalus.size() == 2);
    HWVIDEO_CHECK(padded_nalus[0].payload_offset == 5);
    HWVIDEO_CHECK(padded_nalus[0].payload_size == 2);
    HWVIDEO_CHECK(h264_has_idr(padded));

    // PPS before SPS, two empty units, and an escaped start code inside the SPS.
    const std::vector<uint8_t> reordered{1, 0, 0, 1, 0x68, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0x67, 0, 0, 3, 1, 0x65};
    const std::vector<NaluSpan> expected{{1, 4, 1}, {5, 8, 0}, {8, 12, 0}, {12, 15, 6}};
    HWVIDEO_CHECK(find_annex_b_nalus(reordered) == expected);
    HWVIDEO_CHECK(h264_has_sps(reordered));
    HWVIDEO_CHECK(h264_has_sps_pps(reordered));
    HWVIDEO_CHECK(!h264_has_idr(reordered));

    std::vector<uint8_t> runs(4096, 1);
    runs.insert(runs.end(), 4096, 0);
    runs.insert(runs.end(), {1, 0x65});
    HWVIDEO_CHECK((find_annex_b_nalus(runs) == std::vector<NaluSpan>{{8192 - 3, 8192 + 1, 1}}));
    HWVIDEO_CHECK(h264_has_idr(runs));
    HWVIDEO_CHECK(!h264_has_sps(runs));

    // Deterministic fuzz corpus over malformed/adversarial byte streams (0..128 bytes)
    uint32_t rng = 0xC0FFEE42u;
    const auto next_byte = [&rng]() -> uint8_t {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        // Bias toward 0x00, 0x01, 0x65, 0x67, 0x68 to stress start-code boundaries heavily.
        const uint8_t v = static_cast<uint8_t>(rng & 0xFFu);
        if (v < 96)
            return 0x00;
        if (v < 144)
            return 0x01;
        if (v < 160)
            return 0x65;
        if (v < 176)
            return 0x67;
        if (v < 192)
            return 0x68;
        return v;
    };

    for (size_t trial = 0; trial < 2000; ++trial) {
        const size_t len = trial % 129;
        std::vector<uint8_t> buf(len);
        for (auto& b : buf) b = next_byte();

        const auto found = find_annex_b_nalus(buf);
        size_t prev_end = 0;
        for (size_t i = 0; i < found.size(); ++i) {
            const auto& n = found[i];
            HWVIDEO_CHECK(n.start_code_offset >= prev_end);
            HWVIDEO_CHECK(n.payload_offset == n.start_code_offset + 3 || n.payload_offset == n.start_code_offset + 4);
            HWVIDEO_CHECK(n.payload_offset <= buf.size());
            HWVIDEO_CHECK(n.payload_size <= buf.size() - n.payload_offset);
            if (i + 1 < found.size() && n.payload_size > 0)
                HWVIDEO_CHECK(buf[n.payload_offset + n.payload_size - 1] != 0x00);
            prev_end = n.payload_offset + n.payload_size;
        }

        // Both start-code lengths end in 00 00 01. Check every suffix independently of the scanner.
        size_t count = 0;
        std::array<bool, 32> types{};
        for (size_t i = 2; i < buf.size(); ++i) {
            if (buf[i - 2] != 0 || buf[i - 1] != 0 || buf[i] != 1)
                continue;
            HWVIDEO_CHECK(count < found.size());
            HWVIDEO_CHECK(found[count].payload_offset == i + 1);
            ++count;
            if (i + 1 < buf.size())
                types[h264_nalu_type(buf[i + 1])] = true;
        }
        HWVIDEO_CHECK(found.size() == count);
        HWVIDEO_CHECK(h264_has_idr(buf) == types[kH264NaluIdr]);
        HWVIDEO_CHECK(h264_has_sps(buf) == types[kH264NaluSps]);
        HWVIDEO_CHECK(h264_has_sps_pps(buf) == (types[kH264NaluSps] && types[kH264NaluPps]));
    }

    std::cout << "test_bitstream: PASS\n";
    return 0;
}
