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

    // Leading garbage before first start code + trailing zeros before 3-byte start code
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

    std::cout << "test_bitstream: PASS\n";
    return 0;
}
