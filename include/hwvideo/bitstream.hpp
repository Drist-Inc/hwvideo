#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace hwvideo {

    struct NaluSpan {
        size_t start_code_offset = 0;
        size_t payload_offset = 0;
        size_t payload_size = 0;

        bool operator==(const NaluSpan&) const = default;
    };

    // H.264 NAL unit types (ITU-T H.264 Table 7-1).
    constexpr uint8_t kH264NaluSlice = 1;
    constexpr uint8_t kH264NaluIdr = 5;
    constexpr uint8_t kH264NaluSei = 6;
    constexpr uint8_t kH264NaluSps = 7;
    constexpr uint8_t kH264NaluPps = 8;
    constexpr uint8_t kH264NaluAud = 9;

    [[nodiscard]] constexpr uint8_t h264_nalu_type(uint8_t header_byte) noexcept { return header_byte & 0x1Fu; }

    // Finds all Annex-B (0x000001 / 0x00000001) NAL units in `annex_b`.
    [[nodiscard]] std::vector<NaluSpan> find_annex_b_nalus(std::span<const uint8_t> annex_b);

    // Returns true if `annex_b` contains at least one IDR NAL unit (type 5).
    [[nodiscard]] bool h264_has_idr(std::span<const uint8_t> annex_b);

    // Returns true if `annex_b` contains an SPS NAL unit (type 7).
    [[nodiscard]] bool h264_has_sps(std::span<const uint8_t> annex_b);

    // Returns true if `annex_b` contains both SPS (type 7) and PPS (type 8) NAL units.
    [[nodiscard]] bool h264_has_sps_pps(std::span<const uint8_t> annex_b);

} // namespace hwvideo
