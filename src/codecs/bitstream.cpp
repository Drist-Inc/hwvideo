#include "hwvideo/bitstream.hpp"

#include <algorithm>
#include <optional>

namespace hwvideo {
    namespace {
        struct StartCode {
            size_t offset = 0;
            size_t length = 0;
        };

        std::optional<StartCode> find_start_code(std::span<const uint8_t> data, size_t from) {
            const size_t size = data.size();
            if (size < 3 || from > size - 3)
                return std::nullopt;

            for (size_t i = from; i + 2 < size; ++i) {
                if (data[i] != 0 || data[i + 1] != 0)
                    continue;
                if (data[i + 2] == 1)
                    return StartCode{i, 3};
                if (data[i + 2] == 0 && i + 3 < size && data[i + 3] == 1)
                    return StartCode{i, 4};
            }
            return std::nullopt;
        }
    } // namespace

    std::vector<NaluSpan> find_annex_b_nalus(std::span<const uint8_t> annex_b) {
        std::vector<NaluSpan> nalus;
        auto current = find_start_code(annex_b, 0);
        while (current) {
            const size_t payload_start = current->offset + current->length;
            const auto next = find_start_code(annex_b, payload_start);
            size_t payload_end = next ? next->offset : annex_b.size();
            // Trailing zero bytes before the next start code are Annex-B zero_byte padding.
            while (payload_end > payload_start && next && annex_b[payload_end - 1] == 0)
                --payload_end;
            nalus.push_back(NaluSpan{
                .start_code_offset = current->offset,
                .payload_offset = payload_start,
                .payload_size = payload_end - payload_start,
            });
            current = next;
        }
        return nalus;
    }

    bool h264_has_idr(std::span<const uint8_t> annex_b) {
        const auto nalus = find_annex_b_nalus(annex_b);
        return std::ranges::any_of(nalus, [annex_b](const NaluSpan& nalu) {
            return nalu.payload_size > 0 && h264_nalu_type(annex_b[nalu.payload_offset]) == kH264NaluIdr;
        });
    }

    bool h264_has_sps(std::span<const uint8_t> annex_b) {
        const auto nalus = find_annex_b_nalus(annex_b);
        return std::ranges::any_of(nalus, [annex_b](const NaluSpan& nalu) {
            return nalu.payload_size > 0 && h264_nalu_type(annex_b[nalu.payload_offset]) == kH264NaluSps;
        });
    }

    bool h264_has_sps_pps(std::span<const uint8_t> annex_b) {
        bool has_sps = false;
        bool has_pps = false;
        for (const auto& nalu : find_annex_b_nalus(annex_b)) {
            if (nalu.payload_size == 0)
                continue;
            const uint8_t type = h264_nalu_type(annex_b[nalu.payload_offset]);
            if (type == kH264NaluSps)
                has_sps = true;
            else if (type == kH264NaluPps)
                has_pps = true;
            if (has_sps && has_pps)
                return true;
        }
        return false;
    }

} // namespace hwvideo
