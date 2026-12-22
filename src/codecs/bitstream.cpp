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
            if (data.size() < 3 || from > data.size() - 3)
                return std::nullopt;

            for (size_t i = from + 2; i < data.size();) {
                if (data[i] == 0) {
                    ++i;
                    continue;
                }
                if (data[i] != 1) {
                    const auto zero =
                        std::ranges::find(data.begin() + static_cast<std::ptrdiff_t>(i), data.end(), uint8_t{0});
                    const auto one = std::ranges::find(zero, data.end(), uint8_t{1});
                    if (one == data.end())
                        break;
                    i = one - data.begin();
                }
                if (data[i - 1] == 0 && data[i - 2] == 0) {
                    if (i - from >= 3 && data[i - 3] == 0)
                        return StartCode{i - 3, 4};
                    return StartCode{i - 2, 3};
                }
                // A new 00 00 01 suffix needs at least two zeros after this 01.
                i += 3;
            }
            return std::nullopt;
        }

        bool has_nalu_types(std::span<const uint8_t> data, uint32_t missing) {
            size_t from = 0;
            while (const auto code = find_start_code(data, from)) {
                from = code->offset + code->length;
                if (from == data.size())
                    break;
                missing &= ~(uint32_t{1} << h264_nalu_type(data[from]));
                if (missing == 0)
                    return true;
            }
            return false;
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

    bool h264_has_idr(std::span<const uint8_t> annex_b) { return has_nalu_types(annex_b, 1u << kH264NaluIdr); }

    bool h264_has_sps(std::span<const uint8_t> annex_b) { return has_nalu_types(annex_b, 1u << kH264NaluSps); }

    bool h264_has_sps_pps(std::span<const uint8_t> annex_b) {
        return has_nalu_types(annex_b, (1u << kH264NaluSps) | (1u << kH264NaluPps));
    }

} // namespace hwvideo
