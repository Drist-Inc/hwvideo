#include "hwvideo/frame_geometry.hpp"
#include "hwvideo/pixel_convert.hpp"
#include "hwvideo/types.hpp"
#include "simd/pixel_convert_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace hwvideo {
    namespace {
        int scaled_edge(int source, int64_t numerator, int denominator) {
            return static_cast<int>(
                std::clamp<int64_t>((static_cast<int64_t>(source) * numerator) / denominator, 1, source));
        }

        int round_even_down(int value, int minimum) { return std::max(minimum, value & ~1); }
    } // namespace

    FrameSize fit_within(int width, int height, int max_width, int max_height) {
        if (width <= 0 || height <= 0 || max_width <= 0 || max_height <= 0)
            return {};
        if (width <= max_width && height <= max_height)
            return {width, height};
        const double scale = std::min(static_cast<double>(max_width) / width, static_cast<double>(max_height) / height);
        return {std::clamp(static_cast<int>(std::lround(width * scale)), 1, max_width),
                std::clamp(static_cast<int>(std::lround(height * scale)), 1, max_height)};
    }

    FrameSize fit_nv12_within(int width, int height, int max_width, int max_height) {
        if (width <= 0 || height <= 0)
            return {};
        if (max_width == 0 && max_height == 0)
            return {round_even_down(width, 2), round_even_down(height, 2)};
        const auto fitted = fit_within(width, height, max_width, max_height);
        if (fitted.width <= 0 || fitted.height <= 0 || max_width < 2 || max_height < 2)
            return {};
        return {round_even_down(fitted.width, 2), round_even_down(fitted.height, 2)};
    }

    std::optional<TextureView>
    crop_and_scale(const TextureView& current, const PixelRect& crop, int scaled_width, int scaled_height) {
        if (current.width <= 0 || current.height <= 0 || current.source.x < 0 || current.source.y < 0 ||
            current.source.width <= 0 || current.source.height <= 0 || crop.x < 0 || crop.y < 0 || crop.width <= 0 ||
            crop.height <= 0 || scaled_width <= 0 || scaled_height <= 0 || crop.x > current.width - crop.width ||
            crop.y > current.height - crop.height)
            return std::nullopt;
        const int64_t x_offset = (static_cast<int64_t>(current.source.width) * crop.x) / current.width;
        const int64_t y_offset = (static_cast<int64_t>(current.source.height) * crop.y) / current.height;
        if (x_offset > std::numeric_limits<int>::max() - current.source.x ||
            y_offset > std::numeric_limits<int>::max() - current.source.y)
            return std::nullopt;
        const int x = current.source.x + static_cast<int>(x_offset);
        const int y = current.source.y + static_cast<int>(y_offset);
        const int width = std::min(scaled_edge(current.source.width, crop.width, current.width),
                                   current.source.width - static_cast<int>(x_offset));
        const int height = std::min(scaled_edge(current.source.height, crop.height, current.height),
                                    current.source.height - static_cast<int>(y_offset));
        if (width <= 0 || height <= 0)
            return std::nullopt;
        return TextureView{{x, y, width, height}, scaled_width, scaled_height};
    }

    std::optional<size_t> next_free_slot(std::span<const bool> busy, size_t start) {
        if (busy.empty())
            return std::nullopt;
        const size_t base = start % busy.size();
        for (size_t offset = 0; offset < busy.size(); ++offset) {
            const size_t index = (base + offset) % busy.size();
            if (!busy[index])
                return index;
        }
        return std::nullopt;
    }

    bool i420_to_nv12(const uint8_t* src_y,
                      int src_stride_y,
                      const uint8_t* src_u,
                      int src_stride_u,
                      const uint8_t* src_v,
                      int src_stride_v,
                      uint8_t* dst_y,
                      int dst_stride_y,
                      uint8_t* dst_uv,
                      int dst_stride_uv,
                      int width,
                      int height) {
        return detail::i420_to_nv12_with_backend(active_simd_backend(),
                                                 src_y,
                                                 src_stride_y,
                                                 src_u,
                                                 src_stride_u,
                                                 src_v,
                                                 src_stride_v,
                                                 dst_y,
                                                 dst_stride_y,
                                                 dst_uv,
                                                 dst_stride_uv,
                                                 width,
                                                 height);
    }

    bool nv12_to_i420(const uint8_t* src_y,
                      int src_stride_y,
                      const uint8_t* src_uv,
                      int src_stride_uv,
                      uint8_t* dst_y,
                      int dst_stride_y,
                      uint8_t* dst_u,
                      int dst_stride_u,
                      uint8_t* dst_v,
                      int dst_stride_v,
                      int width,
                      int height) {
        return detail::nv12_to_i420_with_backend(active_simd_backend(),
                                                 src_y,
                                                 src_stride_y,
                                                 src_uv,
                                                 src_stride_uv,
                                                 dst_y,
                                                 dst_stride_y,
                                                 dst_u,
                                                 dst_stride_u,
                                                 dst_v,
                                                 dst_stride_v,
                                                 width,
                                                 height);
    }

} // namespace hwvideo
