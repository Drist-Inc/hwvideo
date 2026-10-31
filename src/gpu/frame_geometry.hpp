#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace driscord::media::detail {

    struct PixelRect {
        int x = 0;
        int y = 0;
        int width = 0;
        int height = 0;
        bool operator==(const PixelRect&) const = default;
    };

    struct TextureView {
        PixelRect source;
        int width = 0;
        int height = 0;
        bool operator==(const TextureView&) const = default;
    };

    struct FrameSize {
        int width = 0;
        int height = 0;
    };

    FrameSize fit_within(int width, int height, int max_width, int max_height);
    FrameSize fit_nv12_within(int width, int height, int max_width, int max_height);
    std::optional<TextureView> crop_and_scale(const TextureView& view, const PixelRect& crop, int width, int height);
    std::optional<size_t> next_free_slot(std::span<const bool> busy, size_t cursor);
} // namespace driscord::media::detail
