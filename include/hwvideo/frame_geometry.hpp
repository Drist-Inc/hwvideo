#pragma once

#include "hwvideo/types.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace hwvideo {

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

        bool operator==(const FrameSize&) const = default;
    };

    [[nodiscard]] FrameSize fit_within(int width, int height, int max_width, int max_height);
    [[nodiscard]] FrameSize fit_nv12_within(int width, int height, int max_width, int max_height);
    [[nodiscard]] std::optional<TextureView>
    crop_and_scale(const TextureView& current, const PixelRect& crop, int scaled_width, int scaled_height);
    [[nodiscard]] std::optional<size_t> next_free_slot(std::span<const bool> busy, size_t start);

    // Portable planar I420 <-> semi-planar NV12 converters (no external libyuv required).
    // Returns true on success, false if dimensions, pointers, or strides are invalid.
    [[nodiscard]] bool i420_to_nv12(const uint8_t* src_y,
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
                                    int height);

    [[nodiscard]] inline bool i420_to_nv12(const I420FrameView& src,
                                           uint8_t* dst_y,
                                           int dst_stride_y,
                                           uint8_t* dst_uv,
                                           int dst_stride_uv) {
        return i420_to_nv12(src.y,
                            src.y_stride,
                            src.u,
                            src.u_stride,
                            src.v,
                            src.v_stride,
                            dst_y,
                            dst_stride_y,
                            dst_uv,
                            dst_stride_uv,
                            src.width,
                            src.height);
    }

    [[nodiscard]] bool nv12_to_i420(const uint8_t* src_y,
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
                                    int height);

} // namespace hwvideo
