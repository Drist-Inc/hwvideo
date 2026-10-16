#include "media/video/gpu/frame_geometry.hpp"

#include "utils/log.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace driscord::media::detail {
    namespace {
        int scaled_edge(int edge, int source_extent, int view_extent) {
            const int64_t numerator = static_cast<int64_t>(edge) * source_extent;
            return static_cast<int>((numerator + view_extent / 2) / view_extent);
        }
    } // namespace

    FrameSize fit_within(int width, int height, int max_width, int max_height) {
        const double scale = std::min({1.0,
                                       static_cast<double>(max_width) / static_cast<double>(width),
                                       static_cast<double>(max_height) / static_cast<double>(height)});
        return {
            .width = std::max(1, static_cast<int>(std::floor(static_cast<double>(width) * scale))),
            .height = std::max(1, static_cast<int>(std::floor(static_cast<double>(height) * scale))),
        };
    }

    FrameSize fit_nv12_within(int width, int height, int max_width, int max_height) {
        const auto fitted = max_width > 0 && max_height > 0 ? fit_within(width, height, max_width, max_height)
                                                            : FrameSize{width, height};
        return {.width = std::max(2, fitted.width & ~1), .height = std::max(2, fitted.height & ~1)};
    }

    std::optional<TextureView> crop_and_scale(const TextureView& view, const PixelRect& crop, int width, int height) {
        if (width <= 0 || height <= 0 || view.width <= 0 || view.height <= 0 || crop.width <= 0 || crop.height <= 0 ||
            crop.x < 0 || crop.y < 0 || crop.x > view.width - crop.width || crop.y > view.height - crop.height)
            return std::nullopt;
        const int left = scaled_edge(crop.x, view.source.width, view.width);
        const int top = scaled_edge(crop.y, view.source.height, view.height);
        const int right = scaled_edge(crop.x + crop.width, view.source.width, view.width);
        const int bottom = scaled_edge(crop.y + crop.height, view.source.height, view.height);
        TextureView result;
        result.source = {view.source.x + left,
                         view.source.y + top,
                         std::max(1, right - left),
                         std::max(1, bottom - top)};
        result.width = width;
        result.height = height;
        return result;
    }

    std::optional<size_t> next_free_slot(std::span<const bool> busy, size_t cursor) {
        for (size_t step = 0; step < busy.size(); ++step) {
            const size_t index = (cursor + step) % busy.size();
            if (!busy[index])
                return index;
        }
        return std::nullopt;
    }

    CaptureRoute choose_capture_route(bool device_available,
                                      bool wgc_supported,
                                      DesktopCaptureKind kind,
                                      WindowCaptureMethod window_method) {
        if (!device_available || !wgc_supported)
            return CaptureRoute::Cpu;
        switch (kind) {
            case DesktopCaptureKind::Screen:
                return CaptureRoute::Textures;
            case DesktopCaptureKind::Window:
                return window_method == WindowCaptureMethod::Wgc ? CaptureRoute::Textures : CaptureRoute::Cpu;
            case DesktopCaptureKind::Portal:
                return CaptureRoute::Cpu;
        }
        LOG_ERROR() << "choose_capture_route: no kind " << static_cast<int>(kind);
        return CaptureRoute::Cpu;
    }

    PreviewRoute choose_preview_route(PreviewMode mode, int64_t capture_adapter, int64_t render_adapter) {
        if (capture_adapter == 0 || capture_adapter != render_adapter)
            return PreviewRoute::Cpu;
        switch (mode) {
            case PreviewMode::Bounded:
            case PreviewMode::FullResolution:
                return PreviewRoute::Gpu;
            case PreviewMode::Disabled:
            case PreviewMode::Remote:
            case PreviewMode::BoundedAndRemote:
            case PreviewMode::FullResolutionAndRemote:
                return PreviewRoute::Cpu;
        }
        LOG_ERROR() << "choose_preview_route: no mode " << static_cast<int>(mode);
        return PreviewRoute::Cpu;
    }

} // namespace driscord::media::detail
