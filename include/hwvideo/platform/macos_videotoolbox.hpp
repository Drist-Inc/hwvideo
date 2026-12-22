#pragma once

#include "hwvideo/types.hpp"

#include <CoreVideo/CoreVideo.h>

#include <memory>

namespace hwvideo::detail {

    [[nodiscard]] std::shared_ptr<const GpuFrame> pixel_buffer_frame(CVPixelBufferRef buffer);

} // namespace hwvideo::detail
