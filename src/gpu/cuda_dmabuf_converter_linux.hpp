#pragma once

#include "media/video/screen/pipewire_gpu_capture_linux.hpp"

#include <expected>
#include <memory>
#include <string>

namespace driscord::media::detail {

    struct CudaDriver;

    [[nodiscard]] std::expected<std::unique_ptr<DmaBufConverter>, std::string>
    create_cuda_dmabuf_converter(std::shared_ptr<const CudaDriver> driver, int ordinal);

} // namespace driscord::media::detail
