#pragma once

#include "hwvideo/types.hpp"

#include <d3d11.h>

#include <expected>
#include <functional>
#include <memory>

namespace hwvideo::detail {

    class D3d11SharedFrames;

    [[nodiscard]] std::shared_ptr<D3d11SharedFrames> create_render_frames(ID3D11Device& device);
    [[nodiscard]] std::expected<std::shared_ptr<const GpuFrame>, HRESULT>
    render_frame(D3d11SharedFrames& frames,
                 int width,
                 int height,
                 const std::function<HRESULT(ID3D11Texture2D& target)>& draw);

} // namespace hwvideo::detail
