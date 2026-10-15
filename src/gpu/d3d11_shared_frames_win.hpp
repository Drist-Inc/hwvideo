#pragma once

#include "media/types.hpp"

#include <d3d11.h>

#include <memory>

namespace driscord::media {

    class D3d11FrameReader final {
    public:
        [[nodiscard]] static std::shared_ptr<D3d11FrameReader> create(ID3D11Device* device,
                                                                      ID3D11DeviceContext* context);
        ~D3d11FrameReader();
        D3d11FrameReader(const D3d11FrameReader&) = delete;
        D3d11FrameReader& operator=(const D3d11FrameReader&) = delete;

        [[nodiscard]] ID3D11Texture2D* begin_read(const GpuVideoFrameView& frame);
        void end_read(const GpuVideoFrameView& frame);

        struct Impl;

    private:
        explicit D3d11FrameReader(std::unique_ptr<Impl> impl);
        std::unique_ptr<Impl> impl_;
    };

} // namespace driscord::media
