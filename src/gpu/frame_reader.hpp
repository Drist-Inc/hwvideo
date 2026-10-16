#pragma once

#include "media/types.hpp"

#include <array>
#include <cstdint>
#include <memory>

#if defined(_WIN32)
#include <d3d11.h>
#endif

namespace driscord::media {

    using PlaneTextures = std::array<uint64_t, 2>;

    class GpuFrameRead {
    public:
        virtual ~GpuFrameRead() = default;
        [[nodiscard]] virtual PlaneTextures textures() const = 0;
    };

    class GpuFrameReader final {
    public:
#if defined(_WIN32)
        [[nodiscard]] static std::unique_ptr<GpuFrameReader> create(ID3D11Device* device, ID3D11DeviceContext* context);
#elif defined(__APPLE__)
        [[nodiscard]] static std::unique_ptr<GpuFrameReader> create(void* metal_device, void* metal_queue);
#else
        using GlProc = void* (*) (const char* name);
        [[nodiscard]] static std::unique_ptr<GpuFrameReader> create(void* egl_display, GlProc gl_proc);
#endif
        ~GpuFrameReader();
        GpuFrameReader(const GpuFrameReader&) = delete;
        GpuFrameReader& operator=(const GpuFrameReader&) = delete;

        [[nodiscard]] std::unique_ptr<GpuFrameRead> read(const GpuVideoFrameView& frame);

        struct Impl;
        explicit GpuFrameReader(std::shared_ptr<Impl> impl);

    private:
        std::shared_ptr<Impl> impl_;
    };

#if !defined(_WIN32) && !defined(__APPLE__)
    [[nodiscard]] int64_t gl_render_adapter(void* egl_display, GpuFrameReader::GlProc gl_proc);
#endif

} // namespace driscord::media
