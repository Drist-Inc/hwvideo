#pragma once

#include "hwvideo/types.hpp"

#include <cstdint>
#include <memory>

#if defined(_WIN32)
struct ID3D11Device;
struct ID3D11DeviceContext;
#endif

namespace hwvideo {

    struct PlaneTextures {
        uint64_t luma = 0;
        uint64_t chroma = 0;

        [[nodiscard]] constexpr uint64_t operator[](size_t index) const noexcept {
            return index == 0 ? luma : (index == 1 ? chroma : 0);
        }
    };

    class GpuFrameRead {
    public:
        virtual ~GpuFrameRead() = default;
        [[nodiscard]] virtual PlaneTextures textures() const = 0;
    };

    class GpuFrameReader final {
    public:
        struct Impl;
        using GlProc = void (*(*)(const char*))();

        ~GpuFrameReader();
        GpuFrameReader(const GpuFrameReader&) = delete;
        GpuFrameReader& operator=(const GpuFrameReader&) = delete;

#if defined(_WIN32)
        [[nodiscard]] static std::unique_ptr<GpuFrameReader> create(ID3D11Device* device,
                                                                    ID3D11DeviceContext* context);
#elif defined(__APPLE__)
        [[nodiscard]] static std::unique_ptr<GpuFrameReader> create(void* metal_device, void* metal_queue);
#else
        [[nodiscard]] static std::unique_ptr<GpuFrameReader> create(void* egl_display, GlProc gl_proc);
#endif

        [[nodiscard]] std::unique_ptr<GpuFrameRead> read(const GpuVideoFrameView& frame);

        explicit GpuFrameReader(std::shared_ptr<Impl> impl);

    private:
        std::shared_ptr<Impl> impl_;
    };

#if !defined(_WIN32) && !defined(__APPLE__)
    [[nodiscard]] int64_t gl_render_adapter(void* egl_display, GpuFrameReader::GlProc gl_proc);
#endif

} // namespace hwvideo
