#include "media/video/gpu/frame_reader.hpp"

#include <utility>

namespace driscord::media {

    // Software decoders deliver CPU frames without the desktop GPU import APIs.
#if defined(_WIN32)
    std::unique_ptr<GpuFrameReader> GpuFrameReader::create(ID3D11Device*, ID3D11DeviceContext*) { return {}; }
#elif defined(__APPLE__)
    std::unique_ptr<GpuFrameReader> GpuFrameReader::create(void*, void*) { return {}; }
#else
    std::unique_ptr<GpuFrameReader> GpuFrameReader::create(void*, GlProc) { return {}; }
#endif

    GpuFrameReader::GpuFrameReader(std::shared_ptr<Impl> impl)
        : impl_(std::move(impl)) {}

    GpuFrameReader::~GpuFrameReader() = default;

    std::unique_ptr<GpuFrameRead> GpuFrameReader::read(const GpuVideoFrameView&) { return {}; }

#if !defined(_WIN32) && !defined(__APPLE__)
    int64_t gl_render_adapter(void*, GpuFrameReader::GlProc) { return 0; }
#endif

} // namespace driscord::media
