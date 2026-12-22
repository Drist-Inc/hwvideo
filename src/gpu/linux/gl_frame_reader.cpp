#include "hwvideo/frame_reader.hpp"
#include "hwvideo/log.hpp"
#include "hwvideo/platform/linux_gpu.hpp"

#include <algorithm>
#include <string_view>

#if !defined(HWVIDEO_HAVE_GL_READER)
#define HWVIDEO_HAVE_GL_READER 1
#endif

namespace hwvideo::detail {
    bool has_extension(const char* list, std::string_view name) {
        for (std::string_view rest = list ? list : ""; !rest.empty();) {
            const auto end = std::min(rest.find(' '), rest.size());
            if (rest.substr(0, end) == name)
                return true;
            rest.remove_prefix(std::min(end + 1, rest.size()));
        }
        return false;
    }
} // namespace hwvideo::detail

#if HWVIDEO_HAVE_GL_READER
#define EGL_NO_X11
#define MESA_EGL_NO_X11_HEADERS
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>
#include <GL/glext.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace hwvideo::detail {
#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
    namespace {
        constexpr uint32_t fourcc(char a, char b, char c, char d) {
            return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 8) | (static_cast<uint32_t>(c) << 16) |
                   (static_cast<uint32_t>(d) << 24);
        }

        constexpr std::array<uint32_t, 2> kLayerFormats{fourcc('R', '8', ' ', ' '), fourcc('G', 'R', '8', '8')};
        constexpr uint64_t kDrmFormatModInvalid = 0x00ffffffffffffffULL;
        constexpr std::array<std::array<int32_t, 5>, AV_DRM_MAX_PLANES> kPlaneAttributes{{
            {EGL_DMA_BUF_PLANE0_FD_EXT,
             EGL_DMA_BUF_PLANE0_OFFSET_EXT,
             EGL_DMA_BUF_PLANE0_PITCH_EXT,
             EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT,
             EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT},
            {EGL_DMA_BUF_PLANE1_FD_EXT,
             EGL_DMA_BUF_PLANE1_OFFSET_EXT,
             EGL_DMA_BUF_PLANE1_PITCH_EXT,
             EGL_DMA_BUF_PLANE1_MODIFIER_LO_EXT,
             EGL_DMA_BUF_PLANE1_MODIFIER_HI_EXT},
            {EGL_DMA_BUF_PLANE2_FD_EXT,
             EGL_DMA_BUF_PLANE2_OFFSET_EXT,
             EGL_DMA_BUF_PLANE2_PITCH_EXT,
             EGL_DMA_BUF_PLANE2_MODIFIER_LO_EXT,
             EGL_DMA_BUF_PLANE2_MODIFIER_HI_EXT},
            {EGL_DMA_BUF_PLANE3_FD_EXT,
             EGL_DMA_BUF_PLANE3_OFFSET_EXT,
             EGL_DMA_BUF_PLANE3_PITCH_EXT,
             EGL_DMA_BUF_PLANE3_MODIFIER_LO_EXT,
             EGL_DMA_BUF_PLANE3_MODIFIER_HI_EXT},
        }};
    } // namespace

    void append_dma_buf_plane(std::vector<int32_t>& attributes,
                              size_t plane,
                              int fd,
                              uint32_t offset,
                              uint32_t pitch,
                              uint64_t modifier) {
        const auto& names = kPlaneAttributes[plane];
        attributes.insert(
            attributes.end(),
            {names[0], fd, names[1], static_cast<int32_t>(offset), names[2], static_cast<int32_t>(pitch)});
        if (modifier != kDrmFormatModInvalid)
            attributes.insert(attributes.end(),
                              {names[3],
                               static_cast<int32_t>(modifier & 0xffffffffU),
                               names[4],
                               static_cast<int32_t>(modifier >> 32)});
    }

    std::vector<int32_t> dma_buf_image_attributes(const AVDRMFrameDescriptor& frame, int layer, int width, int height) {
        if (width < 2 || height < 2 || width > kMaxFrameDimension || height > kMaxFrameDimension)
            return {};
        if (frame.nb_layers != 2 || layer < 0 || layer > 1 || frame.nb_objects < 1 ||
            frame.nb_objects > AV_DRM_MAX_PLANES)
            return {};
        const auto& described = frame.layers[layer];
        if (described.format != kLayerFormats[static_cast<size_t>(layer)] || described.nb_planes < 1 ||
            described.nb_planes > AV_DRM_MAX_PLANES)
            return {};
        const int divisor = layer == 0 ? 1 : 2;
        std::vector<int32_t> attributes{EGL_LINUX_DRM_FOURCC_EXT,
                                        static_cast<int32_t>(described.format),
                                        EGL_WIDTH,
                                        ((width + 1) & ~1) / divisor,
                                        EGL_HEIGHT,
                                        ((height + 1) & ~1) / divisor};
        for (int index = 0; index < described.nb_planes; ++index) {
            const auto& plane = described.planes[index];
            if (plane.object_index < 0 || plane.object_index >= frame.nb_objects)
                return {};
            const auto& object = frame.objects[plane.object_index];
            if (object.fd < 0 || plane.offset < 0 || plane.pitch <= 0 ||
                static_cast<uint64_t>(plane.offset) > std::numeric_limits<uint32_t>::max() ||
                static_cast<uint64_t>(plane.pitch) > std::numeric_limits<uint32_t>::max())
                return {};
            append_dma_buf_plane(attributes,
                                 static_cast<size_t>(index),
                                 object.fd,
                                 static_cast<uint32_t>(plane.offset),
                                 static_cast<uint32_t>(plane.pitch),
                                 object.format_modifier);
        }
        attributes.push_back(EGL_NONE);
        return attributes;
    }
#endif

} // namespace hwvideo::detail

namespace hwvideo {
    namespace {
        using detail::has_extension;
        using GlProc = GpuFrameReader::GlProc;
        using ImageTargetTexture = void (*)(GLenum target, void* image);
        using QueryRendererInteger = int (*)(int attribute, unsigned int* value);

        constexpr int kGlxRendererVendorId = 0x8183;
        constexpr int kGlxRendererDeviceId = 0x8184;

        template<class T>
        T resolve(GlProc proc, const char* name) {
            return reinterpret_cast<T>(proc(name));
        }

        bool has_fences(const char* version, const char* extensions) {
            const std::string_view text = version ? version : "";
            const bool es = text.starts_with("OpenGL ES ");
            int major = 0;
            int minor = 0;
            if (std::sscanf(version ? version + (es ? 10 : 0) : "", "%d.%d", &major, &minor) != 2)
                return has_extension(extensions, "GL_ARB_sync");
            const bool core = es ? major >= 3 : major > 3 || (major == 3 && minor >= 2);
            return core || has_extension(extensions, "GL_ARB_sync");
        }

        struct GlFunctions {
            decltype(&::glGenTextures) gen_textures = nullptr;
            decltype(&::glDeleteTextures) delete_textures = nullptr;
            decltype(&::glBindTexture) bind_texture = nullptr;
            decltype(&::glTexParameteri) parameter = nullptr;
            decltype(&::glTexImage2D) image = nullptr;
            PFNGLFENCESYNCPROC fence = nullptr;
            PFNGLCLIENTWAITSYNCPROC wait = nullptr;
            PFNGLDELETESYNCPROC delete_sync = nullptr;
            decltype(&::glFlush) flush = nullptr;
            decltype(&::glFinish) finish = nullptr;
            decltype(&::glGetError) error = nullptr;
            decltype(&::glGetString) string = nullptr;
        };

        bool load(GlFunctions& gl, GlProc proc) {
            gl.gen_textures = resolve<decltype(gl.gen_textures)>(proc, "glGenTextures");
            gl.delete_textures = resolve<decltype(gl.delete_textures)>(proc, "glDeleteTextures");
            gl.bind_texture = resolve<decltype(gl.bind_texture)>(proc, "glBindTexture");
            gl.parameter = resolve<decltype(gl.parameter)>(proc, "glTexParameteri");
            gl.image = resolve<decltype(gl.image)>(proc, "glTexImage2D");
            gl.fence = resolve<decltype(gl.fence)>(proc, "glFenceSync");
            gl.wait = resolve<decltype(gl.wait)>(proc, "glClientWaitSync");
            gl.delete_sync = resolve<decltype(gl.delete_sync)>(proc, "glDeleteSync");
            gl.flush = resolve<decltype(gl.flush)>(proc, "glFlush");
            gl.finish = resolve<decltype(gl.finish)>(proc, "glFinish");
            gl.error = resolve<decltype(gl.error)>(proc, "glGetError");
            gl.string = resolve<decltype(gl.string)>(proc, "glGetString");
            return gl.gen_textures && gl.delete_textures && gl.bind_texture && gl.parameter && gl.image && gl.fence &&
                   gl.wait && gl.delete_sync && gl.flush && gl.finish && gl.error && gl.string;
        }

        GLenum clear_errors(const GlFunctions& gl) {
            GLenum first = GL_NO_ERROR;
            for (int attempt = 0; attempt < 16; ++attempt) {
                const GLenum error = gl.error();
                if (error == GL_NO_ERROR)
                    break;
                if (first == GL_NO_ERROR)
                    first = error;
            }
            return first;
        }

        struct EglFunctions {
            decltype(&::eglGetError) error = nullptr;
            PFNEGLCREATEIMAGEKHRPROC create_image = nullptr;
            PFNEGLDESTROYIMAGEKHRPROC destroy_image = nullptr;
            ImageTargetTexture target_texture = nullptr;
        };

        bool load(EglFunctions& egl, void* display, GlProc proc, const char* gl_extensions) {
            const auto query = resolve<decltype(&::eglQueryString)>(proc, "eglQueryString");
            const char* extensions = query ? query(display, EGL_EXTENSIONS) : nullptr;
            if (!has_extension(extensions, "EGL_EXT_image_dma_buf_import") ||
                !has_extension(extensions, "EGL_EXT_image_dma_buf_import_modifiers") ||
                (gl_extensions && !has_extension(gl_extensions, "GL_OES_EGL_image")))
                return false;
            egl.error = resolve<decltype(egl.error)>(proc, "eglGetError");
            egl.create_image = resolve<decltype(egl.create_image)>(proc, "eglCreateImageKHR");
            egl.destroy_image = resolve<decltype(egl.destroy_image)>(proc, "eglDestroyImageKHR");
            egl.target_texture = resolve<ImageTargetTexture>(proc, "glEGLImageTargetTexture2DOES");
            return egl.error && egl.create_image && egl.destroy_image && egl.target_texture;
        }

        enum class DmaBufImport
        {
            Available,
            Disabled,
        };

        enum class CudaInterop
        {
            Unchecked,
            Available,
            Unavailable,
        };

        enum class PairKind
        {
            DmaBuf,
            Cuda,
        };

        enum class PairState
        {
            Free,
            Reading,
            Releasing,
        };

        struct Pair {
            std::array<GLuint, 2> textures{};
#if defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC
            std::array<CUgraphicsResource, 2> resources{};
            CUcontext context = nullptr;
            CUdevice device = 0;
#endif
            int width = 0;
            int height = 0;
            PairKind kind = PairKind::DmaBuf;
            PairState state = PairState::Free;
            GLsync fence = nullptr;
            std::shared_ptr<const GpuFrame> lease;
#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
            detail::DmaBufIdentity identity{};
#endif
            size_t reads = 0;
            uint64_t used = 0;
        };

        std::optional<std::filesystem::path> egl_render_node(void* display, GlProc proc) {
            const auto query_string = resolve<decltype(&::eglQueryString)>(proc, "eglQueryString");
            const auto query_display = resolve<PFNEGLQUERYDISPLAYATTRIBEXTPROC>(proc, "eglQueryDisplayAttribEXT");
            const auto query_device = resolve<PFNEGLQUERYDEVICESTRINGEXTPROC>(proc, "eglQueryDeviceStringEXT");
            const auto error = resolve<decltype(&::eglGetError)>(proc, "eglGetError");
            const char* client = query_string ? query_string(EGL_NO_DISPLAY, EGL_EXTENSIONS) : nullptr;
            if (!query_display || !query_device || !error ||
                !(has_extension(client, "EGL_EXT_device_query") || has_extension(client, "EGL_EXT_device_base")))
                return std::nullopt;
            std::optional<std::filesystem::path> node;
            EGLAttrib attribute = 0;
            if (query_display(display, EGL_DEVICE_EXT, &attribute) && attribute) {
                auto* device = reinterpret_cast<EGLDeviceEXT>(attribute);
                const char* extensions = query_device(device, EGL_EXTENSIONS);
                const char* render = has_extension(extensions, "EGL_EXT_device_drm_render_node")
                                         ? query_device(device, EGL_DRM_RENDER_NODE_FILE_EXT)
                                         : nullptr;
                const char* card = has_extension(extensions, "EGL_EXT_device_drm")
                                       ? query_device(device, EGL_DRM_DEVICE_FILE_EXT)
                                       : nullptr;
                if (render)
                    node = render;
                else if (card)
                    node = detail::render_node_of_device(detail::device_number(card));
            }
            error();
            return node;
        }

        std::optional<std::filesystem::path> nvidia_render_node() {
#if defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC
            const auto driver = detail::load_cuda_driver();
            unsigned count = 0;
            CUdevice device{};
            std::array<char, 32> bus{};
            if (!driver || !driver->cu->cuDeviceGetPCIBusId ||
                driver->cu->cuGLGetDevices(&count, &device, 1, CU_GL_DEVICE_LIST_ALL) != CUDA_SUCCESS || count == 0 ||
                driver->cu->cuDeviceGetPCIBusId(bus.data(), static_cast<int>(bus.size()), device) != CUDA_SUCCESS)
                return std::nullopt;
            return detail::render_node_of_pci(bus.data());
#else
            return std::nullopt;
#endif
        }

        std::optional<std::filesystem::path> glx_render_node(GlProc proc) {
            const auto string = resolve<decltype(&::glGetString)>(proc, "glGetString");
            const auto* vendor = string ? reinterpret_cast<const char*>(string(GL_VENDOR)) : nullptr;
            const auto* version = string ? reinterpret_cast<const char*>(string(GL_VERSION)) : nullptr;
            if (vendor && std::string_view(vendor).starts_with("NVIDIA"))
                return nvidia_render_node();
            if (!version || std::string_view(version).find("Mesa") == std::string_view::npos)
                return std::nullopt;
            const auto query = resolve<QueryRendererInteger>(proc, "glXQueryCurrentRendererIntegerMESA");
            unsigned vendor_id = 0;
            unsigned device_id = 0;
            if (!query || !query(kGlxRendererVendorId, &vendor_id) || !query(kGlxRendererDeviceId, &device_id))
                return std::nullopt;
            return detail::render_node_of_ids(vendor_id, device_id);
        }
    } // namespace

    struct GpuFrameReader::Impl {
        Impl() = default;
        ~Impl();
        Impl(const Impl&) = delete;
        Impl& operator=(const Impl&) = delete;

        [[nodiscard]] std::optional<size_t> read(const GpuVideoFrameView& view);
        void end(size_t index);

        GlFunctions gl;
        void* display = nullptr;
        EglFunctions egl;
        DmaBufImport import = DmaBufImport::Disabled;
#if defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC
        std::shared_ptr<const detail::CudaDriver> cuda;
        CudaInterop interop = CudaInterop::Unchecked;
        std::vector<CUdevice> cuda_devices;
#endif
        std::vector<Pair> pairs;
        uint64_t serial = 0;
        bool reported = false;

    private:
        void reclaim();
        void release(Pair& pair);
        void reset(Pair& pair);
        size_t begin(size_t index, std::shared_ptr<const GpuFrame> lease);
        [[nodiscard]] std::optional<size_t> share(const GpuFrame* frame);
        [[nodiscard]] std::optional<size_t> spare();
        [[maybe_unused]] void generate(Pair& pair, PairKind kind, int width, int height);
        [[nodiscard]] std::optional<size_t> read_dma_buf(const GpuVideoFrameView& view);
        [[nodiscard]] bool import_image(GLuint texture, const std::vector<int32_t>& attributes);
        [[nodiscard]] std::optional<size_t> read_cuda(const GpuVideoFrameView& view);
#if defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC
        [[nodiscard]] std::optional<size_t> cuda_pair(const detail::CudaFrame& frame, int width, int height);
        [[nodiscard]] bool register_cuda(Pair& pair, CUdevice device);
        [[nodiscard]] bool copy_cuda(const Pair& pair, const detail::CudaFrame& frame);
        [[nodiscard]] bool cuda_ready();
        [[nodiscard]] CudaInterop check_cuda();
#endif
        void report(std::string_view problem);
    };

    namespace {
        class GlRead final : public GpuFrameRead {
        public:
            GlRead(std::shared_ptr<GpuFrameReader::Impl> reader, size_t pair);
            ~GlRead() override;
            GlRead(const GlRead&) = delete;
            GlRead& operator=(const GlRead&) = delete;

            [[nodiscard]] PlaneTextures textures() const override;

        private:
            const std::shared_ptr<GpuFrameReader::Impl> reader_;
            const size_t pair_;
        };

        GlRead::GlRead(std::shared_ptr<GpuFrameReader::Impl> reader, size_t pair)
            : reader_(std::move(reader))
            , pair_(pair) {}

        GlRead::~GlRead() { reader_->end(pair_); }

        PlaneTextures GlRead::textures() const {
            const auto& textures = reader_->pairs[pair_].textures;
            return {textures[0], textures[1]};
        }
    } // namespace

    GpuFrameReader::Impl::~Impl() {
        gl.finish();
        for (auto& pair : pairs) {
            if (pair.fence)
                gl.delete_sync(pair.fence);
            pair.fence = nullptr;
            pair.lease.reset();
            reset(pair);
        }
        clear_errors(gl);
    }

    std::optional<size_t> GpuFrameReader::Impl::read(const GpuVideoFrameView& view) {
        if (!view.frame)
            return std::nullopt;
        reclaim();
        if (const auto shared = share(view.frame.get()))
            return shared;
        const auto backend = view.frame->backend();
        switch (backend) {
            case GpuFrameBackend::Vaapi:
                return read_dma_buf(view);
            case GpuFrameBackend::Cuda:
                return read_cuda(view);
            case GpuFrameBackend::ReadBackOnly:
            case GpuFrameBackend::D3d11:
            case GpuFrameBackend::VideoToolbox:
                return std::nullopt;
        }
        HWVIDEO_LOG_ERROR() << "GL frame reader: no frame backend " << static_cast<int>(backend);
        return std::nullopt;
    }

    void GpuFrameReader::Impl::end(size_t index) {
        auto& pair = pairs[index];
        if (--pair.reads > 0)
            return;
        pair.fence = gl.fence(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        gl.flush();
        if (pair.fence) {
            pair.state = PairState::Releasing;
            return;
        }
        gl.finish();
        release(pair);
    }

    void GpuFrameReader::Impl::reclaim() {
        for (auto& pair : pairs) {
            if (pair.state != PairState::Releasing || gl.wait(pair.fence, 0, 0) == GL_TIMEOUT_EXPIRED)
                continue;
            gl.delete_sync(pair.fence);
            pair.fence = nullptr;
            release(pair);
        }
    }

    void GpuFrameReader::Impl::release(Pair& pair) {
        pair.state = PairState::Free;
        pair.lease.reset();
    }

    void GpuFrameReader::Impl::reset(Pair& pair) {
#if defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC
        if (pair.context) {
            {
                detail::CudaContextScope scope(*cuda->cu, pair.context);
                if (scope.pushed()) {
                    for (auto* resource : pair.resources) {
                        if (resource)
                            cuda->cu->cuGraphicsUnregisterResource(resource);
                    }
                }
            }
            cuda->cu->cuDevicePrimaryCtxRelease(pair.device);
        }
#endif
        if (pair.textures[0])
            gl.delete_textures(static_cast<GLsizei>(pair.textures.size()), pair.textures.data());
        const auto used = pair.used;
        pair = Pair{};
        pair.used = used;
    }

    size_t GpuFrameReader::Impl::begin(size_t index, std::shared_ptr<const GpuFrame> lease) {
        auto& pair = pairs[index];
        if (pair.fence)
            gl.delete_sync(pair.fence);
        pair.fence = nullptr;
        pair.state = PairState::Reading;
        pair.lease = std::move(lease);
        pair.used = ++serial;
        ++pair.reads;
        return index;
    }

    std::optional<size_t> GpuFrameReader::Impl::share(const GpuFrame* frame) {
        for (size_t index = 0; index < pairs.size(); ++index) {
            if (pairs[index].state != PairState::Free && pairs[index].lease.get() == frame)
                return begin(index, pairs[index].lease);
        }
        return std::nullopt;
    }

    std::optional<size_t> GpuFrameReader::Impl::spare() {
        if (pairs.size() < kGpuReadTextures) {
            pairs.emplace_back();
            return pairs.size() - 1;
        }
        std::optional<size_t> oldest;
        for (size_t index = 0; index < pairs.size(); ++index) {
            if (pairs[index].state == PairState::Free && (!oldest || pairs[index].used < pairs[*oldest].used))
                oldest = index;
        }
        if (!oldest)
            report("all texture pairs are in use");
        else
            reset(pairs[*oldest]);
        return oldest;
    }

    void GpuFrameReader::Impl::generate(Pair& pair, PairKind kind, int width, int height) {
        pair.kind = kind;
        pair.width = width;
        pair.height = height;
        gl.gen_textures(static_cast<GLsizei>(pair.textures.size()), pair.textures.data());
        for (const GLuint texture : pair.textures) {
            gl.bind_texture(GL_TEXTURE_2D, texture);
            gl.parameter(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            gl.parameter(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            gl.parameter(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            gl.parameter(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        }
        gl.bind_texture(GL_TEXTURE_2D, 0);
    }

    std::optional<size_t> GpuFrameReader::Impl::read_dma_buf(const GpuVideoFrameView& view) {
#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
        if (import != DmaBufImport::Available)
            return std::nullopt;
        if (view.frame->backend_token() != detail::VaapiFrame::type_token())
            return std::nullopt;
        const auto* frame = static_cast<const detail::VaapiFrame*>(view.frame.get());
        const auto* descriptor = frame->descriptor();
        if (!descriptor)
            return std::nullopt;
        const int width = view.texture_width();
        const int height = view.texture_height();
        if (width < 2 || height < 2)
            return std::nullopt;
        const auto& identity = frame->identity();
        for (size_t index = 0; identity[0] && index < pairs.size(); ++index) {
            const auto& pair = pairs[index];
            if (pair.kind == PairKind::DmaBuf && pair.state == PairState::Free && pair.identity == identity &&
                pair.width == width && pair.height == height)
                return begin(index, view.frame);
        }
        const auto luma = detail::dma_buf_image_attributes(*descriptor, 0, width, height);
        const auto chroma = detail::dma_buf_image_attributes(*descriptor, 1, width, height);
        if (luma.empty() || chroma.empty()) {
            report("unsupported VA-API DMA-BUF layout");
            return std::nullopt;
        }
        const auto index = spare();
        if (!index)
            return std::nullopt;
        auto& pair = pairs[*index];
        generate(pair, PairKind::DmaBuf, width, height);
        clear_errors(gl);
        if (!import_image(pair.textures[0], luma) || !import_image(pair.textures[1], chroma)) {
            reset(pair);
            return std::nullopt;
        }
        pair.identity = identity;
        return begin(*index, view.frame);
#else
        (void) view;
        return std::nullopt;
#endif
    }

    bool GpuFrameReader::Impl::import_image(GLuint texture, const std::vector<int32_t>& attributes) {
        auto* image = egl.create_image(display, EGL_NO_CONTEXT, EGL_LINUX_DMA_BUF_EXT, nullptr, attributes.data());
        if (image == EGL_NO_IMAGE_KHR) {
            const EGLint error = egl.error();
            if (error == EGL_BAD_MATCH)
                import = DmaBufImport::Disabled;
            std::array<char, 64> problem{};
            std::snprintf(problem.data(), problem.size(), "EGL DMA-BUF import failed: 0x%x", error);
            report(problem.data());
            return false;
        }
        gl.bind_texture(GL_TEXTURE_2D, texture);
        egl.target_texture(GL_TEXTURE_2D, image);
        gl.bind_texture(GL_TEXTURE_2D, 0);
        egl.destroy_image(display, image);
        if (const GLenum error = clear_errors(gl); error != GL_NO_ERROR) {
            std::array<char, 64> problem{};
            std::snprintf(problem.data(), problem.size(), "EGL image binding failed: 0x%x", error);
            report(problem.data());
            return false;
        }
        return true;
    }

    std::optional<size_t> GpuFrameReader::Impl::read_cuda(const GpuVideoFrameView& view) {
#if defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC
        if (!cuda_ready())
            return std::nullopt;
        if (view.frame->backend_token() != detail::CudaFrame::type_token())
            return std::nullopt;
        const auto* frame = static_cast<const detail::CudaFrame*>(view.frame.get());
        const int width = view.texture_width();
        const int height = view.texture_height();
        if (width < 2 || height < 2 || !frame->context())
            return std::nullopt;
        std::optional<size_t> index;
        {
            detail::CudaContextScope scope(*cuda->cu, frame->context());
            if (!scope.pushed())
                return std::nullopt;
            index = cuda_pair(*frame, width, height);
        }
        if (!index)
            return std::nullopt;
        return begin(*index, view.frame);
#else
        (void) view;
        return std::nullopt;
#endif
    }

#if defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC
    std::optional<size_t> GpuFrameReader::Impl::cuda_pair(const detail::CudaFrame& frame, int width, int height) {
        CUdevice device{};
        if (cuda->cu->cuCtxGetDevice(&device) != CUDA_SUCCESS ||
            std::ranges::find(cuda_devices, device) == cuda_devices.end())
            return std::nullopt;
        std::optional<size_t> index;
        for (size_t candidate = 0; !index && candidate < pairs.size(); ++candidate) {
            const auto& pair = pairs[candidate];
            if (pair.kind == PairKind::Cuda && pair.state == PairState::Free && pair.context == frame.context() &&
                pair.width == width && pair.height == height)
                index = candidate;
        }
        if (!index) {
            index = spare();
            if (!index)
                return std::nullopt;
            generate(pairs[*index], PairKind::Cuda, width, height);
            if (!register_cuda(pairs[*index], device)) {
                reset(pairs[*index]);
                report("CUDA-GL registration failed");
                return std::nullopt;
            }
        }
        if (!copy_cuda(pairs[*index], frame)) {
            report("CUDA-GL copy failed");
            return std::nullopt;
        }
        return index;
    }

    bool GpuFrameReader::Impl::register_cuda(Pair& pair, CUdevice device) {
        clear_errors(gl);
        const std::array<std::array<GLenum, 2>, 2> formats{{{GL_R8, GL_RED}, {GL_RG8, GL_RG}}};
        for (size_t plane = 0; plane < formats.size(); ++plane) {
            gl.bind_texture(GL_TEXTURE_2D, pair.textures[plane]);
            gl.image(GL_TEXTURE_2D,
                     0,
                     static_cast<GLint>(formats[plane][0]),
                     plane == 0 ? pair.width : pair.width / 2,
                     plane == 0 ? pair.height : pair.height / 2,
                     0,
                     formats[plane][1],
                     GL_UNSIGNED_BYTE,
                     nullptr);
        }
        gl.bind_texture(GL_TEXTURE_2D, 0);
        if (clear_errors(gl) != GL_NO_ERROR)
            return false;
        CUcontext context = nullptr;
        if (!detail::retain_primary_context(*cuda->cu, device, context))
            return false;
        pair.context = context;
        pair.device = device;
        for (size_t plane = 0; plane < pair.textures.size(); ++plane) {
            if (cuda->cu->cuGraphicsGLRegisterImage(&pair.resources[plane],
                                                    pair.textures[plane],
                                                    GL_TEXTURE_2D,
                                                    CU_GRAPHICS_REGISTER_FLAGS_WRITE_DISCARD) != CUDA_SUCCESS)
                return false;
        }
        return true;
    }

    bool GpuFrameReader::Impl::copy_cuda(const Pair& pair, const detail::CudaFrame& frame) {
        auto resources = pair.resources;
        if (cuda->cu->cuGraphicsMapResources(static_cast<unsigned>(resources.size()), resources.data(), nullptr) !=
            CUDA_SUCCESS)
            return false;
        bool copied = true;
        const auto& planes = frame.planes();
        for (size_t plane = 0; plane < resources.size() && copied; ++plane) {
            CUarray array = nullptr;
            CUDA_MEMCPY2D copy{};
            copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
            copy.srcDevice = planes[plane].data;
            copy.srcPitch = planes[plane].pitch;
            copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
            copy.WidthInBytes = static_cast<size_t>(pair.width);
            copy.Height = static_cast<size_t>(plane == 0 ? pair.height : pair.height / 2);
            copied = cuda->cu->cuGraphicsSubResourceGetMappedArray(&array, resources[plane], 0, 0) == CUDA_SUCCESS;
            copy.dstArray = array;
            copied = copied && cuda->cu->cuMemcpy2DAsync(&copy, nullptr) == CUDA_SUCCESS;
        }
        const bool unmapped =
            cuda->cu->cuGraphicsUnmapResources(static_cast<unsigned>(resources.size()), resources.data(), nullptr) ==
            CUDA_SUCCESS;
        return copied && unmapped;
    }

    bool GpuFrameReader::Impl::cuda_ready() {
        switch (interop) {
            case CudaInterop::Available:
                return true;
            case CudaInterop::Unavailable:
                return false;
            case CudaInterop::Unchecked:
                interop = check_cuda();
                return interop == CudaInterop::Available;
        }
        HWVIDEO_LOG_ERROR() << "GL frame reader: no CUDA interop state " << static_cast<int>(interop);
        return false;
    }

    CudaInterop GpuFrameReader::Impl::check_cuda() {
        cuda = detail::load_cuda_driver();
        std::array<CUdevice, 8> devices{};
        unsigned count = 0;
        const bool listed = cuda && cuda->cu->cuGLGetDevices(&count,
                                                             devices.data(),
                                                             static_cast<unsigned>(devices.size()),
                                                             CU_GL_DEVICE_LIST_ALL) == CUDA_SUCCESS;
        cuda_devices.assign(devices.begin(), devices.begin() + (listed ? std::min<size_t>(count, devices.size()) : 0));
        if (!cuda_devices.empty())
            return CudaInterop::Available;
        HWVIDEO_LOG_INFO() << "GL frame reader: no CUDA-GL interop with this renderer; NVDEC frames are read back";
        return CudaInterop::Unavailable;
    }
#endif

    void GpuFrameReader::Impl::report(std::string_view problem) {
        if (reported)
            return;
        reported = true;
        HWVIDEO_LOG_WARNING() << "GL frame reader: " << problem << "; frames are read back";
    }

    GpuFrameReader::GpuFrameReader(std::shared_ptr<Impl> impl)
        : impl_(std::move(impl)) {}

    GpuFrameReader::~GpuFrameReader() = default;

    std::unique_ptr<GpuFrameReader> GpuFrameReader::create(void* egl_display, GlProc gl_proc) {
        GlFunctions gl;
        if (!gl_proc || !load(gl, gl_proc))
            return nullptr;
        const auto* version = reinterpret_cast<const char*>(gl.string(GL_VERSION));
        const auto* extensions = reinterpret_cast<const char*>(gl.string(GL_EXTENSIONS));
        clear_errors(gl);
        if (!has_fences(version, extensions)) {
            HWVIDEO_LOG_INFO() << "GL frame reader unavailable: no GL sync objects in "
                               << (version ? version : "no context");
            return nullptr;
        }
        auto impl = std::make_shared<Impl>();
        impl->gl = gl;
        impl->display = egl_display;
        if (egl_display && load(impl->egl, egl_display, gl_proc, extensions))
            impl->import = DmaBufImport::Available;
        HWVIDEO_LOG_INFO() << "GL frame reader on " << version << ": DMA-BUF import "
                           << (impl->import == DmaBufImport::Available ? "on" : "off");
        return std::make_unique<GpuFrameReader>(std::move(impl));
    }

    std::unique_ptr<GpuFrameRead> GpuFrameReader::read(const GpuVideoFrameView& frame) {
        const auto pair = impl_->read(frame);
        if (!pair)
            return nullptr;
        return std::make_unique<GlRead>(impl_, *pair);
    }

    int64_t gl_render_adapter(void* egl_display, GpuFrameReader::GlProc gl_proc) {
        if (!gl_proc)
            return 0;
        auto node = egl_display ? egl_render_node(egl_display, gl_proc) : std::nullopt;
        if (!node)
            node = glx_render_node(gl_proc);
        HWVIDEO_LOG_INFO() << "GL render node: " << (node ? node->string() : "none");
        return node ? detail::device_number(*node) : 0;
    }

} // namespace hwvideo

#else

namespace hwvideo {
#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
    namespace detail {
        void append_dma_buf_plane(std::vector<int32_t>&, size_t, int, uint32_t, uint32_t, uint64_t) {}
        std::vector<int32_t> dma_buf_image_attributes(const AVDRMFrameDescriptor&, int, int, int) { return {}; }
    } // namespace detail
#endif
    struct GpuFrameReader::Impl {};
    GpuFrameReader::GpuFrameReader(std::shared_ptr<Impl> impl)
        : impl_(std::move(impl)) {}
    GpuFrameReader::~GpuFrameReader() = default;
    std::unique_ptr<GpuFrameReader> GpuFrameReader::create(void*, GlProc) { return nullptr; }
    std::unique_ptr<GpuFrameRead> GpuFrameReader::read(const GpuVideoFrameView&) { return nullptr; }
    int64_t gl_render_adapter(void*, GpuFrameReader::GlProc) { return 0; }
} // namespace hwvideo

#endif
