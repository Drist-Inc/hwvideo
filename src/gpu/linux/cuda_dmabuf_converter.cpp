#include "media/video/gpu/linux/cuda_dmabuf_converter.hpp"

#include "media/media_config.hpp"
#include "media/video/gpu/linux/cuda_frames.hpp"
#include "media/video/gpu/linux/ffmpeg_frames.hpp"

#include "api/make_ref_counted.h"

#define EGL_NO_X11
#define MESA_EGL_NO_X11_HEADERS
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>
#include <GL/glext.h>
#include <drm_fourcc.h>
#include <gbm.h>

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace driscord::media::detail {
    namespace {
        using ImageTargetTexture = void (*)(GLenum target, void* image);

        constexpr GLenum kTextureExternal = 0x8D65;
        constexpr int kMaxTaps = 4;
        constexpr size_t kMaxImports = 32;
        constexpr uint64_t kImportIdleFrames = 120;

        constexpr const char* kVertexShader = R"(#version 330 core
void main() {
    vec2 corner = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}
)";

        constexpr const char* kSampler2d = "#version 330 core\nuniform sampler2D source;\n";
        constexpr const char* kSamplerExternal =
            "#version 330 core\n#extension GL_OES_EGL_image_external : require\nuniform samplerExternalOES source;\n";

        constexpr const char* kFragmentShader = R"(uniform vec2 origin;
uniform vec2 extent;
uniform vec2 inverse_size;
uniform ivec2 taps;
uniform int plane;
out vec4 color;
void main() {
    vec2 start = origin + floor(gl_FragCoord.xy) * extent;
    vec2 stride = extent / vec2(taps);
    vec3 sum = vec3(0.0);
    for (int y = 0; y < taps.y; ++y)
        for (int x = 0; x < taps.x; ++x)
            sum += texture(source, (start + (vec2(x, y) + 0.5) * stride) * inverse_size).rgb;
    vec3 rgb = sum / float(taps.x * taps.y);
    if (plane == 0)
        color = vec4(0.0625 + dot(rgb, vec3(0.1826, 0.6142, 0.0620)), 0.0, 0.0, 1.0);
    else if (plane == 1)
        color = vec4(0.5 + dot(rgb, vec3(-0.1006, -0.3386, 0.4392)),
                     0.5 + dot(rgb, vec3(0.4392, -0.3989, -0.0403)),
                     0.0,
                     1.0);
    else
        color = vec4(rgb, 1.0);
}
)";

        struct Functions {
            PFNEGLGETPLATFORMDISPLAYEXTPROC platform_display = nullptr;
            decltype(&::eglInitialize) initialize = nullptr;
            decltype(&::eglTerminate) terminate = nullptr;
            decltype(&::eglQueryString) query_string = nullptr;
            decltype(&::eglBindAPI) bind_api = nullptr;
            decltype(&::eglCreateContext) create_context = nullptr;
            decltype(&::eglDestroyContext) destroy_context = nullptr;
            decltype(&::eglMakeCurrent) make_current = nullptr;
            decltype(&::eglGetError) egl_error = nullptr;
            PFNEGLCREATEIMAGEKHRPROC create_image = nullptr;
            PFNEGLDESTROYIMAGEKHRPROC destroy_image = nullptr;
            PFNEGLQUERYDMABUFMODIFIERSEXTPROC query_modifiers = nullptr;
            ImageTargetTexture target_texture = nullptr;
            decltype(&::glGetError) error = nullptr;
            decltype(&::glGetIntegerv) integer = nullptr;
            PFNGLGETSTRINGIPROC string_at = nullptr;
            decltype(&::glGenTextures) gen_textures = nullptr;
            decltype(&::glDeleteTextures) delete_textures = nullptr;
            decltype(&::glBindTexture) bind_texture = nullptr;
            decltype(&::glTexParameteri) parameter = nullptr;
            decltype(&::glTexImage2D) image = nullptr;
            decltype(&::glViewport) viewport = nullptr;
            decltype(&::glReadPixels) read_pixels = nullptr;
            decltype(&::glDrawArrays) draw = nullptr;
            decltype(&::glFinish) finish = nullptr;
            PFNGLGENFRAMEBUFFERSPROC gen_framebuffers = nullptr;
            PFNGLDELETEFRAMEBUFFERSPROC delete_framebuffers = nullptr;
            PFNGLBINDFRAMEBUFFERPROC bind_framebuffer = nullptr;
            PFNGLFRAMEBUFFERTEXTURE2DPROC framebuffer_texture = nullptr;
            PFNGLCHECKFRAMEBUFFERSTATUSPROC framebuffer_status = nullptr;
            PFNGLGENVERTEXARRAYSPROC gen_vertex_arrays = nullptr;
            PFNGLBINDVERTEXARRAYPROC bind_vertex_array = nullptr;
            PFNGLCREATESHADERPROC create_shader = nullptr;
            PFNGLSHADERSOURCEPROC shader_source = nullptr;
            PFNGLCOMPILESHADERPROC compile_shader = nullptr;
            PFNGLGETSHADERIVPROC shader_parameter = nullptr;
            PFNGLGETSHADERINFOLOGPROC shader_log = nullptr;
            PFNGLDELETESHADERPROC delete_shader = nullptr;
            PFNGLCREATEPROGRAMPROC create_program = nullptr;
            PFNGLATTACHSHADERPROC attach_shader = nullptr;
            PFNGLLINKPROGRAMPROC link_program = nullptr;
            PFNGLGETPROGRAMIVPROC program_parameter = nullptr;
            PFNGLUSEPROGRAMPROC use_program = nullptr;
            PFNGLGETUNIFORMLOCATIONPROC uniform_location = nullptr;
            PFNGLUNIFORM1IPROC uniform_int = nullptr;
            PFNGLUNIFORM2IPROC uniform_ints = nullptr;
            PFNGLUNIFORM2FPROC uniform_floats = nullptr;
        };

        std::optional<Functions> load_functions() {
            void* library = dlopen("libEGL.so.1", RTLD_NOW | RTLD_LOCAL);
            const auto get = library
                                 ? reinterpret_cast<decltype(&::eglGetProcAddress)>(dlsym(library, "eglGetProcAddress"))
                                 : nullptr;
            if (!get) {
                if (library)
                    dlclose(library);
                return std::nullopt;
            }
            const auto load = [&]<class T>(T& target, const char* name) {
                target = reinterpret_cast<T>(get(name));
                if (!target)
                    target = reinterpret_cast<T>(dlsym(library, name));
                return target != nullptr;
            };
            Functions f;
            const bool loaded =
                load(f.platform_display, "eglGetPlatformDisplayEXT") && load(f.initialize, "eglInitialize") &&
                load(f.terminate, "eglTerminate") && load(f.query_string, "eglQueryString") &&
                load(f.bind_api, "eglBindAPI") && load(f.create_context, "eglCreateContext") &&
                load(f.destroy_context, "eglDestroyContext") && load(f.make_current, "eglMakeCurrent") &&
                load(f.egl_error, "eglGetError") && load(f.create_image, "eglCreateImageKHR") &&
                load(f.destroy_image, "eglDestroyImageKHR") && load(f.query_modifiers, "eglQueryDmaBufModifiersEXT") &&
                load(f.target_texture, "glEGLImageTargetTexture2DOES") && load(f.error, "glGetError") &&
                load(f.integer, "glGetIntegerv") && load(f.string_at, "glGetStringi") &&
                load(f.gen_textures, "glGenTextures") && load(f.delete_textures, "glDeleteTextures") &&
                load(f.bind_texture, "glBindTexture") && load(f.parameter, "glTexParameteri") &&
                load(f.image, "glTexImage2D") && load(f.viewport, "glViewport") && load(f.draw, "glDrawArrays") &&
                load(f.read_pixels, "glReadPixels") && load(f.finish, "glFinish") &&
                load(f.gen_framebuffers, "glGenFramebuffers") && load(f.delete_framebuffers, "glDeleteFramebuffers") &&
                load(f.bind_framebuffer, "glBindFramebuffer") &&
                load(f.framebuffer_texture, "glFramebufferTexture2D") &&
                load(f.framebuffer_status, "glCheckFramebufferStatus") &&
                load(f.gen_vertex_arrays, "glGenVertexArrays") && load(f.bind_vertex_array, "glBindVertexArray") &&
                load(f.create_shader, "glCreateShader") && load(f.shader_source, "glShaderSource") &&
                load(f.compile_shader, "glCompileShader") && load(f.shader_parameter, "glGetShaderiv") &&
                load(f.shader_log, "glGetShaderInfoLog") && load(f.delete_shader, "glDeleteShader") &&
                load(f.create_program, "glCreateProgram") && load(f.attach_shader, "glAttachShader") &&
                load(f.link_program, "glLinkProgram") && load(f.program_parameter, "glGetProgramiv") &&
                load(f.use_program, "glUseProgram") && load(f.uniform_location, "glGetUniformLocation") &&
                load(f.uniform_int, "glUniform1i") && load(f.uniform_ints, "glUniform2i") &&
                load(f.uniform_floats, "glUniform2f");
            if (!loaded) {
                dlclose(library);
                return std::nullopt;
            }

            // The cached function pointers require libEGL to stay loaded for the process lifetime.
            return f;
        }

        const Functions* functions() {
            static const std::optional<Functions> loaded = load_functions();
            return loaded ? &*loaded : nullptr;
        }

        std::string hex(const char* what, int value) {
            std::array<char, 96> text{};
            std::snprintf(text.data(), text.size(), "%s: 0x%x", what, static_cast<unsigned>(value));
            return text.data();
        }

        struct NodeDisplay {
            NodeDisplay(const Functions& functions, int fd, gbm_device* device, EGLDisplay display)
                : functions(functions)
                , fd(fd)
                , device(device)
                , display(display) {}

            ~NodeDisplay() {
                functions.terminate(display);
                gbm_device_destroy(device);
                close(fd);
            }

            const Functions& functions;
            int fd;
            gbm_device* device;
            EGLDisplay display;
        };

        std::expected<EGLDisplay, std::string> node_display(const Functions& f, const std::filesystem::path& node) {
            static std::mutex mutex;
            static std::map<std::filesystem::path, std::unique_ptr<NodeDisplay>> displays;
            std::scoped_lock lock(mutex);
            if (const auto found = displays.find(node); found != displays.end())
                return found->second->display;
            const int fd = open(node.c_str(), O_RDWR | O_CLOEXEC);
            if (fd < 0)
                return std::unexpected("cannot open " + node.string());
            gbm_device* device = gbm_create_device(fd);
            EGLDisplay display = device ? f.platform_display(EGL_PLATFORM_GBM_KHR, device, nullptr) : EGL_NO_DISPLAY;
            EGLint major = 0;
            EGLint minor = 0;
            if (display == EGL_NO_DISPLAY || !f.initialize(display, &major, &minor)) {
                if (display != EGL_NO_DISPLAY)
                    f.terminate(display);
                if (device)
                    gbm_device_destroy(device);
                close(fd);
                return std::unexpected("no GBM EGL display on " + node.string());
            }
            displays.emplace(node, std::make_unique<NodeDisplay>(f, fd, device, display));
            return display;
        }

        int taps(float extent) { return std::clamp(static_cast<int>(std::ceil(extent / 2.0f)), 1, kMaxTaps); }

        struct Program {
            GLuint id = 0;
            GLint origin = -1;
            GLint extent = -1;
            GLint inverse_size = -1;
            GLint taps = -1;
            GLint plane = -1;
        };

        struct ImportKey {
            std::array<ino_t, 4> inodes{};
            std::array<uint32_t, 4> offsets{};
            std::array<uint32_t, 4> strides{};
            uint32_t format = 0;
            uint64_t modifier = 0;
            int width = 0;
            int height = 0;

            bool operator==(const ImportKey&) const = default;
            [[nodiscard]] bool same_layout(const ImportKey& other) const {
                return format == other.format && modifier == other.modifier && width == other.width &&
                       height == other.height;
            }
        };

        struct Import {
            ImportKey key;
            EGLImageKHR image = EGL_NO_IMAGE_KHR;
            GLuint texture = 0;
            GLenum kind = GL_TEXTURE_2D;
            uint64_t used = 0;
        };

        std::optional<ImportKey> import_key(const webrtc::SharedScreenCastStream::DmaBufFrame& frame) {
            ImportKey key{
                .format = frame.drm_format,
                .modifier = frame.modifier,
                .width = frame.buffer_size.width(),
                .height = frame.buffer_size.height(),
            };
            for (size_t index = 0; index < frame.planes.size(); ++index) {
                struct stat status{};
                if (fstat(frame.planes[index].fd, &status) != 0)
                    return std::nullopt;
                key.inodes[index] = status.st_ino;
                key.offsets[index] = frame.planes[index].offset;
                key.strides[index] = frame.planes[index].stride;
            }
            return key;
        }

        class CudaDmaBufConverter final : public DmaBufConverter {
        public:
            CudaDmaBufConverter(const Functions& f,
                                std::shared_ptr<const CudaDriver> driver,
                                int ordinal,
                                EGLDisplay display);
            ~CudaDmaBufConverter() override;
            CudaDmaBufConverter(const CudaDmaBufConverter&) = delete;
            CudaDmaBufConverter& operator=(const CudaDmaBufConverter&) = delete;

            [[nodiscard]] std::expected<void, std::string> initialize();
            [[nodiscard]] std::expected<webrtc::scoped_refptr<webrtc::VideoFrameBuffer>, std::string>
            convert(const webrtc::SharedScreenCastStream::DmaBufFrame& frame,
                    FrameSize target,
                    BgraVideoFrameView* thumbnail) override;

        private:
            [[nodiscard]] bool make_current();
            void release_current();
            [[nodiscard]] std::expected<void, std::string> initialize_current();
            [[nodiscard]] bool gl_extension(std::string_view name) const;
            [[nodiscard]] std::expected<GLuint, std::string> compile(GLenum type, std::span<const GLchar* const> parts);
            [[nodiscard]] std::expected<Program, std::string> link(const char* sampler);
            [[nodiscard]] std::expected<void, std::string>
            convert_current(const webrtc::SharedScreenCastStream::DmaBufFrame& frame,
                            const webrtc::DesktopRect& content,
                            FrameSize target,
                            const CudaNv12Slot& slot,
                            BgraVideoFrameView* thumbnail);
            [[nodiscard]] std::expected<void, std::string> prepare(FrameSize target);
            void release_scratch();
            [[nodiscard]] std::expected<const Import*, std::string>
            acquire_import(const webrtc::SharedScreenCastStream::DmaBufFrame& frame);
            void release_import(const Import& entry);
            void release_idle_imports();
            void release_imports();
            [[nodiscard]] GLenum source_target(uint32_t format, uint64_t modifier);
            [[nodiscard]] std::expected<void, std::string> render(const Import& source,
                                                                  const webrtc::DesktopSize& buffer,
                                                                  const webrtc::DesktopRect& content,
                                                                  FrameSize target,
                                                                  BgraVideoFrameView* thumbnail);
            [[nodiscard]] std::expected<void, std::string> copy(const CudaNv12Slot& slot, FrameSize target);

            const Functions& f_;
            const std::shared_ptr<const CudaDriver> driver_;
            const int ordinal_;
            const EGLDisplay display_;
            EGLContext context_ = EGL_NO_CONTEXT;
            CUdevice device_ = 0;
            CUcontext cuda_context_ = nullptr;
            CUstream stream_ = nullptr;
            Program program_;
            Program external_program_;
            GLuint thumbnail_texture_ = 0;
            GLuint thumbnail_fbo_ = 0;
            std::array<std::shared_ptr<uint8_t[]>, 2> thumbnail_pixels_;
            std::array<GLuint, 2> planes_{};
            std::array<GLuint, 2> framebuffers_{};
            std::array<CUgraphicsResource, 2> resources_{};
            FrameSize scratch_size_;
            std::shared_ptr<CudaNv12Pool> pool_;
            std::vector<Import> imports_;
            uint64_t frame_ = 0;
            uint32_t sampled_format_ = 0;
            uint64_t sampled_modifier_ = DRM_FORMAT_MOD_INVALID;
            GLenum sampled_target_ = GL_TEXTURE_2D;
        };

        CudaDmaBufConverter::CudaDmaBufConverter(const Functions& f,
                                                 std::shared_ptr<const CudaDriver> driver,
                                                 int ordinal,
                                                 EGLDisplay display)
            : f_(f)
            , driver_(std::move(driver))
            , ordinal_(ordinal)
            , display_(display) {}

        CudaDmaBufConverter::~CudaDmaBufConverter() {
            const auto& cu = *driver_->cu;
            if (context_ != EGL_NO_CONTEXT) {
                if (make_current()) {
                    CudaContextScope scope(cu, cuda_context_);
                    if (scope.pushed())
                        release_scratch();
                    release_imports();
                    release_current();
                }
                f_.destroy_context(display_, context_);
            }
            pool_.reset();
            if (!cuda_context_)
                return;
            {
                CudaContextScope scope(cu, cuda_context_);
                if (scope.pushed() && stream_)
                    cu.cuStreamDestroy(stream_);
            }
            cu.cuDevicePrimaryCtxRelease(device_);
        }

        bool CudaDmaBufConverter::make_current() {
            return f_.bind_api(EGL_OPENGL_API) && f_.make_current(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, context_);
        }

        void CudaDmaBufConverter::release_current() {
            f_.make_current(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        }

        std::expected<void, std::string> CudaDmaBufConverter::initialize() {
            const char* extensions = f_.query_string(display_, EGL_EXTENSIONS);
            for (const char* name : {"EGL_KHR_surfaceless_context",
                                     "EGL_EXT_image_dma_buf_import",
                                     "EGL_EXT_image_dma_buf_import_modifiers"}) {
                if (!has_extension(extensions, name))
                    return std::unexpected(std::string("EGL lacks ") + name);
            }
            const auto& cu = *driver_->cu;
            CUcontext context = nullptr;
            if (cu.cuDeviceGet(&device_, ordinal_) != CUDA_SUCCESS)
                return std::unexpected("no CUDA device " + std::to_string(ordinal_));
            if (!retain_primary_context(cu, device_, context))
                return std::unexpected("CUDA primary context unavailable");
            cuda_context_ = context;
            if (!f_.bind_api(EGL_OPENGL_API))
                return std::unexpected("EGL has no desktop OpenGL");
            const std::array<EGLint, 7> attributes{EGL_CONTEXT_MAJOR_VERSION,
                                                   3,
                                                   EGL_CONTEXT_MINOR_VERSION,
                                                   3,
                                                   EGL_CONTEXT_OPENGL_PROFILE_MASK,
                                                   EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
                                                   EGL_NONE};
            context_ = f_.create_context(display_, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, attributes.data());
            if (context_ == EGL_NO_CONTEXT)
                return std::unexpected(hex("no OpenGL 3.3 core context", f_.egl_error()));
            if (!make_current())
                return std::unexpected(hex("cannot make the EGL context current", f_.egl_error()));
            auto initialized = initialize_current();
            release_current();
            return initialized;
        }

        std::expected<void, std::string> CudaDmaBufConverter::initialize_current() {
            if (!gl_extension("GL_OES_EGL_image"))
                return std::unexpected("GL lacks GL_OES_EGL_image");
            const auto& cu = *driver_->cu;
            std::array<CUdevice, 8> devices{};
            unsigned count = 0;
            if (cu.cuGLGetDevices(&count,
                                  devices.data(),
                                  static_cast<unsigned>(devices.size()),
                                  CU_GL_DEVICE_LIST_ALL) != CUDA_SUCCESS ||
                std::find(devices.begin(), devices.begin() + std::min<size_t>(count, devices.size()), device_) ==
                    devices.begin() + std::min<size_t>(count, devices.size()))
                return std::unexpected("the EGL device is not CUDA device " + std::to_string(ordinal_));
            CudaContextScope scope(cu, cuda_context_);
            if (!scope.pushed())
                return std::unexpected("CUDA primary context cannot be made current");
            if (cu.cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
                stream_ = nullptr;
                return std::unexpected("CUDA stream creation failed");
            }
            auto program = link(kSampler2d);
            if (!program)
                return std::unexpected(program.error());
            program_ = *program;
            if (gl_extension("GL_OES_EGL_image_external")) {
                if (auto external = link(kSamplerExternal))
                    external_program_ = *external;
            }
            GLuint vertex_array = 0;
            f_.gen_vertex_arrays(1, &vertex_array);
            f_.bind_vertex_array(vertex_array);
            if (const GLenum error = f_.error(); error != GL_NO_ERROR)
                return std::unexpected(hex("GL setup failed", static_cast<int>(error)));
            return {};
        }

        bool CudaDmaBufConverter::gl_extension(std::string_view name) const {
            GLint count = 0;
            f_.integer(GL_NUM_EXTENSIONS, &count);
            for (GLint index = 0; index < count; ++index) {
                const auto* extension = reinterpret_cast<const char*>(f_.string_at(GL_EXTENSIONS, index));
                if (extension && name == extension)
                    return true;
            }
            return false;
        }

        std::expected<GLuint, std::string> CudaDmaBufConverter::compile(GLenum type,
                                                                        std::span<const GLchar* const> parts) {
            const GLuint shader = f_.create_shader(type);
            f_.shader_source(shader, static_cast<GLsizei>(parts.size()), parts.data(), nullptr);
            f_.compile_shader(shader);
            GLint compiled = GL_FALSE;
            f_.shader_parameter(shader, GL_COMPILE_STATUS, &compiled);
            if (compiled == GL_TRUE)
                return shader;
            std::array<GLchar, 512> log{};
            f_.shader_log(shader, static_cast<GLsizei>(log.size()), nullptr, log.data());
            f_.delete_shader(shader);
            return std::unexpected(std::string("shader compilation failed: ") + log.data());
        }

        std::expected<Program, std::string> CudaDmaBufConverter::link(const char* sampler) {
            const std::array<const GLchar*, 1> vertex_parts{kVertexShader};
            const std::array<const GLchar*, 2> fragment_parts{sampler, kFragmentShader};
            auto vertex = compile(GL_VERTEX_SHADER, vertex_parts);
            if (!vertex)
                return std::unexpected(vertex.error());
            auto fragment = compile(GL_FRAGMENT_SHADER, fragment_parts);
            if (!fragment) {
                f_.delete_shader(*vertex);
                return std::unexpected(fragment.error());
            }
            Program program{
                .id = f_.create_program(),
            };
            f_.attach_shader(program.id, *vertex);
            f_.attach_shader(program.id, *fragment);
            f_.link_program(program.id);
            f_.delete_shader(*vertex);
            f_.delete_shader(*fragment);
            GLint linked = GL_FALSE;
            f_.program_parameter(program.id, GL_LINK_STATUS, &linked);
            if (linked != GL_TRUE)
                return std::unexpected("shader program link failed");
            program.origin = f_.uniform_location(program.id, "origin");
            program.extent = f_.uniform_location(program.id, "extent");
            program.inverse_size = f_.uniform_location(program.id, "inverse_size");
            program.taps = f_.uniform_location(program.id, "taps");
            program.plane = f_.uniform_location(program.id, "plane");
            f_.use_program(program.id);
            f_.uniform_int(f_.uniform_location(program.id, "source"), 0);
            return program;
        }

        std::expected<webrtc::scoped_refptr<webrtc::VideoFrameBuffer>, std::string>
        CudaDmaBufConverter::convert(const webrtc::SharedScreenCastStream::DmaBufFrame& frame,
                                     FrameSize target,
                                     BgraVideoFrameView* thumbnail) {
            auto content = frame.content;
            content.IntersectWith(webrtc::DesktopRect::MakeSize(frame.buffer_size));
            if (content.is_empty() || frame.planes.empty() || frame.planes.size() > 4 || target.width < 2 ||
                target.height < 2 || target.width % 2 || target.height % 2)
                return std::unexpected("invalid DMA-BUF frame");
            if (!pool_ || pool_->width() != target.width || pool_->height() != target.height) {
                pool_.reset();
                auto pool = CudaNv12Pool::create(driver_, ordinal_, target.width, target.height, kCaptureTextureSlots);
                if (!pool)
                    return std::unexpected(pool.error());
                pool_ = std::move(*pool);
            }
            auto slot = pool_->acquire();
            if (!slot)
                return webrtc::scoped_refptr<webrtc::VideoFrameBuffer>();
            if (!make_current())
                return std::unexpected(hex("cannot make the EGL context current", f_.egl_error()));
            auto converted = convert_current(frame, content, target, *slot, thumbnail);
            release_current();
            if (!converted)
                return std::unexpected(converted.error());
            return webrtc::make_ref_counted<CudaFrameBuffer>(
                pool_,
                std::move(slot),
                TextureView{{0, 0, target.width, target.height}, target.width, target.height});
        }

        std::expected<void, std::string>
        CudaDmaBufConverter::convert_current(const webrtc::SharedScreenCastStream::DmaBufFrame& frame,
                                             const webrtc::DesktopRect& content,
                                             FrameSize target,
                                             const CudaNv12Slot& slot,
                                             BgraVideoFrameView* thumbnail) {
            CudaContextScope scope(*driver_->cu, cuda_context_);
            if (!scope.pushed())
                return std::unexpected("CUDA primary context cannot be made current");
            if (auto prepared = prepare(target); !prepared)
                return prepared;
            const auto source = acquire_import(frame);
            if (!source)
                return std::unexpected(source.error());
            auto converted = render(**source, frame.buffer_size, content, target, thumbnail);
            if (converted)
                converted = copy(slot, target);
            if (!converted)
                f_.finish();
            f_.bind_texture((*source)->kind, 0);
            release_idle_imports();
            return converted;
        }

        std::expected<const Import*, std::string>
        CudaDmaBufConverter::acquire_import(const webrtc::SharedScreenCastStream::DmaBufFrame& frame) {
            ++frame_;
            const auto key = import_key(frame);
            if (!key)
                return std::unexpected("DMA-BUF fstat failed");
            for (auto& entry : imports_) {
                if (entry.key == *key) {
                    entry.used = frame_;
                    return &entry;
                }
            }
            std::erase_if(imports_, [this, &key](const Import& entry) {
                if (entry.key.same_layout(*key))
                    return false;
                release_import(entry);
                return true;
            });
            if (imports_.size() >= kMaxImports) {
                const auto oldest = std::ranges::min_element(imports_, {}, &Import::used);
                release_import(*oldest);
                imports_.erase(oldest);
            }
            std::vector<int32_t> attributes{EGL_WIDTH,
                                            frame.buffer_size.width(),
                                            EGL_HEIGHT,
                                            frame.buffer_size.height(),
                                            EGL_LINUX_DRM_FOURCC_EXT,
                                            static_cast<int32_t>(frame.drm_format)};
            for (size_t index = 0; index < frame.planes.size(); ++index) {
                const auto& plane = frame.planes[index];
                append_dma_buf_plane(attributes, index, plane.fd, plane.offset, plane.stride, frame.modifier);
            }
            attributes.push_back(EGL_NONE);
            Import entry{
                .key = *key,
                .image = f_.create_image(display_, EGL_NO_CONTEXT, EGL_LINUX_DMA_BUF_EXT, nullptr, attributes.data()),
                .kind = source_target(frame.drm_format, frame.modifier),
                .used = frame_,
            };
            if (entry.image == EGL_NO_IMAGE_KHR)
                return std::unexpected(hex("EGL DMA-BUF import failed", f_.egl_error()));
            f_.gen_textures(1, &entry.texture);
            f_.bind_texture(entry.kind, entry.texture);
            f_.parameter(entry.kind, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            f_.parameter(entry.kind, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            f_.parameter(entry.kind, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            f_.parameter(entry.kind, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            f_.target_texture(entry.kind, entry.image);
            f_.bind_texture(entry.kind, 0);
            imports_.push_back(entry);
            return &imports_.back();
        }

        void CudaDmaBufConverter::release_import(const Import& entry) {
            f_.delete_textures(1, &entry.texture);
            f_.destroy_image(display_, entry.image);
        }

        void CudaDmaBufConverter::release_idle_imports() {
            std::erase_if(imports_, [this](const Import& entry) {
                if (frame_ - entry.used <= kImportIdleFrames)
                    return false;
                release_import(entry);
                return true;
            });
        }

        void CudaDmaBufConverter::release_imports() {
            for (const auto& entry : imports_) release_import(entry);
            imports_.clear();
        }

        std::expected<void, std::string> CudaDmaBufConverter::prepare(FrameSize target) {
            if (planes_[0] && scratch_size_.width == target.width && scratch_size_.height == target.height)
                return {};
            release_scratch();
            const std::array<std::array<GLenum, 2>, 2> formats{{{GL_R8, GL_RED}, {GL_RG8, GL_RG}}};
            f_.gen_textures(static_cast<GLsizei>(planes_.size()), planes_.data());
            f_.gen_framebuffers(static_cast<GLsizei>(framebuffers_.size()), framebuffers_.data());
            for (size_t plane = 0; plane < planes_.size(); ++plane) {
                f_.bind_texture(GL_TEXTURE_2D, planes_[plane]);
                f_.parameter(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
                f_.parameter(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
                f_.image(GL_TEXTURE_2D,
                         0,
                         static_cast<GLint>(formats[plane][0]),
                         target.width >> plane,
                         target.height >> plane,
                         0,
                         formats[plane][1],
                         GL_UNSIGNED_BYTE,
                         nullptr);
                f_.bind_framebuffer(GL_FRAMEBUFFER, framebuffers_[plane]);
                f_.framebuffer_texture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, planes_[plane], 0);
                if (f_.framebuffer_status(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
                    return std::unexpected("incomplete NV12 framebuffer");
            }
            f_.bind_texture(GL_TEXTURE_2D, 0);
            f_.bind_framebuffer(GL_FRAMEBUFFER, 0);
            if (const GLenum error = f_.error(); error != GL_NO_ERROR)
                return std::unexpected(hex("NV12 textures failed", static_cast<int>(error)));
            for (size_t plane = 0; plane < planes_.size(); ++plane) {
                if (driver_->cu->cuGraphicsGLRegisterImage(&resources_[plane],
                                                           planes_[plane],
                                                           GL_TEXTURE_2D,
                                                           CU_GRAPHICS_REGISTER_FLAGS_READ_ONLY) != CUDA_SUCCESS) {
                    resources_[plane] = nullptr;
                    return std::unexpected("CUDA-GL registration failed");
                }
            }
            scratch_size_ = target;
            return {};
        }

        void CudaDmaBufConverter::release_scratch() {
            for (auto& resource : resources_) {
                if (resource)
                    driver_->cu->cuGraphicsUnregisterResource(resource);
                resource = nullptr;
            }
            if (framebuffers_[0])
                f_.delete_framebuffers(static_cast<GLsizei>(framebuffers_.size()), framebuffers_.data());
            if (planes_[0])
                f_.delete_textures(static_cast<GLsizei>(planes_.size()), planes_.data());
            if (thumbnail_fbo_)
                f_.delete_framebuffers(1, &thumbnail_fbo_);
            if (thumbnail_texture_)
                f_.delete_textures(1, &thumbnail_texture_);
            thumbnail_texture_ = thumbnail_fbo_ = 0;
            framebuffers_ = {};
            planes_ = {};
            scratch_size_ = {};
        }

        GLenum CudaDmaBufConverter::source_target(uint32_t format, uint64_t modifier) {
            if (modifier == DRM_FORMAT_MOD_INVALID)
                return GL_TEXTURE_2D;
            if (format == sampled_format_ && modifier == sampled_modifier_)
                return sampled_target_;
            sampled_format_ = format;
            sampled_modifier_ = modifier;
            sampled_target_ = GL_TEXTURE_2D;
            EGLint count = 0;
            if (!f_.query_modifiers(display_, static_cast<EGLint>(format), 0, nullptr, nullptr, &count) || count <= 0)
                return sampled_target_;
            std::vector<EGLuint64KHR> modifiers(static_cast<size_t>(count));
            std::vector<EGLBoolean> external(static_cast<size_t>(count));
            if (!f_.query_modifiers(display_,
                                    static_cast<EGLint>(format),
                                    count,
                                    modifiers.data(),
                                    external.data(),
                                    &count))
                return sampled_target_;
            for (size_t index = 0; index < std::min(modifiers.size(), static_cast<size_t>(count)); ++index) {
                if (modifiers[index] == modifier && external[index])
                    sampled_target_ = kTextureExternal;
            }
            return sampled_target_;
        }

        std::expected<void, std::string> CudaDmaBufConverter::render(const Import& source,
                                                                     const webrtc::DesktopSize& buffer,
                                                                     const webrtc::DesktopRect& content,
                                                                     FrameSize target,
                                                                     BgraVideoFrameView* thumbnail) {
            f_.bind_texture(source.kind, source.texture);
            const auto& program = source.kind == GL_TEXTURE_2D ? program_ : external_program_;
            if (!program.id)
                return std::unexpected("external-only DMA-BUF modifiers are unsupported");
            f_.use_program(program.id);
            f_.uniform_floats(program.origin, static_cast<float>(content.left()), static_cast<float>(content.top()));
            f_.uniform_floats(program.inverse_size,
                              1.0f / static_cast<float>(buffer.width()),
                              1.0f / static_cast<float>(buffer.height()));
            const auto draw = [&](GLuint framebuffer, GLint plane, int width, int height) {
                const float extent_x = static_cast<float>(content.width()) / static_cast<float>(width);
                const float extent_y = static_cast<float>(content.height()) / static_cast<float>(height);
                f_.uniform_floats(program.extent, extent_x, extent_y);
                f_.uniform_ints(program.taps, taps(extent_x), taps(extent_y));
                f_.uniform_int(program.plane, plane);
                f_.bind_framebuffer(GL_FRAMEBUFFER, framebuffer);
                f_.viewport(0, 0, width, height);
                f_.draw(GL_TRIANGLES, 0, 3);
            };
            draw(framebuffers_[0], 0, target.width, target.height);
            draw(framebuffers_[1], 1, target.width / 2, target.height / 2);
            f_.bind_framebuffer(GL_FRAMEBUFFER, 0);
            if (const GLenum error = f_.error(); error != GL_NO_ERROR)
                return std::unexpected(hex("GL conversion failed", static_cast<int>(error)));
            if (!thumbnail)
                return {};

            // Read only the scaled RGB image while the original DMA-BUF is still imported.
            if (!thumbnail_texture_) {
                f_.gen_textures(1, &thumbnail_texture_);
                f_.bind_texture(GL_TEXTURE_2D, thumbnail_texture_);
                f_.parameter(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
                f_.image(GL_TEXTURE_2D,
                         0,
                         GL_RGBA8,
                         kRemotePreviewMaxWidth,
                         kRemotePreviewMaxHeight,
                         0,
                         GL_RGBA,
                         GL_UNSIGNED_BYTE,
                         nullptr);
                f_.gen_framebuffers(1, &thumbnail_fbo_);
                f_.bind_framebuffer(GL_FRAMEBUFFER, thumbnail_fbo_);
                f_.framebuffer_texture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, thumbnail_texture_, 0);
                f_.bind_texture(GL_TEXTURE_2D, 0);
                f_.bind_texture(source.kind, source.texture);
            }
            f_.bind_framebuffer(GL_FRAMEBUFFER, thumbnail_fbo_);
            if (thumbnail_fbo_ && f_.framebuffer_status(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
                const auto size =
                    fit_within(content.width(), content.height(), kRemotePreviewMaxWidth, kRemotePreviewMaxHeight);
                draw(thumbnail_fbo_, 2, size.width, size.height);
                auto& pixels = thumbnail_pixels_[thumbnail_pixels_[0].use_count() > 1 ? 1 : 0];
                if (pixels.use_count() != 1)
                    pixels =
                        std::make_shared_for_overwrite<uint8_t[]>(kRemotePreviewMaxWidth * kRemotePreviewMaxHeight * 4);
                f_.read_pixels(0, 0, size.width, size.height, GL_BGRA, GL_UNSIGNED_BYTE, pixels.get());
                if (f_.error() == GL_NO_ERROR)
                    *thumbnail = BgraVideoFrameView{pixels.get(), size.width * 4, size.width, size.height, 0, pixels};
            }
            f_.bind_framebuffer(GL_FRAMEBUFFER, 0);
            // Thumbnail errors must not poison NV12 conversion on the next frame.
            while (f_.error() != GL_NO_ERROR) {
            }
            return {};
        }

        std::expected<void, std::string> CudaDmaBufConverter::copy(const CudaNv12Slot& slot, FrameSize target) {
            const auto& cu = *driver_->cu;
            auto resources = resources_;
            if (cu.cuGraphicsMapResources(static_cast<unsigned>(resources.size()), resources.data(), stream_) !=
                CUDA_SUCCESS)
                return std::unexpected("CUDA-GL map failed");
            bool copied = true;
            for (size_t plane = 0; plane < resources.size() && copied; ++plane) {
                CUarray array = nullptr;
                copied = cu.cuGraphicsSubResourceGetMappedArray(&array, resources[plane], 0, 0) == CUDA_SUCCESS;
                CUDA_MEMCPY2D copy{};
                copy.srcMemoryType = CU_MEMORYTYPE_ARRAY;
                copy.srcArray = array;
                copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
                copy.dstDevice = slot.nv12 + (plane == 0 ? 0 : slot.pitch * static_cast<size_t>(target.height));
                copy.dstPitch = slot.pitch;
                copy.WidthInBytes = static_cast<size_t>(target.width);
                copy.Height = static_cast<size_t>(target.height >> plane);
                copied = copied && cu.cuMemcpy2DAsync(&copy, stream_) == CUDA_SUCCESS;
            }
            const bool unmapped =
                cu.cuGraphicsUnmapResources(static_cast<unsigned>(resources.size()), resources.data(), stream_) ==
                CUDA_SUCCESS;
            const bool finished = cu.cuStreamSynchronize(stream_) == CUDA_SUCCESS;
            if (!copied || !unmapped || !finished)
                return std::unexpected("CUDA-GL copy failed");
            return {};
        }
    } // namespace

    std::expected<std::unique_ptr<DmaBufConverter>, std::string>
    create_cuda_dmabuf_converter(std::shared_ptr<const CudaDriver> driver, int ordinal) {
        if (!driver || !driver->cu)
            return std::unexpected("the CUDA driver is unavailable");
        const auto node = cuda_render_node(*driver, ordinal);
        if (!node)
            return std::unexpected("no render node for CUDA device " + std::to_string(ordinal));
        const auto* f = functions();
        if (!f)
            return std::unexpected("libEGL.so.1 lacks the DMA-BUF import entry points");
        const auto display = node_display(*f, *node);
        if (!display)
            return std::unexpected(display.error());
        auto converter = std::make_unique<CudaDmaBufConverter>(*f, std::move(driver), ordinal, *display);
        if (auto initialized = converter->initialize(); !initialized)
            return std::unexpected(initialized.error());
        return converter;
    }

} // namespace driscord::media::detail
