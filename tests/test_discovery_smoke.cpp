#include "hwvideo/hwvideo.hpp"
#include "test_check.hpp"

#if defined(__linux__) && !defined(__ANDROID__) && HWVIDEO_HAVE_NVENC
#include "hwvideo/platform/linux_gpu.hpp"
#endif

#include <atomic>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <utility>

using namespace hwvideo;

namespace {
    class SpoofedGpuFrame final : public GpuFrame {
    public:
        explicit SpoofedGpuFrame(GpuFrameBackend backend)
            : GpuFrame(backend) {}
        std::optional<DecodedVideoFrameView> read_back(const GpuVideoFrameView&) const override {
            return std::nullopt;
        }
    };

#if defined(__linux__) && !defined(__ANDROID__)
#if HWVIDEO_HAVE_FFMPEG
    void test_vaapi_capture_lifetime() {
        static const auto ff = load_ffmpeg_api();
        if (!ff)
            return;
        // Use real FFmpeg frame and buffer ownership with a simulated VA surface import.
        auto api = std::make_shared<FfmpegApi>(*ff);
        static AVHWFramesContext pool{};
        api->av_hwdevice_ctx_create = [](AVBufferRef** out, AVHWDeviceType, const char*, AVDictionary*, int) {
            *out = ff->av_buffer_create(reinterpret_cast<uint8_t*>(&pool), sizeof(pool), [](void*, uint8_t*) {}, nullptr, 0);
            return 0;
        };
        api->av_hwframe_ctx_alloc = [](AVBufferRef* device) { return ff->av_buffer_ref(device); };
        api->av_hwframe_ctx_init = [](AVBufferRef*) { return 0; };
        api->avcodec_find_encoder_by_name = [](const char*) {
            static const AVCodec codec{};
            return &codec;
        };
        api->avcodec_alloc_context3 = [](const AVCodec*) { return ff->avcodec_alloc_context3(nullptr); };
        api->av_opt_set_int = [](void*, const char*, int64_t, int) { return 0; };
        api->avcodec_open2 = [](AVCodecContext*, const AVCodec*, AVDictionary**) { return 0; };
        api->av_hwframe_map = [](AVFrame* dst, const AVFrame* src, int) {
            dst->buf[0] = ff->av_buffer_ref(src->buf[0]);
            return 0;
        };
        static AVBufferRef* pending;
        api->avcodec_send_frame = [](AVCodecContext*, const AVFrame* frame) {
            HWVIDEO_CHECK(frame->color_range == AVCOL_RANGE_JPEG && frame->colorspace == AVCOL_SPC_SMPTE170M);
            pending = ff->av_buffer_ref(frame->buf[0]);
            return 0;
        };
        api->avcodec_receive_packet = [](AVCodecContext*, AVPacket* packet) {
            static uint8_t idr[]{0, 0, 0, 1, 0x65};
            packet->data = idr;
            packet->size = sizeof(idr);
            return 0;
        };
        auto encoder = create_vaapi_backend("vaapi:/dev/dri/renderD128", api);
        FrameInput frame{};
        frame.width = frame.height = 64;
        frame.colour = {.matrix = 6, .full_range = true};
        HWVIDEO_CHECK(encoder->open({VideoCodec::H264, false, 64, 64, 100'000, 30, frame.colour, true}));
        DmaBufFrameDesc desc{.drm_format = kDrmFormatNv12, .width = 64, .height = 64,
                             .objects = {{3, 6144}}, .object_count = 1,
                             .planes = {{0, 0, 64}, {0, 4096, 64}}, .plane_count = 2};
        frame.native = NativeFrameHandle::from_dmabuf(desc, std::make_shared<int>());
        std::weak_ptr<const void> owner = frame.native.owner;
        HWVIDEO_CHECK(encoder->encode(frame, 1, true));
        frame.native = {};
        HWVIDEO_CHECK(!owner.expired());
        ff->av_buffer_unref(&pending);
        HWVIDEO_CHECK(owner.expired());
    }
#endif

#if HWVIDEO_HAVE_NVENC
    void test_nvenc_presets() {
        static unsigned attempts;
        auto api = std::make_shared<NvencApi>();
        api->device_get = [](CUdevice* device, int ordinal) {
            *device = ordinal;
            return CUDA_SUCCESS;
        };
        api->primary_set_flags = [](CUdevice, unsigned) { return CUDA_SUCCESS; };
        api->primary_retain = [](CUcontext* context, CUdevice) {
            *context = reinterpret_cast<CUcontext>(&attempts);
            return CUDA_SUCCESS;
        };
        api->primary_release = [](CUdevice) { return CUDA_SUCCESS; };
        api->context_push = [](CUcontext) { return CUDA_SUCCESS; };
        api->context_pop = [](CUcontext*) { return CUDA_SUCCESS; };
        api->functions.nvEncOpenEncodeSessionEx = [](NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS* params, void** encoder) {
            *encoder = params->device;
            return NV_ENC_SUCCESS;
        };
        api->functions.nvEncDestroyEncoder = [](void*) { return NV_ENC_SUCCESS; };
        api->functions.nvEncGetEncodePresetConfigEx =
            [](void*, GUID, GUID id, NV_ENC_TUNING_INFO tuning, NV_ENC_PRESET_CONFIG*) {
                const GUID presets[] = {NV_ENC_PRESET_P1_GUID, NV_ENC_PRESET_P3_GUID, NV_ENC_PRESET_P4_GUID};
                HWVIDEO_CHECK(attempts < 3 && !std::memcmp(&id, &presets[attempts], sizeof(id)));
                HWVIDEO_CHECK(tuning == (attempts == 1 ? NV_ENC_TUNING_INFO_LOW_LATENCY : NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY));
                ++attempts;
                return NV_ENC_ERR_UNSUPPORTED_PARAM;
            };
        const auto check = [](const std::shared_ptr<EncoderBackend>& encoder, VideoCodec codec, bool native, unsigned start) {
            attempts = start;
            HWVIDEO_CHECK(!encoder->open({codec, false, 1920, 1080, 20'000'000, 144.0, {}, native}));
            HWVIDEO_CHECK(attempts == 3);
        };
        check(create_nvenc_host_encoder(api, 0), VideoCodec::Av1, false, 0);
        check(create_nvenc_host_encoder(api, 0), VideoCodec::H264, false, 1);
        check(create_nvenc_backend(api, 0), VideoCodec::Av1, true, 1);
        check(create_nvenc_backend(api, 0), VideoCodec::Av1, false, 1);

        // Reject the optional layout and verify a single retry with driver defaults.
        static int engines;
        api->functions.nvEncGetEncodePresetConfigEx =
            [](void*, GUID, GUID, NV_ENC_TUNING_INFO, NV_ENC_PRESET_CONFIG*) { return NV_ENC_SUCCESS; };
        api->functions.nvEncGetEncodeCaps = [](void*, GUID, NV_ENC_CAPS_PARAM* caps, int* value) {
            *value = caps->capsToQuery == NV_ENC_CAPS_NUM_ENCODER_ENGINES ? engines : 0;
            return NV_ENC_SUCCESS;
        };
        api->functions.nvEncInitializeEncoder = [](void*, NV_ENC_INITIALIZE_PARAMS* params) {
            const auto& av1 = params->encodeConfig->encodeCodecConfig.av1Config;
            if (++attempts == 1) {
                HWVIDEO_CHECK(av1.numTileColumns == 4 && av1.numTileRows == 2);
                HWVIDEO_CHECK((params->splitEncodeMode == NV_ENC_SPLIT_TWO_FORCED_MODE) == (engines >= 2));
                return NV_ENC_ERR_UNSUPPORTED_PARAM;
            }
            HWVIDEO_CHECK(!av1.numTileColumns && !av1.numTileRows && !params->splitEncodeMode);
            return NV_ENC_ERR_GENERIC;
        };
        for (engines = 1; engines <= 2; ++engines) {
            attempts = 0;
            auto host = create_nvenc_host_encoder(api, 0);
            HWVIDEO_CHECK(!host->open({VideoCodec::Av1, false, 2560, 1440, 20'000'000, 144.0, {}, false}));
            HWVIDEO_CHECK(attempts == 2);
        }

        static unsigned registered, unregistered;
        api->functions.nvEncInitializeEncoder = [](void*, NV_ENC_INITIALIZE_PARAMS*) { return NV_ENC_SUCCESS; };
        api->functions.nvEncCreateBitstreamBuffer = [](void*, NV_ENC_CREATE_BITSTREAM_BUFFER*) { return NV_ENC_SUCCESS; };
        api->functions.nvEncRegisterResource = [](void*, NV_ENC_REGISTER_RESOURCE* resource) {
            HWVIDEO_CHECK(resource->pitch == (registered ? 80u : 64u));
            resource->registeredResource = &registered;
            ++registered;
            return NV_ENC_SUCCESS;
        };
        api->functions.nvEncUnregisterResource = [](void*, NV_ENC_REGISTERED_PTR) {
            ++unregistered;
            return NV_ENC_SUCCESS;
        };
        api->functions.nvEncMapInputResource = [](void*, NV_ENC_MAP_INPUT_RESOURCE*) { return NV_ENC_ERR_GENERIC; };
        auto encoder = create_nvenc_backend(api, 0);
        HWVIDEO_CHECK(encoder->open({VideoCodec::H264, false, 64, 64, 1'000'000, 30, {}, true}));
        FrameInput frame{};
        frame.width = frame.height = 64;
        frame.native = NativeFrameHandle::from_cuda_nv12(1, 60, 0);
        HWVIDEO_CHECK(!encoder->native_input(frame));
        for (auto pitch : {64u, 64u, 80u}) {
            frame.native.pitch = pitch;
            HWVIDEO_CHECK(!encoder->encode(frame, 1, true)); // stop at the mocked map failure
        }
        HWVIDEO_CHECK(registered == 2 && unregistered == 1);
        encoder->close();
        HWVIDEO_CHECK(unregistered == 2);
    }

#if defined(HWVIDEO_HAS_NVDEC_HOST_READER)
    void test_host_reader() {
        auto api = std::make_shared<FfmpegApi>();
        api->av_frame_clone = [](const AVFrame*) -> AVFrame* {
            HWVIDEO_CHECK(false);
            return nullptr;
        };
        auto frames = detail::create_cuda_frames(api, nullptr, 0);
        AVFrame invalid{};
        invalid.width = 7;
        uint8_t pixel{};
        invalid.data[0] = invalid.data[1] = &pixel;
        invalid.linesize[0] = 8;
        for (int stride : {-8, 0, 7}) {
            invalid.linesize[1] = stride;
            HWVIDEO_CHECK(!frames->take(invalid));
        }
        static constexpr int width = 8, height = 542;
        static std::array<uint8_t, height * 13> luma;
        static std::array<uint8_t, height / 2 * 15> chroma;
        for (size_t i = 0; i < luma.size(); ++i)
            luma[i] = static_cast<uint8_t>(i);
        for (size_t i = 0; i < chroma.size(); ++i)
            chroma[i] = static_cast<uint8_t>(i * 3);
        CudaFunctions cu{};
        const auto context = reinterpret_cast<CUcontext>(&cu);
        cu.cuCtxPushCurrent = [](CUcontext) { return CUDA_SUCCESS; };
        cu.cuCtxPopCurrent = [](CUcontext*) { return CUDA_SUCCESS; };
        auto driver = std::make_shared<detail::CudaDriver>();
        driver->cu = &cu;
        const std::array<detail::CudaPlane, 2> planes{{
            {reinterpret_cast<CUdeviceptr>(luma.data()), 13}, {reinterpret_cast<CUdeviceptr>(chroma.data()), 15}}};
        GpuVideoFrameView view{.frame = std::make_shared<detail::CudaFrame>(
                                   driver, context, planes, nullptr, ReadbackBuffers{}),
                               .width = width, .height = height};
        static int expected = height;
        static unsigned queued, copies, fail_at;
        static bool reject, fail_sync;
        int seen = 0;
        const auto consume = [](void* dst, const uint8_t* y, const uint8_t* uv, int w, int first, int rows) noexcept {
            auto& count = *static_cast<int*>(dst);
            HWVIDEO_CHECK(first == count && rows > 0 && rows % 2 == 0 && first + rows <= expected);
            HWVIDEO_CHECK(queued == (first + rows < expected ? 2u : 0u));
            for (int row = 0; row < rows; ++row)
                HWVIDEO_CHECK(!std::memcmp(y + row * w, luma.data() + (first + row) * 13, w));
            for (int row = 0; row < rows / 2; ++row)
                HWVIDEO_CHECK(!std::memcmp(uv + row * w, chroma.data() + (first / 2 + row) * 15, w));
            count += rows;
            return !reject;
        };
        NvdecHostReader reader;
        HWVIDEO_CHECK(!reader.read_nv12(view, &seen, consume));
        HWVIDEO_CHECK(!reader.read_nv12({}, &seen, consume));
        HWVIDEO_CHECK(!reader.read_nv12(view, nullptr, consume));
        HWVIDEO_CHECK(!reader.read_nv12(view, &seen, nullptr));
        static CUcontext primary;
        static unsigned active, attempts, frees;
        static bool fail_alloc;
        cu.cuCtxGetDevice = [](CUdevice* id) { *id = 3; return CUDA_SUCCESS; };
        cu.cuDevicePrimaryCtxRetain = [](CUcontext* ctx, CUdevice id) {
            HWVIDEO_CHECK(id == 3 && !active);
            ++active;
            *ctx = primary;
            return CUDA_SUCCESS;
        };
        cu.cuDevicePrimaryCtxRelease = [](CUdevice id) {
            HWVIDEO_CHECK(id == 3 && active);
            --active;
            return CUDA_SUCCESS;
        };
        driver->mem_host_alloc = [](void** ptr, size_t bytes, unsigned int flags) {
            HWVIDEO_CHECK(active && bytes && flags == 0);
            ++attempts;
            if (fail_alloc)
                return CUDA_ERROR_UNKNOWN;
            *ptr = new uint8_t[bytes];
            return CUDA_SUCCESS;
        };
        driver->mem_free_host = [](void* ptr) {
            HWVIDEO_CHECK(active && !queued);
            ++frees;
            delete[] static_cast<uint8_t*>(ptr);
            return CUDA_SUCCESS;
        };
        static CUDA_MEMCPY2D pending[2];
        cu.cuMemcpy2DAsync = [](const CUDA_MEMCPY2D* copy, CUstream) {
            HWVIDEO_CHECK(active && queued < 2 && copy->srcMemoryType == CU_MEMORYTYPE_DEVICE &&
                          copy->dstMemoryType == CU_MEMORYTYPE_HOST);
            if (++copies == fail_at)
                return CUDA_ERROR_UNKNOWN;
            pending[queued++] = *copy;
            return CUDA_SUCCESS;
        };
        cu.cuStreamSynchronize = [](CUstream) {
            for (unsigned i = 0; i < queued; ++i) {
                const auto& c = pending[i];
                for (size_t row = 0; row < c.Height; ++row)
                    std::memcpy(static_cast<uint8_t*>(c.dstHost) + (row + c.dstY) * c.dstPitch,
                                reinterpret_cast<const uint8_t*>(c.srcDevice) + (row + c.srcY) * c.srcPitch,
                                c.WidthInBytes);
            }
            queued = 0;
            return fail_sync ? CUDA_ERROR_UNKNOWN : CUDA_SUCCESS;
        };
        HWVIDEO_CHECK(!NvdecHostReader{}.read_nv12(view, &seen, consume) && !active && !attempts);
        primary = context;
#if defined(__cpp_rtti)
        const auto free_host = std::exchange(driver->mem_free_host, nullptr);
        HWVIDEO_CHECK(!NvdecHostReader{}.read_nv12(view, &seen, consume) && !active && !attempts);
        driver->mem_free_host = free_host;
        reader = {};
        fail_alloc = true;
        HWVIDEO_CHECK(!reader.read_nv12(view, &seen, consume));
        HWVIDEO_CHECK(!reader.read_nv12(view, &seen, consume) && attempts == 1 && !active);
        fail_alloc = false;
        reader = {};
        for (int h : {2, 180, 182, 360, 362, height}) {
            view.height = expected = h;
            seen = 0;
            HWVIDEO_CHECK(reader.read_nv12(view, &seen, consume) && seen == expected && attempts == 2);
        }
        seen = 0;
        fail_at = copies + 6;
        HWVIDEO_CHECK(!reader.read_nv12(view, &seen, consume) && !queued && seen > 0 && seen < height);
        seen = 0;
        reject = true;
        HWVIDEO_CHECK(!reader.read_nv12(view, &seen, consume) && !queued);
        reject = false;
        seen = 0;
        fail_sync = true;
        HWVIDEO_CHECK(!reader.read_nv12(view, &seen, consume) && !seen && !queued);
        fail_sync = false;
        const unsigned before = copies;
        HWVIDEO_CHECK(!reader.read_nv12(view, &seen, consume) && !seen && copies == before);
        view.width = 7;
        HWVIDEO_CHECK(!reader.read_nv12(view, &seen, consume));
        view.width = 14;
        HWVIDEO_CHECK(!reader.read_nv12(view, &seen, consume));
        view.width = 4;
        HWVIDEO_CHECK(reader.read_nv12(view, &seen, consume) && seen == height && frees == 1);
        view.frame.reset();
        std::thread([held = std::move(reader)]() mutable { held = {}; }).join();
        HWVIDEO_CHECK(!active && frees == 2);
#else
        HWVIDEO_CHECK(!reader.read_nv12(view, &seen, consume) && !attempts && !frees);
#endif
        driver->cu = nullptr;
    }
#endif

    void test_cuda_readback() {
        static unsigned copies = 0;
        CudaFunctions cu{};
        cu.cuCtxPushCurrent = [](CUcontext) { return CUDA_SUCCESS; };
        cu.cuCtxPopCurrent = [](CUcontext*) { return CUDA_SUCCESS; };
        cu.cuMemcpy2D = [](const CUDA_MEMCPY2D* copy) {
            ++copies;
            HWVIDEO_CHECK(copy->WidthInBytes == 4 && copy->dstPitch == 4);
            for (size_t i = 0; i < copy->Height; ++i)
                std::memcpy(static_cast<uint8_t*>(copy->dstHost) + i * copy->dstPitch,
                            reinterpret_cast<const uint8_t*>(copy->srcDevice) + i * copy->srcPitch,
                            copy->WidthInBytes);
            return CUDA_SUCCESS;
        };
        auto driver = std::make_shared<detail::CudaDriver>();
        driver->cu = &cu;
        const auto check = [&](size_t uv_offset, size_t uv_pitch, unsigned expected) {
            std::array<uint8_t, 64> data{};
            for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>(i);
            const auto y = reinterpret_cast<CUdeviceptr>(data.data());
            const std::array<detail::CudaPlane, 2> planes{{{y, 8}, {y + uv_offset, uv_pitch}}};
            detail::CudaFrame frame(driver, reinterpret_cast<CUcontext>(&cu), planes, {}, {});
            copies = 0;
            const auto host = frame.read_back({.frame = {}, .width = 4, .height = 4});
            HWVIDEO_CHECK(host && copies == expected);
            for (size_t row = 0; row < 4; ++row)
                HWVIDEO_CHECK(std::memcmp(host->y + row * 4, data.data() + row * 8, 4) == 0);
            for (size_t row = 0; row < 2; ++row)
                HWVIDEO_CHECK(std::memcmp(host->u + row * 4, data.data() + uv_offset + row * uv_pitch, 4) == 0);
        };
        check(32, 8, 1);
        check(33, 8, 2);
        check(32, 12, 2);
        driver->cu = nullptr;
    }
#endif

    // Minimal mock GL/EGL dispatch table to verify GpuFrameReader::read() safely rejects
    // spoofed GpuFrame subclasses via dynamic_cast (zero type confusion).
    void mock_gl_gen_textures(int n, unsigned int* ids) {
        for (int i = 0; i < n; ++i) ids[i] = static_cast<unsigned int>(i + 1);
    }
    void mock_gl_delete_textures(int, const unsigned int*) {}
    void mock_gl_bind_texture(unsigned int, unsigned int) {}
    void mock_gl_tex_parameteri(unsigned int, unsigned int, int) {}
    void mock_gl_tex_image_2d(unsigned int, int, int, int, int, int, unsigned int, unsigned int, const void*) {}
    void* mock_gl_fence_sync(unsigned int, unsigned int) { return nullptr; }
    unsigned int mock_gl_client_wait_sync(void*, unsigned int, uint64_t) { return 0x911C; }
    void mock_gl_delete_sync(void*) {}
    void mock_gl_flush() {}
    void mock_gl_finish() {}
    unsigned int mock_gl_get_error() { return 0; }
    const unsigned char* mock_gl_get_string(unsigned int name) {
        if (name == 0x1F02) // GL_VERSION
            return reinterpret_cast<const unsigned char*>("3.3 Mock");
        if (name == 0x1F03) // GL_EXTENSIONS
            return reinterpret_cast<const unsigned char*>("GL_ARB_sync GL_OES_EGL_image");
        return reinterpret_cast<const unsigned char*>("");
    }
    const char* mock_egl_query_string(void*, int) {
        return "EGL_EXT_image_dma_buf_import EGL_EXT_image_dma_buf_import_modifiers";
    }
    int mock_egl_get_error() { return 0x3000; }
    void* mock_egl_create_image(void*, void*, unsigned int, void*, const int*) { return nullptr; }
    unsigned int mock_egl_destroy_image(void*, void*) { return 1; }
    void mock_egl_target_texture(unsigned int, void*) {}

    void (*mock_gl_proc(const char* name))() {
        if (!name)
            return nullptr;
        if (std::strcmp(name, "glGenTextures") == 0)
            return reinterpret_cast<void (*)()>(mock_gl_gen_textures);
        if (std::strcmp(name, "glDeleteTextures") == 0)
            return reinterpret_cast<void (*)()>(mock_gl_delete_textures);
        if (std::strcmp(name, "glBindTexture") == 0)
            return reinterpret_cast<void (*)()>(mock_gl_bind_texture);
        if (std::strcmp(name, "glTexParameteri") == 0)
            return reinterpret_cast<void (*)()>(mock_gl_tex_parameteri);
        if (std::strcmp(name, "glTexImage2D") == 0)
            return reinterpret_cast<void (*)()>(mock_gl_tex_image_2d);
        if (std::strcmp(name, "glFenceSync") == 0)
            return reinterpret_cast<void (*)()>(mock_gl_fence_sync);
        if (std::strcmp(name, "glClientWaitSync") == 0)
            return reinterpret_cast<void (*)()>(mock_gl_client_wait_sync);
        if (std::strcmp(name, "glDeleteSync") == 0)
            return reinterpret_cast<void (*)()>(mock_gl_delete_sync);
        if (std::strcmp(name, "glFlush") == 0)
            return reinterpret_cast<void (*)()>(mock_gl_flush);
        if (std::strcmp(name, "glFinish") == 0)
            return reinterpret_cast<void (*)()>(mock_gl_finish);
        if (std::strcmp(name, "glGetError") == 0)
            return reinterpret_cast<void (*)()>(mock_gl_get_error);
        if (std::strcmp(name, "glGetString") == 0)
            return reinterpret_cast<void (*)()>(mock_gl_get_string);
        if (std::strcmp(name, "eglQueryString") == 0)
            return reinterpret_cast<void (*)()>(mock_egl_query_string);
        if (std::strcmp(name, "eglGetError") == 0)
            return reinterpret_cast<void (*)()>(mock_egl_get_error);
        if (std::strcmp(name, "eglCreateImageKHR") == 0)
            return reinterpret_cast<void (*)()>(mock_egl_create_image);
        if (std::strcmp(name, "eglDestroyImageKHR") == 0)
            return reinterpret_cast<void (*)()>(mock_egl_destroy_image);
        if (std::strcmp(name, "glEGLImageTargetTexture2DOES") == 0)
            return reinterpret_cast<void (*)()>(mock_egl_target_texture);
        return nullptr;
    }
#endif
} // namespace

int main() {
    // 1. Pluggable log sink
    std::atomic<int> log_count{0};
    set_log_sink([&log_count](LogLevel, std::string_view) { ++log_count; });
    HWVIDEO_LOG_INFO() << "smoke test log";
    HWVIDEO_CHECK(log_count.load() == 1);
    set_log_sink({});

    // 2. encoding_mode parsing
    HWVIDEO_CHECK(encoding_mode("auto") == VideoEncodingMode::Software);
    HWVIDEO_CHECK(encoding_mode("software") == VideoEncodingMode::Software);
    HWVIDEO_CHECK(encoding_mode("nvenc") == VideoEncodingMode::Nvenc);
    HWVIDEO_CHECK(encoding_mode("nvenc:0") == VideoEncodingMode::Nvenc);
    HWVIDEO_CHECK(encoding_mode("mf") == VideoEncodingMode::WindowsH264);
    HWVIDEO_CHECK(encoding_mode("mf:pci-1-2-3-4-0") == VideoEncodingMode::WindowsH264);
    HWVIDEO_CHECK(encoding_mode("vaapi:/dev/dri/renderD128") == VideoEncodingMode::Vaapi);
    HWVIDEO_CHECK(encoding_mode("videotoolbox:com.apple.videotoolbox.videoencoder.ave.avc") ==
                  VideoEncodingMode::VideoToolbox);
    HWVIDEO_CHECK(!encoding_mode("unknown:123").has_value());
    HWVIDEO_CHECK(!encoding_mode("").has_value());

    // 3. default_encoders, nvenc_label, HardwareDevice::supports
    const auto defaults = default_encoders();
    HWVIDEO_CHECK(defaults.size() == 2);
    HWVIDEO_CHECK(defaults[0].id == "auto");
    HWVIDEO_CHECK(defaults[1].id == "software");

    HWVIDEO_CHECK(nvenc_label({0, {true, 4096, 4096}, {true, 4096, 4096}}) == " / NVENC (AV1, H.264)");
    HWVIDEO_CHECK(nvenc_label({0, {true, 4096, 4096}, {false, 0, 0}}) == " / NVENC (AV1)");
    HWVIDEO_CHECK(nvenc_label({0, {false, 0, 0}, {true, 4096, 4096}}) == " / NVENC (H.264)");

    HardwareDevice nvenc_h264_only{};
    nvenc_h264_only.backend = HardwareBackend::Nvenc;
    nvenc_h264_only.device.h264.supported = true;
    HWVIDEO_CHECK(!nvenc_h264_only.supports(VideoCodec::Av1));
    HWVIDEO_CHECK(nvenc_h264_only.supports(VideoCodec::H264));

    HardwareDevice vaapi_dev{};
    vaapi_dev.backend = HardwareBackend::Vaapi;
    vaapi_dev.selection_id = "vaapi:/dev/dri/renderD128";
    HWVIDEO_CHECK(!vaapi_dev.supports(VideoCodec::Av1));
    HWVIDEO_CHECK(vaapi_dev.supports(VideoCodec::H264));

    // 4. Unified create_encoder_backend() error paths
    HWVIDEO_CHECK(!create_encoder_backend(nvenc_h264_only).has_value()); // null nvenc api
    HardwareDevice mf_missing_d3d{};
    mf_missing_d3d.backend = HardwareBackend::MediaFoundation;
    HWVIDEO_CHECK(!create_encoder_backend(mf_missing_d3d).has_value());

    // 5. discover_encoders, probe_device, probe_auto_for with unavailable loader
    const NvencLoader no_nvenc = []() -> std::expected<std::shared_ptr<NvencApi>, std::string> {
        return std::unexpected("no GPU in test");
    };
    const auto encoders = discover_encoders(no_nvenc, false);
    HWVIDEO_CHECK(encoders.size() >= 2);
    HWVIDEO_CHECK(!probe_device(no_nvenc, "software").has_value());
    HWVIDEO_CHECK(!probe_device(no_nvenc, "auto").has_value());
    HWVIDEO_CHECK(!probe_device(no_nvenc, "nvenc:notanumber").has_value());
    HWVIDEO_CHECK(!probe_device(no_nvenc, "nvenc:-1").has_value());
    HWVIDEO_CHECK(!probe_device(no_nvenc, "nvenc:0").has_value());
    HWVIDEO_CHECK(!probe_auto_for(no_nvenc, VideoCodec::Av1).has_value());

#if defined(HWVIDEO_HAS_NVDEC_ORDINAL)
    HWVIDEO_CHECK(!create_nvdec_frames({}, 0));
    HWVIDEO_CHECK(!create_nvdec_frames(std::make_shared<FfmpegApi>(), -1));
#endif

    // 6. Runtime probing APIs must never crash even without hardware drivers
    (void) load_nvenc_api();
    const auto ffmpeg = load_ffmpeg_api();
#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
    if (ffmpeg) {
        HWVIDEO_CHECK(ffmpeg->av_hwdevice_ctx_alloc != nullptr);
        HWVIDEO_CHECK(ffmpeg->av_hwdevice_ctx_init != nullptr);
    }
#endif

    const auto decode = hardware_decode_support(0);
#if defined(__linux__) || defined(__ANDROID__)
    // On Linux render_adapter==0 means no DRM render node; on Android hardware decode is unsupported.
    HWVIDEO_CHECK(!decode.av1 && !decode.h264);
#else
    (void) decode;
#endif

    // 7. Spoofed GpuFrame type-safety exercised through GpuFrameReader::read()
    const auto spoofed_vaapi = std::make_shared<SpoofedGpuFrame>(GpuFrameBackend::Vaapi);
    const auto spoofed_cuda = std::make_shared<SpoofedGpuFrame>(GpuFrameBackend::Cuda);
    HWVIDEO_CHECK(spoofed_vaapi->backend() == GpuFrameBackend::Vaapi);
#if defined(__linux__) && !defined(__ANDROID__)
    HWVIDEO_CHECK(GpuFrameReader::create(nullptr, nullptr) == nullptr);
    HWVIDEO_CHECK(gl_render_adapter(nullptr, nullptr) == 0);
#if HWVIDEO_HAVE_FFMPEG
    test_vaapi_capture_lifetime();
#endif
#if HWVIDEO_HAVE_NVENC
    test_nvenc_presets();
    test_cuda_readback();
#if defined(HWVIDEO_HAS_NVDEC_HOST_READER)
    test_host_reader();
#endif
    HWVIDEO_CHECK(!create_nvenc_host_encoder(nullptr, 0));
    const auto host_encoder = create_nvenc_host_encoder(std::make_shared<NvencApi>(), 0);
    HWVIDEO_CHECK(host_encoder);
    const auto unreachable = [](const void*, uint8_t*, uint8_t*, int, int, int) noexcept {
        HWVIDEO_CHECK(false);
        return false;
    };
    HWVIDEO_CHECK(!host_encoder->encode_nv12(&host_encoder, unreachable, 1, true));
#endif
    int fake_display = 1;
    if (auto reader = GpuFrameReader::create(&fake_display, mock_gl_proc)) {
        GpuVideoFrameView view{};
        view.width = 64;
        view.height = 64;
        view.frame = spoofed_vaapi;
        HWVIDEO_CHECK(reader->read(view) == nullptr);
        view.frame = spoofed_cuda;
        HWVIDEO_CHECK(reader->read(view) == nullptr);
    }
#elif !defined(_WIN32) && !defined(__APPLE__)
    HWVIDEO_CHECK(GpuFrameReader::create(nullptr, nullptr) == nullptr);
    HWVIDEO_CHECK(gl_render_adapter(nullptr, nullptr) == 0);
#endif

    std::cout << "test_discovery_smoke: PASS\n";
    return 0;
}
