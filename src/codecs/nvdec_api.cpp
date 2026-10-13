#include "media/video/codecs/nvdec_api.hpp"
#include "media/video/codecs/hardware_encoding.hpp"

#include "absl/strings/match.h"

#include <bit>
#include <cstring>

#if defined(_WIN32)
#include "media/video/gpu/d3d11_device_win.hpp"
#include <windows.h>
#elif defined(__linux__)
#include <dlfcn.h>
#endif

namespace driscord::media::detail {
    namespace {
        using AllocateHost = NvdecApi::AllocateHost;
        using FreeHost = NvdecApi::FreeHost;

        std::shared_ptr<void> open_library(const char* name) {
#if defined(_WIN32)
            return {LoadLibraryExA(name, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32), [](void* handle) {
                        if (handle)
                            FreeLibrary(static_cast<HMODULE>(handle));
                    }};
#elif defined(__linux__)
            return {dlopen(name, RTLD_NOW | RTLD_LOCAL), [](void* handle) {
                        if (handle)
                            dlclose(handle);
                    }};
#else
            (void) name;
            return {};
#endif
        }

        template<class T>
        T symbol(const std::shared_ptr<void>& library, const char* name) {
            if (!library)
                return nullptr;
#if defined(_WIN32)
            return std::bit_cast<T>(GetProcAddress(static_cast<HMODULE>(library.get()), name));
#elif defined(__linux__)
            return reinterpret_cast<T>(dlsym(library.get(), name));
#else
            (void) name;
            return nullptr;
#endif
        }

        bool supports(const CUVIDDECODECAPS& caps, int width = 0, int height = 0) {
            return !nvdec_rejection(caps, width, height);
        }
    } // namespace

    std::shared_ptr<NvdecApi> load_nvdec_api() {
        auto api = std::make_shared<NvdecApi>();
#if defined(_WIN32)
        api->cuda = open_library("nvcuda.dll");
        api->cuvid = open_library("nvcuvid.dll");
#else
        api->cuda = open_library("libcuda.so.1");
        api->cuvid = open_library("libnvcuvid.so.1");
#endif
        api->init = symbol<tcuInit*>(api->cuda, "cuInit");
        api->device_count = symbol<tcuDeviceGetCount*>(api->cuda, "cuDeviceGetCount");
        api->device_get = symbol<tcuDeviceGet*>(api->cuda, "cuDeviceGet");
        api->device_luid = symbol<tcuDeviceGetLuid*>(api->cuda, "cuDeviceGetLuid");
        api->context_create = symbol<tcuCtxCreate_v2*>(api->cuda, "cuCtxCreate_v2");
        api->context_push = symbol<tcuCtxPushCurrent_v2*>(api->cuda, "cuCtxPushCurrent_v2");
        api->context_pop = symbol<tcuCtxPopCurrent_v2*>(api->cuda, "cuCtxPopCurrent_v2");
        api->context_destroy = symbol<tcuCtxDestroy_v2*>(api->cuda, "cuCtxDestroy_v2");
        api->copy = symbol<tcuMemcpy2D_v2*>(api->cuda, "cuMemcpy2D_v2");
        api->host_allocate = symbol<AllocateHost>(api->cuda, "cuMemAllocHost_v2");
        api->host_free = symbol<FreeHost>(api->cuda, "cuMemFreeHost");
        api->caps = symbol<tcuvidGetDecoderCaps*>(api->cuvid, "cuvidGetDecoderCaps");
        api->parser_create = symbol<tcuvidCreateVideoParser*>(api->cuvid, "cuvidCreateVideoParser");
        api->parse = symbol<tcuvidParseVideoData*>(api->cuvid, "cuvidParseVideoData");
        api->parser_destroy = symbol<tcuvidDestroyVideoParser*>(api->cuvid, "cuvidDestroyVideoParser");
        api->decoder_create = symbol<tcuvidCreateDecoder*>(api->cuvid, "cuvidCreateDecoder");
        api->decoder_destroy = symbol<tcuvidDestroyDecoder*>(api->cuvid, "cuvidDestroyDecoder");
        api->decoder_reconfigure = symbol<tcuvidReconfigureDecoder*>(api->cuvid, "cuvidReconfigureDecoder");
        api->decode = symbol<tcuvidDecodePicture*>(api->cuvid, "cuvidDecodePicture");
        api->decode_status = symbol<tcuvidGetDecodeStatus*>(api->cuvid, "cuvidGetDecodeStatus");
        api->map = symbol<tcuvidMapVideoFrame64*>(api->cuvid, "cuvidMapVideoFrame64");
        api->unmap = symbol<tcuvidUnmapVideoFrame64*>(api->cuvid, "cuvidUnmapVideoFrame64");
        if (!api->init || !api->device_count || !api->device_get || !api->context_create || !api->context_push ||
            !api->context_pop || !api->context_destroy || !api->copy || !api->caps || !api->parser_create ||
            !api->parse || !api->parser_destroy || !api->decoder_create || !api->decoder_destroy || !api->decode ||
            !api->map || !api->unmap || api->init(0) != CUDA_SUCCESS)
            return nullptr;
        return api;
    }

    std::optional<cudaVideoCodec> nvdec_codec(const webrtc::SdpVideoFormat& format) {
        if (absl::EqualsIgnoreCase(format.name, "H264"))
            return cudaVideoCodec_H264;
        if (absl::EqualsIgnoreCase(format.name, "AV1")) {
            const auto profile = format.parameters.find("profile");
            if (profile == format.parameters.end() || profile->second == "0")
                return cudaVideoCodec_AV1;
        }
        return std::nullopt;
    }

    bool nvdec_adapter(const HardwareDevice& hardware) {
#if defined(_WIN32)
        return (hardware.backend == HardwareBackend::Nvenc || hardware.backend == HardwareBackend::MediaFoundation) &&
               hardware.d3d && hardware.d3d->vendor == kNvidiaVendor;
#else
        return hardware.backend == HardwareBackend::Nvenc;
#endif
    }

    std::optional<CUdevice> nvdec_device(const NvdecApi& api, const HardwareDevice& hardware) {
        if (!nvdec_adapter(hardware))
            return std::nullopt;
#if defined(_WIN32)
        if (!api.device_luid)
            return std::nullopt;
        int count{};
        if (api.device_count(&count) != CUDA_SUCCESS)
            return std::nullopt;
        for (int ordinal = 0; ordinal < count; ++ordinal) {
            CUdevice device{};
            char luid[sizeof(LUID)]{};
            unsigned int node_mask{};
            if (api.device_get(&device, ordinal) == CUDA_SUCCESS &&
                api.device_luid(luid, &node_mask, device) == CUDA_SUCCESS &&
                std::memcmp(luid, &hardware.d3d->luid, sizeof(LUID)) == 0)
                return device;
        }
        return std::nullopt;
#else
        CUdevice device{};
        return api.device_get(&device, hardware.device.ordinal) == CUDA_SUCCESS ? std::optional(device) : std::nullopt;
#endif
    }

    CUVIDDECODECAPS nvdec_caps(const NvdecApi& api, cudaVideoCodec codec) {
        CUVIDDECODECAPS caps{};
        caps.eCodecType = codec;
        caps.eChromaFormat = cudaVideoChromaFormat_420;
        if (api.caps(&caps) != CUDA_SUCCESS)
            return {};
        return caps;
    }

    const char* nvdec_rejection(const CUVIDDECODECAPS& caps, int width, int height) {
        if (!caps.bIsSupported)
            return "hardware_support";
        if (!(caps.nOutputFormatMask & (1u << cudaVideoSurfaceFormat_NV12)))
            return "output_format";
        if (width == 0 && height == 0)
            return nullptr;
        if (width < caps.nMinWidth || height < caps.nMinHeight)
            return "min_dimensions";
        if (static_cast<unsigned>(width) > caps.nMaxWidth || static_cast<unsigned>(height) > caps.nMaxHeight)
            return "max_dimensions";
        if (((static_cast<uint64_t>(width) + 15) / 16) * ((static_cast<uint64_t>(height) + 15) / 16) > caps.nMaxMBCount)
            return "macroblocks";
        return nullptr;
    }

    bool nvdec_decodes(const HardwareDevice& hardware,
                       const webrtc::SdpVideoFormat& format,
                       std::optional<webrtc::Resolution> resolution) {
        const auto codec = nvdec_codec(format);
        if (!codec || !nvdec_adapter(hardware))
            return false;
        const auto api = load_nvdec_api();
        const auto device = api ? nvdec_device(*api, hardware) : std::nullopt;
        if (!device)
            return false;
        CUcontext context{};
        if (api->context_create(&context, CU_CTX_SCHED_BLOCKING_SYNC, *device) != CUDA_SUCCESS)
            return false;
        const auto caps = nvdec_caps(*api, *codec);
        CUcontext previous{};
        api->context_pop(&previous);
        api->context_destroy(context);
        return resolution ? supports(caps, resolution->width, resolution->height) : supports(caps);
    }
} // namespace driscord::media::detail
