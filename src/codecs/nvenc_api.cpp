#include "media/video/codecs/nvenc_api.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <dlfcn.h>
#endif

namespace driscord::media::detail {
    namespace {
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

        template<typename T>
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
    } // namespace

    std::expected<std::shared_ptr<NvencApi>, std::string> load_nvenc_api(const char* encode_library) {
        auto api = std::make_shared<NvencApi>();
#if defined(_WIN32)
        api->encode_library = open_library(encode_library ? encode_library : "nvEncodeAPI64.dll");
        api->cuda_library = open_library("nvcuda.dll");
#else
        api->encode_library = open_library(encode_library ? encode_library : "libnvidia-encode.so.1");
        api->cuda_library = open_library("libcuda.so.1");
#endif
        if (!api->encode_library)
            return std::unexpected("NVENC library unavailable");
        if (!api->cuda_library)
            return std::unexpected("CUDA driver library unavailable");
        auto version =
            symbol<NVENCSTATUS(NVENCAPI*)(uint32_t*)>(api->encode_library, "NvEncodeAPIGetMaxSupportedVersion");
        auto create = symbol<NVENCSTATUS(NVENCAPI*)(NV_ENCODE_API_FUNCTION_LIST*)>(api->encode_library,
                                                                                   "NvEncodeAPICreateInstance");
        uint32_t supported{};
        if (!version || !create)
            return std::unexpected("NVENC library entry points unavailable");
        const auto status = version(&supported);
        if (status != NV_ENC_SUCCESS)
            return std::unexpected("NvEncodeAPIGetMaxSupportedVersion failed: " + std::to_string(status));
        if (supported < ((NVENCAPI_MAJOR_VERSION << 4) | NVENCAPI_MINOR_VERSION))
            return std::unexpected("NVENC API 12.2 requires a newer NVIDIA driver");
        api->functions.version = NV_ENCODE_API_FUNCTION_LIST_VER;
        if (create(&api->functions) != NV_ENC_SUCCESS)
            return std::unexpected("NvEncodeAPICreateInstance failed");
        auto& f = api->functions;
        if (!f.nvEncOpenEncodeSessionEx || !f.nvEncGetEncodeGUIDCount || !f.nvEncGetEncodeGUIDs ||
            !f.nvEncGetEncodeCaps || !f.nvEncGetInputFormatCount || !f.nvEncGetInputFormats ||
            !f.nvEncGetEncodePresetConfigEx || !f.nvEncInitializeEncoder || !f.nvEncCreateInputBuffer ||
            !f.nvEncDestroyInputBuffer || !f.nvEncLockInputBuffer || !f.nvEncUnlockInputBuffer ||
            !f.nvEncCreateBitstreamBuffer || !f.nvEncDestroyBitstreamBuffer || !f.nvEncEncodePicture ||
            !f.nvEncLockBitstream || !f.nvEncUnlockBitstream || !f.nvEncReconfigureEncoder || !f.nvEncDestroyEncoder)
            return std::unexpected("NVENC function table incomplete");
        api->init = symbol<tcuInit*>(api->cuda_library, "cuInit");
        api->device_count = symbol<tcuDeviceGetCount*>(api->cuda_library, "cuDeviceGetCount");
        api->device_get = symbol<tcuDeviceGet*>(api->cuda_library, "cuDeviceGet");
        api->context_create = symbol<tcuCtxCreate_v2*>(api->cuda_library, "cuCtxCreate_v2");
        api->context_pop = symbol<tcuCtxPopCurrent_v2*>(api->cuda_library, "cuCtxPopCurrent_v2");
        api->context_destroy = symbol<tcuCtxDestroy_v2*>(api->cuda_library, "cuCtxDestroy_v2");
        if (!api->init || !api->device_count || !api->device_get || !api->context_create || !api->context_pop ||
            !api->context_destroy)
            return std::unexpected("CUDA driver function table incomplete");
        return api;
    }

    NvencSession::NvencSession(std::shared_ptr<NvencApi> api)
        : api_(std::move(api)) {}
    NvencSession::~NvencSession() { close(); }
    void* NvencSession::handle() const { return encoder_; }

    void NvencSession::close() {
        if (encoder_)
            api_->functions.nvEncDestroyEncoder(std::exchange(encoder_, nullptr));
        if (context_)
            api_->context_destroy(std::exchange(context_, nullptr));
    }

    std::expected<void, std::string> NvencSession::open(int ordinal) {
        close();
        CUdevice device{};
        if (api_->device_get(&device, ordinal) != CUDA_SUCCESS ||
            api_->context_create(&context_, CU_CTX_SCHED_BLOCKING_SYNC, device) != CUDA_SUCCESS)
            return std::unexpected("CUDA context creation failed");
        CUcontext popped{};
        if (api_->context_pop(&popped) != CUDA_SUCCESS) {
            close();
            return std::unexpected("CUDA context detach failed");
        }
        NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS params{};
        params.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
        params.apiVersion = NVENCAPI_VERSION;
        params.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
        params.device = context_;
        const auto status = api_->functions.nvEncOpenEncodeSessionEx(&params, &encoder_);
        if (status != NV_ENC_SUCCESS) {
            close();
            return std::unexpected("NvEncOpenEncodeSessionEx failed: " + std::to_string(status));
        }
        return {};
    }

    std::expected<NvencDevice, std::string> find_nvenc_av1_device(const std::shared_ptr<NvencApi>& api) {
        if (!api)
            return std::unexpected("NVENC unavailable");
        int count{};
        if (api->init(0) != CUDA_SUCCESS || api->device_count(&count) != CUDA_SUCCESS || count <= 0)
            return std::unexpected("No usable NVIDIA CUDA device");
        std::string reason = "No NVIDIA device supports AV1 with NV12 input";
        const auto& f = api->functions;
        for (int ordinal = 0; ordinal < count; ++ordinal) {
            NvencSession session(api);
            if (auto opened = session.open(ordinal); !opened) {
                reason = opened.error();
                continue;
            }
            uint32_t size{};
            if (f.nvEncGetEncodeGUIDCount(session.handle(), &size) != NV_ENC_SUCCESS)
                continue;
            std::vector<GUID> guids(size);
            if (f.nvEncGetEncodeGUIDs(session.handle(), guids.data(), size, &size) != NV_ENC_SUCCESS ||
                std::ranges::none_of(guids, [](const GUID& guid) {
                    return std::memcmp(&guid, &NV_ENC_CODEC_AV1_GUID, sizeof(GUID)) == 0;
                }))
                continue;
            if (f.nvEncGetInputFormatCount(session.handle(), NV_ENC_CODEC_AV1_GUID, &size) != NV_ENC_SUCCESS)
                continue;
            std::vector<NV_ENC_BUFFER_FORMAT> formats(size);
            if (f.nvEncGetInputFormats(session.handle(), NV_ENC_CODEC_AV1_GUID, formats.data(), size, &size) !=
                    NV_ENC_SUCCESS ||
                std::ranges::find(formats, NV_ENC_BUFFER_FORMAT_NV12) == formats.end())
                continue;
            NvencDevice device{ordinal, 0, 0};
            NV_ENC_CAPS_PARAM cap{};
            cap.version = NV_ENC_CAPS_PARAM_VER;
            cap.capsToQuery = NV_ENC_CAPS_WIDTH_MAX;
            if (f.nvEncGetEncodeCaps(session.handle(), NV_ENC_CODEC_AV1_GUID, &cap, &device.max_width) !=
                NV_ENC_SUCCESS)
                continue;
            cap.capsToQuery = NV_ENC_CAPS_HEIGHT_MAX;
            if (f.nvEncGetEncodeCaps(session.handle(), NV_ENC_CODEC_AV1_GUID, &cap, &device.max_height) !=
                NV_ENC_SUCCESS)
                continue;
            return device;
        }
        return std::unexpected(reason);
    }
} // namespace driscord::media::detail
