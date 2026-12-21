#include "hwvideo/nvenc_api.hpp"
#include "hwvideo/log.hpp"

#if defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC

#include <algorithm>
#include <bit>
#include <cstring>
#include <optional>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <dlfcn.h>
#endif

namespace hwvideo {
    namespace {
        std::shared_ptr<void> open_library(const char* name) {
            void* handle = nullptr;
#if defined(_WIN32)
            handle = LoadLibraryExA(name, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
#elif defined(__linux__)
            handle = dlopen(name, RTLD_NOW | RTLD_LOCAL);
#else
            (void) name;
#endif
            return {handle, [](void* library) {
#if defined(_WIN32)
                        if (library)
                            FreeLibrary(static_cast<HMODULE>(library));
#elif defined(__linux__)
                        if (library)
                            dlclose(library);
#else
                        (void) library;
#endif
                    }};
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

        bool complete_functions(const NV_ENCODE_API_FUNCTION_LIST& f) {
            return f.nvEncOpenEncodeSessionEx && f.nvEncGetEncodeGUIDCount && f.nvEncGetEncodeGUIDs &&
                   f.nvEncGetEncodeCaps && f.nvEncGetInputFormatCount && f.nvEncGetInputFormats &&
                   f.nvEncGetEncodePresetConfigEx && f.nvEncInitializeEncoder && f.nvEncCreateInputBuffer &&
                   f.nvEncDestroyInputBuffer && f.nvEncLockInputBuffer && f.nvEncUnlockInputBuffer &&
                   f.nvEncCreateBitstreamBuffer && f.nvEncDestroyBitstreamBuffer && f.nvEncEncodePicture &&
                   f.nvEncLockBitstream && f.nvEncUnlockBitstream && f.nvEncReconfigureEncoder && f.nvEncDestroyEncoder;
        }
    } // namespace

    std::expected<std::shared_ptr<NvencApi>, std::string> load_nvenc_api(const char* encode_library) {
        auto api = std::make_shared<NvencApi>();
#if defined(_WIN32)
        api->encode_library = open_library(encode_library ? encode_library : "nvEncodeAPI64.dll");
#else
        api->encode_library = open_library(encode_library ? encode_library : "libnvidia-encode.so.1");
        api->cuda_library = open_library("libcuda.so.1");
#endif
        if (!api->encode_library)
            return std::unexpected("NVENC library unavailable");
#if !defined(_WIN32)
        if (!api->cuda_library)
            return std::unexpected("CUDA driver library unavailable");
#endif
        auto version =
            symbol<NVENCSTATUS(NVENCAPI*)(uint32_t*)>(api->encode_library, "NvEncodeAPIGetMaxSupportedVersion");
        api->create_instance =
            symbol<NVENCSTATUS(NVENCAPI*)(NV_ENCODE_API_FUNCTION_LIST*)>(api->encode_library,
                                                                         "NvEncodeAPICreateInstance");
        uint32_t supported{};
        if (!version || !api->create_instance)
            return std::unexpected("NVENC library entry points unavailable");
        const auto status = version(&supported);
        if (status != NV_ENC_SUCCESS)
            return std::unexpected("NvEncodeAPIGetMaxSupportedVersion failed: " + std::to_string(status));
        if (supported < ((NVENCAPI_MAJOR_VERSION << 4) | NVENCAPI_MINOR_VERSION))
            return std::unexpected("NVENC API " + std::to_string(NVENCAPI_MAJOR_VERSION) + "." +
                                   std::to_string(NVENCAPI_MINOR_VERSION) + " requires a newer NVIDIA driver");
        api->functions.version = NV_ENCODE_API_FUNCTION_LIST_VER;
        if (api->create_instance(&api->functions) != NV_ENC_SUCCESS)
            return std::unexpected("NvEncodeAPICreateInstance failed");
        if (!complete_functions(api->functions))
            return std::unexpected("NVENC function table incomplete");
#if !defined(_WIN32)
        api->init = symbol<tcuInit*>(api->cuda_library, "cuInit");
        api->device_count = symbol<tcuDeviceGetCount*>(api->cuda_library, "cuDeviceGetCount");
        api->device_get = symbol<tcuDeviceGet*>(api->cuda_library, "cuDeviceGet");
        api->device_name = symbol<tcuDeviceGetName*>(api->cuda_library, "cuDeviceGetName");
        api->primary_set_flags = symbol<tcuDevicePrimaryCtxSetFlags*>(api->cuda_library, "cuDevicePrimaryCtxSetFlags");
        api->primary_retain = symbol<tcuDevicePrimaryCtxRetain*>(api->cuda_library, "cuDevicePrimaryCtxRetain");
        api->primary_release = symbol<tcuDevicePrimaryCtxRelease*>(api->cuda_library, "cuDevicePrimaryCtxRelease");
        api->context_push = symbol<tcuCtxPushCurrent_v2*>(api->cuda_library, "cuCtxPushCurrent_v2");
        api->context_pop = symbol<tcuCtxPopCurrent_v2*>(api->cuda_library, "cuCtxPopCurrent_v2");
        if (!api->init || !api->device_count || !api->device_get || !api->primary_set_flags || !api->primary_retain ||
            !api->primary_release || !api->context_push || !api->context_pop)
            return std::unexpected("CUDA driver function table incomplete");
#endif
        return api;
    }

    NvencSession::NvencSession(std::shared_ptr<NvencApi> api)
        : api_(std::move(api))
        , functions_(api_->functions) {}
    NvencSession::~NvencSession() { close(); }
    void* NvencSession::handle() const { return encoder_; }
    const NV_ENCODE_API_FUNCTION_LIST& NvencSession::functions() const { return functions_; }

    void NvencSession::close() {
        if (encoder_) {
            const Current current(*this);
            functions_.nvEncDestroyEncoder(std::exchange(encoder_, nullptr));
        }
        if (context_) {
            context_ = nullptr;
            api_->primary_release(device_);
        }
    }

    NvencSession::Current::Current(const NvencSession& session)
        : api_(*session.api_)
        , state_(!session.context_                                              ? State::Unneeded
                 : session.api_->context_push(session.context_) == CUDA_SUCCESS ? State::Pushed
                                                                                : State::Failed) {}

    NvencSession::Current::~Current() {
        CUcontext popped{};
        switch (state_) {
            case State::Pushed:
                api_.context_pop(&popped);
                return;
            case State::Unneeded:
            case State::Failed:
                return;
        }
        HWVIDEO_LOG_ERROR() << "NvencSession::Current: no state " << static_cast<int>(state_);
    }

    bool NvencSession::Current::entered() const { return state_ != State::Failed; }

    std::expected<void, NvencError> NvencSession::open(int ordinal, void* d3d11_device) {
        close();
        NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS params{};
        params.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
        params.apiVersion = NVENCAPI_VERSION;
#if defined(_WIN32)
        (void) ordinal;
        if (!d3d11_device)
            return std::unexpected(NvencError{"Direct3D 11 device missing", NV_ENC_ERR_INVALID_PTR});
        params.deviceType = NV_ENC_DEVICE_TYPE_DIRECTX;
        params.device = d3d11_device;
#else
        (void) d3d11_device;
        if (api_->device_get(&device_, ordinal) != CUDA_SUCCESS)
            return std::unexpected(NvencError{"CUDA device unavailable", NV_ENC_ERR_GENERIC});
        api_->primary_set_flags(device_, CU_CTX_SCHED_BLOCKING_SYNC);
        CUcontext context{};
        if (api_->primary_retain(&context, device_) != CUDA_SUCCESS || !context)
            return std::unexpected(NvencError{"CUDA primary context unavailable", NV_ENC_ERR_GENERIC});
        context_ = context;
        params.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
        params.device = context_;
#endif
        auto status = functions_.nvEncOpenEncodeSessionEx(&params, &encoder_);
        if (status == NV_ENC_ERR_INVALID_VERSION && api_->create_instance) {
            if (encoder_)
                functions_.nvEncDestroyEncoder(std::exchange(encoder_, nullptr));
            // NVIDIA's Media Foundation MFT can initialize this DLL for another API version.
            // Refresh only this session's dispatch table, keeping shared and live sessions intact.
            NV_ENCODE_API_FUNCTION_LIST refreshed{};
            refreshed.version = NV_ENCODE_API_FUNCTION_LIST_VER;
            status = api_->create_instance(&refreshed);
            if (status != NV_ENC_SUCCESS) {
                close();
                return std::unexpected(
                    NvencError{"NvEncodeAPICreateInstance failed: " + std::to_string(status), status});
            }
            if (!complete_functions(refreshed)) {
                close();
                return std::unexpected(NvencError{"NVENC function table incomplete", NV_ENC_ERR_INVALID_VERSION});
            }
            functions_ = refreshed;
            status = functions_.nvEncOpenEncodeSessionEx(&params, &encoder_);
        }
        if (status != NV_ENC_SUCCESS) {
            close();
            return std::unexpected(NvencError{"NvEncOpenEncodeSessionEx failed: " + std::to_string(status), status});
        }
        return {};
    }

    namespace {
        std::expected<NvencCodecSupport, std::string> query_codec(const NV_ENCODE_API_FUNCTION_LIST& f,
                                                                  void* encoder,
                                                                  const std::vector<GUID>& guids,
                                                                  const GUID& codec) {
            if (std::ranges::none_of(guids, [&codec](const GUID& guid) {
                    return std::memcmp(&guid, &codec, sizeof(GUID)) == 0;
                }))
                return std::unexpected("codec not offered");
            uint32_t size{};
            if (f.nvEncGetInputFormatCount(encoder, codec, &size) != NV_ENC_SUCCESS)
                return std::unexpected("input formats unavailable");
            std::vector<NV_ENC_BUFFER_FORMAT> formats(size);
            if (f.nvEncGetInputFormats(encoder, codec, formats.data(), size, &size) != NV_ENC_SUCCESS ||
                std::ranges::find(formats, NV_ENC_BUFFER_FORMAT_NV12) == formats.end())
                return std::unexpected("NV12 input unavailable");
            NvencCodecSupport support{true, 0, 0};
            NV_ENC_CAPS_PARAM cap{};
            cap.version = NV_ENC_CAPS_PARAM_VER;
            cap.capsToQuery = NV_ENC_CAPS_WIDTH_MAX;
            if (f.nvEncGetEncodeCaps(encoder, codec, &cap, &support.max_width) != NV_ENC_SUCCESS)
                return std::unexpected("width limit unavailable");
            cap.capsToQuery = NV_ENC_CAPS_HEIGHT_MAX;
            if (f.nvEncGetEncodeCaps(encoder, codec, &cap, &support.max_height) != NV_ENC_SUCCESS)
                return std::unexpected("height limit unavailable");
            return support;
        }

        std::expected<NvencDevice, std::string>
        query_device(const std::shared_ptr<NvencApi>& api, int ordinal, void* d3d11_device, std::string& reason) {
            NvencSession session(api);
            if (auto opened = session.open(ordinal, d3d11_device); !opened) {
                reason = opened.error().message;
                return std::unexpected(reason);
            }
            const auto& f = session.functions();
            uint32_t size{};
            if (f.nvEncGetEncodeGUIDCount(session.handle(), &size) != NV_ENC_SUCCESS)
                return std::unexpected(reason);
            std::vector<GUID> guids(size);
            if (f.nvEncGetEncodeGUIDs(session.handle(), guids.data(), size, &size) != NV_ENC_SUCCESS)
                return std::unexpected(reason);
            NvencDevice device{ordinal, {}, {}};
            if (auto av1 = query_codec(f, session.handle(), guids, NV_ENC_CODEC_AV1_GUID))
                device.av1 = *av1;
            if (auto h264 = query_codec(f, session.handle(), guids, NV_ENC_CODEC_H264_GUID))
                device.h264 = *h264;
            if (!device.av1.supported && !device.h264.supported)
                return std::unexpected(reason);
            return device;
        }
    } // namespace

    std::expected<NvencDevice, std::string>
    find_nvenc_device(const std::shared_ptr<NvencApi>& api, void* d3d11_device, std::optional<int> ordinal) {
        if (!api)
            return std::unexpected("NVENC unavailable");
        std::string reason = "No NVIDIA device supports AV1 or H.264 with NV12 input";
#if defined(_WIN32)
        (void) ordinal;
        if (auto device = query_device(api, 0, d3d11_device, reason))
            return *device;
        return std::unexpected(reason);
#else
        (void) d3d11_device;
        int count{};
        if (api->init(0) != CUDA_SUCCESS || api->device_count(&count) != CUDA_SUCCESS || count <= 0)
            return std::unexpected("No usable NVIDIA CUDA device");
        if (ordinal) {
            if (*ordinal < 0 || *ordinal >= count)
                return std::unexpected("NVIDIA device is unavailable");
            return query_device(api, *ordinal, nullptr, reason);
        }
        std::optional<NvencDevice> h264_only;
        for (int idx = 0; idx < count; ++idx) {
            auto device = query_device(api, idx, nullptr, reason);
            if (!device)
                continue;
            if (device->av1.supported)
                return *device;
            if (!h264_only)
                h264_only = *device;
        }
        if (h264_only)
            return *h264_only;
        return std::unexpected(reason);
#endif
    }

    std::vector<NvencDevice> find_nvenc_devices(const std::shared_ptr<NvencApi>& api) {
        std::vector<NvencDevice> devices;
#if !defined(_WIN32)
        int count{};
        if (!api || !api->init || api->init(0) != CUDA_SUCCESS || api->device_count(&count) != CUDA_SUCCESS)
            return devices;
        std::string reason;
        for (int ordinal = 0; ordinal < count; ++ordinal) {
            if (auto device = query_device(api, ordinal, nullptr, reason))
                devices.push_back(*device);
        }
#else
        (void) api;
#endif
        return devices;
    }

    std::string nvenc_device_name(const std::shared_ptr<NvencApi>& api, int ordinal) {
        char name[256]{};
        CUdevice device{};
        if (api && api->device_name && api->device_get(&device, ordinal) == CUDA_SUCCESS &&
            api->device_name(name, sizeof(name), device) == CUDA_SUCCESS)
            return name;
        return "NVIDIA GPU " + std::to_string(ordinal);
    }

} // namespace hwvideo

#else

namespace hwvideo {

    std::expected<std::shared_ptr<NvencApi>, std::string> load_nvenc_api(const char*) {
        return std::unexpected("Built without nv-codec-headers (NVENC disabled)");
    }

    std::expected<NvencDevice, std::string>
    find_nvenc_device(const std::shared_ptr<NvencApi>&, void*, std::optional<int>) {
        return std::unexpected("Built without nv-codec-headers (NVENC disabled)");
    }

    std::vector<NvencDevice> find_nvenc_devices(const std::shared_ptr<NvencApi>&) { return {}; }

    std::string nvenc_device_name(const std::shared_ptr<NvencApi>&, int ordinal) {
        return "NVIDIA GPU " + std::to_string(ordinal);
    }

} // namespace hwvideo

#endif
