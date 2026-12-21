#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#if defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC
#include <ffnvcodec/dynlink_cuda.h>
#include <ffnvcodec/nvEncodeAPI.h>
#endif

namespace hwvideo {

    struct NvencCodecSupport {
        bool supported = false;
        int max_width = 0;
        int max_height = 0;
    };

    struct NvencDevice {
        int ordinal = -1;
        NvencCodecSupport av1;
        NvencCodecSupport h264;
    };

    struct NvencError {
        std::string message;
        int status = 0;
    };

#if defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC
    struct NvencApi {
        std::shared_ptr<void> encode_library;
        std::shared_ptr<void> cuda_library;
        NVENCSTATUS(NVENCAPI* create_instance)(NV_ENCODE_API_FUNCTION_LIST*) = nullptr;
        NV_ENCODE_API_FUNCTION_LIST functions{};
        tcuInit* init = nullptr;
        tcuDeviceGetCount* device_count = nullptr;
        tcuDeviceGet* device_get = nullptr;
        tcuDeviceGetName* device_name = nullptr;
        tcuDevicePrimaryCtxSetFlags* primary_set_flags = nullptr;
        tcuDevicePrimaryCtxRetain* primary_retain = nullptr;
        tcuDevicePrimaryCtxRelease* primary_release = nullptr;
        tcuCtxPushCurrent_v2* context_push = nullptr;
        tcuCtxPopCurrent_v2* context_pop = nullptr;
    };

    class NvencSession {
    public:
        explicit NvencSession(std::shared_ptr<NvencApi> api);
        ~NvencSession();
        NvencSession(const NvencSession&) = delete;
        NvencSession& operator=(const NvencSession&) = delete;

        std::expected<void, NvencError> open(int ordinal, void* d3d11_device = nullptr);
        void close();
        [[nodiscard]] void* handle() const;
        [[nodiscard]] const NV_ENCODE_API_FUNCTION_LIST& functions() const;

        class Current {
        public:
            explicit Current(const NvencSession& session);
            ~Current();
            Current(const Current&) = delete;
            Current& operator=(const Current&) = delete;
            [[nodiscard]] bool entered() const;

        private:
            enum class State
            {
                Unneeded,
                Pushed,
                Failed,
            };
            const NvencApi& api_;
            State state_;
        };

    private:
        std::shared_ptr<NvencApi> api_;
        NV_ENCODE_API_FUNCTION_LIST functions_{};
        CUdevice device_{};
        CUcontext context_{};
        void* encoder_{};
    };
#else
    struct NvencApi {};
#endif

    [[nodiscard]] std::expected<std::shared_ptr<NvencApi>, std::string>
    load_nvenc_api(const char* encode_library = nullptr);
    [[nodiscard]] std::expected<NvencDevice, std::string> find_nvenc_device(const std::shared_ptr<NvencApi>& api,
                                                                            void* d3d11_device = nullptr,
                                                                            std::optional<int> ordinal = std::nullopt);
    [[nodiscard]] std::vector<NvencDevice> find_nvenc_devices(const std::shared_ptr<NvencApi>& api);
    [[nodiscard]] std::string nvenc_device_name(const std::shared_ptr<NvencApi>& api, int ordinal);

} // namespace hwvideo
