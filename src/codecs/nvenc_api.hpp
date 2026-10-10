#pragma once

#include <ffnvcodec/dynlink_cuda.h>
#include <ffnvcodec/nvEncodeAPI.h>

#include <cstddef>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace driscord::media::detail {

    struct D3dDevice;

    struct NvencApi {
        NV_ENCODE_API_FUNCTION_LIST functions{};
        NVENCSTATUS(NVENCAPI* create_instance)(NV_ENCODE_API_FUNCTION_LIST*) {};
        tcuInit* init{};
        tcuDeviceGetCount* device_count{};
        tcuDeviceGet* device_get{};
        tcuDeviceGetName* device_name{};
        tcuCtxCreate_v2* context_create{};
        tcuCtxPopCurrent_v2* context_pop{};
        tcuCtxDestroy_v2* context_destroy{};
        std::shared_ptr<void> encode_library;
        std::shared_ptr<void> cuda_library;
    };

    std::expected<std::shared_ptr<NvencApi>, std::string> load_nvenc_api(const char* encode_library = nullptr);

    struct NvencError {
        std::string message;
        NVENCSTATUS status;
    };

    class NvencSession {
    public:
        explicit NvencSession(std::shared_ptr<NvencApi> api);
        ~NvencSession();
        NvencSession(const NvencSession&) = delete;
        NvencSession& operator=(const NvencSession&) = delete;
        std::expected<void, NvencError> open(int ordinal, void* d3d11_device = nullptr);
        void close();
        void* handle() const;
        const NV_ENCODE_API_FUNCTION_LIST& functions() const;

    private:
        std::shared_ptr<NvencApi> api_;
        NV_ENCODE_API_FUNCTION_LIST functions_{};
        CUcontext context_{};
        void* encoder_{};
    };

    struct NvencCodecSupport {
        bool supported = false;
        int max_width = 0;
        int max_height = 0;
    };

    struct NvencDevice {
        int ordinal = 0;
        NvencCodecSupport av1;
        NvencCodecSupport h264;
    };

    std::expected<NvencDevice, std::string> find_nvenc_device(const std::shared_ptr<NvencApi>& api,
                                                              void* d3d11_device = nullptr,
                                                              std::optional<int> ordinal = std::nullopt);
    std::vector<NvencDevice> find_nvenc_devices(const std::shared_ptr<NvencApi>& api);
    std::string nvenc_device_name(const std::shared_ptr<NvencApi>& api, int ordinal);

    void abandon_nvenc(std::shared_ptr<void> held);
    size_t abandoned_nvenc_count();

} // namespace driscord::media::detail
