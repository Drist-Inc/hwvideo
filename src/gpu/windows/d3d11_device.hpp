#pragma once

#include <d3d11.h>
#include <wrl/client.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace driscord::media::detail {

    struct D3dDevice {
        D3dDevice() = default;
        ~D3dDevice();
        D3dDevice(const D3dDevice&) = delete;
        D3dDevice& operator=(const D3dDevice&) = delete;

        Microsoft::WRL::ComPtr<ID3D11Device> device;
        uint32_t vendor = 0;
        LUID luid{};
        std::string name;
        std::string id;
        bool media_foundation_started = false;
    };

    void ensure_com_mta();
    std::string wide_to_utf8(const wchar_t* text);
    int64_t luid_value(const LUID& luid);
    std::vector<std::shared_ptr<D3dDevice>> enumerate_d3d_devices();
    [[nodiscard]] Microsoft::WRL::ComPtr<ID3D11Device> create_d3d_device(int64_t luid);
    [[nodiscard]] int64_t device_luid(ID3D11Device& device);
    [[nodiscard]] bool raise_gpu_priority(const D3dDevice& d3d);
    void restore_gpu_priority();

} // namespace driscord::media::detail
