#pragma once

#include "media/video/codecs/nvenc_api.hpp"
#include "media/video/gpu/adapter_choice.hpp"

#include <d3d11.h>
#include <mfidl.h>
#include <wrl/client.h>

#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>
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

    struct HardwareAdapter {
        std::shared_ptr<D3dDevice> d3d;
        HardwareBackend backend = HardwareBackend::Nvenc;
        NvencDevice nvenc;
        std::string mft_name;
    };

    void ensure_com_mta();
    std::string wide_to_utf8(const wchar_t* text);
    int64_t luid_value(const LUID& luid);
    Microsoft::WRL::ComPtr<IMFActivate> hardware_h264_activate(const LUID& luid);
    std::vector<Microsoft::WRL::ComPtr<IMFActivate>> hardware_h264_activates(const LUID& luid);
    std::expected<void, std::string> probe_hardware_h264(const LUID& luid);
    std::vector<HardwareAdapter> enumerate_hardware_adapters(const std::shared_ptr<NvencApi>& nvenc);
    std::expected<HardwareAdapter, std::string>
    select_hardware_adapter(const std::shared_ptr<NvencApi>& nvenc,
                            std::optional<HardwareBackend> preferred = std::nullopt,
                            std::optional<int64_t> luid = std::nullopt,
                            std::optional<std::string_view> persistent_id = std::nullopt);

} // namespace driscord::media::detail
