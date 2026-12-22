#pragma once

#include "hwvideo/adapter_choice.hpp"
#include "hwvideo/nvenc_api.hpp"
#include "hwvideo/platform/windows_d3d11.hpp"

#include <mfidl.h>
#include <wrl/client.h>

#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace hwvideo::detail {

    struct HardwareAdapter {
        std::shared_ptr<D3dDevice> d3d;
        HardwareBackend backend = HardwareBackend::Nvenc;
        NvencDevice nvenc;
        std::string mft_name;
    };

    [[nodiscard]] std::string activate_friendly_name(IMFActivate* activate,
                                                     std::string fallback = "hardware H.264 encoder");
    [[nodiscard]] Microsoft::WRL::ComPtr<IMFActivate> hardware_h264_activate(const LUID& luid);
    [[nodiscard]] std::vector<Microsoft::WRL::ComPtr<IMFActivate>> hardware_h264_activates(const LUID& luid);
    [[nodiscard]] std::expected<void, std::string> probe_hardware_h264(const LUID& luid);
    [[nodiscard]] std::vector<HardwareAdapter> enumerate_hardware_adapters(const std::shared_ptr<NvencApi>& nvenc);
    [[nodiscard]] std::expected<HardwareAdapter, std::string>
    select_hardware_adapter(const std::shared_ptr<NvencApi>& nvenc,
                            std::optional<HardwareBackend> preferred = std::nullopt,
                            std::optional<int64_t> luid = std::nullopt,
                            std::optional<std::string_view> persistent_id = std::nullopt);

} // namespace hwvideo::detail
