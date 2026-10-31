#pragma once

#include "media/video/codecs/adapter_choice.hpp"
#include "media/video/codecs/nvenc_api.hpp"
#include "media/video/gpu/windows/d3d11_device.hpp"

#include <mfidl.h>
#include <wrl/client.h>

#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace driscord::media::detail {

    struct HardwareAdapter {
        std::shared_ptr<D3dDevice> d3d;
        HardwareBackend backend = HardwareBackend::Nvenc;
        NvencDevice nvenc;
        std::string mft_name;
    };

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
