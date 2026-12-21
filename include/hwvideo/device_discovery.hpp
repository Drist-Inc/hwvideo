#pragma once

#include "hwvideo/adapter_choice.hpp"
#include "hwvideo/nvenc_api.hpp"
#include "hwvideo/types.hpp"

#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace hwvideo {

    struct D3dDevice;

    enum class VideoEncodingMode : uint8_t
    {
        Software,
        Nvenc,
        WindowsH264,
        Vaapi,
        VideoToolbox,
    };

    struct HardwareDevice {
        std::shared_ptr<NvencApi> nvenc;
        NvencDevice device;
        std::shared_ptr<D3dDevice> d3d;
        HardwareBackend backend = HardwareBackend::Nvenc;
        std::string mft_name;
        std::string selection_id;
        std::string name;
    };

    using NvencLoader = std::function<std::expected<std::shared_ptr<NvencApi>, std::string>()>;

    [[nodiscard]] std::optional<VideoEncodingMode> encoding_mode(std::string_view id);
    [[nodiscard]] std::vector<VideoEncoderInfo> default_encoders();
    [[nodiscard]] std::string nvenc_label(const NvencDevice& device);
    [[nodiscard]] std::vector<VideoEncoderInfo> discover_encoders(const NvencLoader& load, bool h264);
    [[nodiscard]] std::expected<HardwareDevice, std::string> probe_device(const NvencLoader& load,
                                                                          const std::string& id);
    [[nodiscard]] std::expected<HardwareDevice, std::string> probe_auto(const NvencLoader& load, bool h264);

    namespace detail {
        void append_platform_encoders(std::vector<VideoEncoderInfo>& result, const NvencLoader& load, bool h264);
        std::expected<HardwareDevice, std::string>
        probe_platform_device(const NvencLoader& load, const std::string& id, VideoEncodingMode mode);
        std::expected<HardwareDevice, std::string> probe_nvenc_device(const NvencLoader& load, const std::string& id);
    } // namespace detail

} // namespace hwvideo
