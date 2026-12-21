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

        [[nodiscard]] bool supports(VideoCodec codec) const noexcept {
            switch (backend) {
                case HardwareBackend::Nvenc:
                    return codec == VideoCodec::Av1 ? device.av1.supported : device.h264.supported;
                case HardwareBackend::MediaFoundation:
                case HardwareBackend::Vaapi:
                case HardwareBackend::VideoToolbox:
                    return codec == VideoCodec::H264;
            }
            return false;
        }
    };

    using NvencLoader = std::function<std::expected<std::shared_ptr<NvencApi>, std::string>()>;

    [[nodiscard]] std::optional<VideoEncodingMode> encoding_mode(std::string_view id);
    [[nodiscard]] std::vector<VideoEncoderInfo> default_encoders();
    [[nodiscard]] std::string nvenc_label(const NvencDevice& device);
    [[nodiscard]] std::vector<VideoEncoderInfo> discover_encoders(const NvencLoader& load, bool h264);
    [[nodiscard]] std::expected<HardwareDevice, std::string> probe_device(const NvencLoader& load,
                                                                          const std::string& id);
    // Automatically probes the best available hardware encoder.
    // When `allow_h264` is false, only AV1-capable hardware devices are returned.
    [[nodiscard]] std::expected<HardwareDevice, std::string> probe_auto(const NvencLoader& load, bool allow_h264);
    // Codec-explicit automatic probe.
    [[nodiscard]] std::expected<HardwareDevice, std::string> probe_auto_for(const NvencLoader& load, VideoCodec codec);

    namespace detail {
        void append_platform_encoders(std::vector<VideoEncoderInfo>& result, const NvencLoader& load, bool h264);
        std::expected<HardwareDevice, std::string>
        probe_platform_device(const NvencLoader& load, const std::string& id, VideoEncodingMode mode);
        std::expected<HardwareDevice, std::string> probe_nvenc_device(const NvencLoader& load, const std::string& id);
    } // namespace detail

} // namespace hwvideo
