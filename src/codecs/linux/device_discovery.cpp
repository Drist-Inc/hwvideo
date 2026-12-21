#include "hwvideo/backends.hpp"
#include "hwvideo/device_discovery.hpp"

#include <iterator>

namespace hwvideo {
    namespace detail {
        void append_platform_encoders(std::vector<VideoEncoderInfo>& result, const NvencLoader& load, bool h264) {
            if (load) {
                if (auto api = load()) {
                    for (const auto& device : find_nvenc_devices(*api)) {
                        if (!h264 && !device.av1.supported)
                            continue;
                        result.push_back({"nvenc:" + std::to_string(device.ordinal),
                                          nvenc_device_name(*api, device.ordinal) + nvenc_label(device),
                                          true,
                                          {}});
                    }
                }
            }

            if (h264) {
                auto platform = platform_h264_encoders();
                result.insert(result.end(),
                              std::make_move_iterator(platform.begin()),
                              std::make_move_iterator(platform.end()));
            }
        }
    } // namespace detail

    std::expected<HardwareDevice, std::string> probe_auto_for(const NvencLoader& load, VideoCodec codec) {
        std::string nvenc_error = "NVENC loader unavailable";
        if (load) {
            if (auto api = load()) {
                for (const auto& device : find_nvenc_devices(*api)) {
                    const bool ok = codec == VideoCodec::Av1 ? device.av1.supported : device.h264.supported;
                    if (ok) {
                        return HardwareDevice{
                            .nvenc = *api,
                            .device = device,
                            .d3d = nullptr,
                            .backend = HardwareBackend::Nvenc,
                            .mft_name = {},
                            .selection_id = "nvenc:" + std::to_string(device.ordinal),
                            .name = nvenc_device_name(*api, device.ordinal),
                        };
                    }
                }
                nvenc_error = codec == VideoCodec::Av1 ? "No AV1-capable NVIDIA NVENC device found"
                                                       : "No H.264-capable NVIDIA NVENC device found";
            } else {
                nvenc_error = api.error();
            }
        }

        if (codec != VideoCodec::H264)
            return std::unexpected(nvenc_error);

        // Reuse the already-probed encoder list directly to avoid opening VA-API sessions twice.
        for (const auto& encoder : platform_h264_encoders()) {
            if (encoder.available) {
                return HardwareDevice{
                    .nvenc = nullptr,
                    .device = {},
                    .d3d = nullptr,
                    .backend = HardwareBackend::Vaapi,
                    .mft_name = {},
                    .selection_id = encoder.id,
                    .name = encoder.name,
                };
            }
        }

        return std::unexpected(nvenc_error + "; no usable VA-API H.264 encoder");
    }

} // namespace hwvideo
