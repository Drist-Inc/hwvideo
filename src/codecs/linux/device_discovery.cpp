#include "hwvideo/backends.hpp"
#include "hwvideo/device_discovery.hpp"

#include <iterator>

namespace hwvideo {
    namespace detail {
        void append_platform_encoders(std::vector<VideoEncoderInfo>& result, const NvencLoader& load, bool h264) {
            if (load) {
                if (auto api = load()) {
                    for (const auto& device : find_nvenc_devices(*api))
                        result.push_back({"nvenc:" + std::to_string(device.ordinal),
                                          nvenc_device_name(*api, device.ordinal) + nvenc_label(device),
                                          true,
                                          {}});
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

    std::expected<HardwareDevice, std::string> probe_auto(const NvencLoader& load, bool h264) {
        auto found = probe_device(load, "nvenc");
        if (found || !h264)
            return found;

        for (const auto& encoder : platform_h264_encoders()) {
            if (encoder.available)
                return probe_device(load, encoder.id);
        }

        return std::unexpected(found.error() + "; no usable VA-API H.264 encoder");
    }

} // namespace hwvideo
