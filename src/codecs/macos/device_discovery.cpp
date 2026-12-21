#include "hwvideo/backends.hpp"
#include "hwvideo/device_discovery.hpp"

#include <iterator>

namespace hwvideo {
    namespace detail {
        void append_platform_encoders(std::vector<VideoEncoderInfo>& result, const NvencLoader&, bool h264) {
            if (!h264)
                return;

            auto platform = platform_h264_encoders();
            result.insert(result.end(),
                          std::make_move_iterator(platform.begin()),
                          std::make_move_iterator(platform.end()));
        }
    } // namespace detail

    std::expected<HardwareDevice, std::string> probe_auto(const NvencLoader& load, bool h264) {
        if (h264) {
            for (const auto& encoder : platform_h264_encoders()) {
                if (encoder.available)
                    return probe_device(load, encoder.id);
            }
        }

        return std::unexpected("No hardware encoder found");
    }

} // namespace hwvideo
