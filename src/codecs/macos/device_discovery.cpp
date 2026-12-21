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

    std::expected<HardwareDevice, std::string> probe_auto_for(const NvencLoader&, VideoCodec codec) {
        if (codec != VideoCodec::H264)
            return std::unexpected("No hardware AV1 encoder available on macOS");

        // Reuse the already-probed encoder list directly to avoid opening VideoToolbox sessions twice.
        for (const auto& encoder : platform_h264_encoders()) {
            if (encoder.available) {
                return HardwareDevice{
                    .nvenc = nullptr,
                    .device = {},
                    .d3d = nullptr,
                    .backend = HardwareBackend::VideoToolbox,
                    .mft_name = {},
                    .selection_id = encoder.id,
                    .name = encoder.name,
                };
            }
        }

        return std::unexpected("No hardware encoder found");
    }

} // namespace hwvideo
