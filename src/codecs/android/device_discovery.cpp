#include "media/video/codecs/device_discovery.hpp"

namespace driscord::media::detail {
    void append_platform_encoders(std::vector<VideoEncoderInfo>&, const NvencLoader&, bool) {}

    std::expected<HardwareDevice, std::string>
    probe_platform_device(const NvencLoader&, const std::string&, VideoEncodingMode) {
        return std::unexpected("Hardware video encoding is unavailable on Android");
    }

    std::expected<HardwareDevice, std::string> probe_auto(const NvencLoader&, bool) {
        return std::unexpected("Hardware video encoding is unavailable on Android");
    }
} // namespace driscord::media::detail
