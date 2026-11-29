#include "media/video/codecs/device_discovery.hpp"
#include "media/video/codecs/platform_h264.hpp"

#include <algorithm>
#include <iterator>

namespace driscord::media::detail {
    void append_platform_encoders(std::vector<VideoEncoderInfo>& result, const NvencLoader& load, bool h264) {
        if (auto api = load()) {
            for (const auto& device : find_nvenc_devices(*api))
                result.push_back({"nvenc:" + std::to_string(device.ordinal),
                                  nvenc_device_name(*api, device.ordinal) + nvenc_label(device)});
        }

        if (h264) {
            auto platform = platform_h264_encoders();
            result.insert(result.end(),
                          std::make_move_iterator(platform.begin()),
                          std::make_move_iterator(platform.end()));
        }
    }

    std::expected<HardwareDevice, std::string>
    probe_platform_device(const NvencLoader& load, const std::string& id, VideoEncodingMode mode) {
        if (mode == VideoEncodingMode::Nvenc)
            return probe_nvenc_device(load, id);

        const auto encoders = platform_h264_encoders();
        const auto found = std::ranges::find(encoders, id, &VideoEncoderInfo::id);
        if (found == encoders.end())
            return std::unexpected("Selected hardware H.264 encoder is unavailable");

        return HardwareDevice{nullptr,
                              {},
                              nullptr,
                              mode == VideoEncodingMode::Vaapi ? HardwareBackend::Vaapi : HardwareBackend::VideoToolbox,
                              {},
                              id,
                              found->name};
    }

    std::expected<HardwareDevice, std::string> probe_auto(const NvencLoader& load, bool h264) {
        auto found = probe(load, "nvenc");
        if (found || !h264)
            return found;

        for (const auto& encoder : platform_h264_encoders()) {
            if (encoder.available)
                return probe(load, encoder.id);
        }

        return std::unexpected(found.error() + "; no usable VA-API H.264 encoder");
    }
} // namespace driscord::media::detail
