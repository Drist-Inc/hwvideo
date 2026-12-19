#include "media/video/codecs/device_discovery.hpp"
#if !defined(_WIN32) && !defined(__ANDROID__)
#include "media/video/codecs/platform_h264.hpp"
#endif

#include <algorithm>
#include <charconv>

namespace driscord::media::detail {
    std::optional<VideoEncodingMode> encoding_mode(std::string_view id) {
        if (id == "software" || id == "auto")
            return VideoEncodingMode::Software;
        if (id == "nvenc" || id.starts_with("nvenc:"))
            return VideoEncodingMode::Nvenc;
        if (id == "mf" || id.starts_with("mf:"))
            return VideoEncodingMode::WindowsH264;
        if (id.starts_with("vaapi:"))
            return VideoEncodingMode::Vaapi;
        if (id.starts_with("videotoolbox:"))
            return VideoEncodingMode::VideoToolbox;

        return std::nullopt;
    }

    std::vector<VideoEncoderInfo> default_encoders() {
#if defined(__ANDROID__)
        return {{"auto", "Automatic"}, {"software", "CPU (software)"}};
#else
        return {{"auto", "Automatic (GPU first)"}, {"software", "CPU (software)"}};
#endif
    }

    std::string nvenc_label(const NvencDevice& device) {
        if (device.av1.supported && device.h264.supported)
            return " / NVENC (AV1, H.264)";
        return device.av1.supported ? " / NVENC (AV1)" : " / NVENC (H.264)";
    }

    std::vector<VideoEncoderInfo> discover(const NvencLoader& load, bool h264) {
        auto result = default_encoders();
        append_platform_encoders(result, load, h264);
        return result;
    }

    std::expected<HardwareDevice, std::string> probe(const NvencLoader& load, const std::string& id) {
        const auto mode = encoding_mode(id);
        if (!mode || *mode == VideoEncodingMode::Software)
            return std::unexpected("No hardware encoder selected");

        return probe_platform_device(load, id, *mode);
    }

#if !defined(__ANDROID__)
    std::expected<HardwareDevice, std::string> probe_nvenc_device(const NvencLoader& load, const std::string& id) {
        std::optional<int> ordinal;
        if (const auto separator = id.find(':'); separator != std::string::npos) {
            int value{};
            const auto end = id.data() + id.size();
            const auto result = std::from_chars(id.data() + separator + 1, end, value);
            if (result.ec != std::errc{} || result.ptr != end)
                return std::unexpected("Invalid NVIDIA GPU identifier");
            ordinal = value;
        }

        auto api = load();
        if (!api)
            return std::unexpected(api.error());

        auto device = find_nvenc_device(*api, nullptr, ordinal);
        if (!device)
            return std::unexpected(device.error());

        return HardwareDevice{*api,
                              *device,
                              nullptr,
                              HardwareBackend::Nvenc,
                              {},
                              id,
                              nvenc_device_name(*api, device->ordinal)};
    }
#endif
#if !defined(_WIN32) && !defined(__ANDROID__)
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
#endif
} // namespace driscord::media::detail
