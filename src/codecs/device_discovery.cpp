#include "hwvideo/device_discovery.hpp"
#include "hwvideo/backends.hpp"

#include <algorithm>
#include <charconv>

namespace hwvideo {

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
        return {{"auto", "Automatic", true, {}}, {"software", "CPU (software)", true, {}}};
#else
        return {{"auto", "Automatic (GPU first)", true, {}}, {"software", "CPU (software)", true, {}}};
#endif
    }

    std::string nvenc_label(const NvencDevice& device) {
        if (device.av1.supported && device.h264.supported)
            return " / NVENC (AV1, H.264)";
        return device.av1.supported ? " / NVENC (AV1)" : " / NVENC (H.264)";
    }

    std::vector<VideoEncoderInfo> discover_encoders(const NvencLoader& load, bool h264) {
        auto result = default_encoders();
        detail::append_platform_encoders(result, load, h264);
        return result;
    }

    std::expected<HardwareDevice, std::string> probe_device(const NvencLoader& load, const std::string& id) {
        const auto mode = encoding_mode(id);
        if (!mode || *mode == VideoEncodingMode::Software)
            return std::unexpected("No hardware encoder selected");

        return detail::probe_platform_device(load, id, *mode);
    }

    std::expected<HardwareDevice, std::string> probe_auto(const NvencLoader& load, bool allow_h264) {
        auto av1 = probe_auto_for(load, VideoCodec::Av1);
        if (av1 || !allow_h264)
            return av1;
        return probe_auto_for(load, VideoCodec::H264);
    }

    std::expected<std::shared_ptr<EncoderBackend>, std::string> create_encoder_backend(const HardwareDevice& device) {
        switch (device.backend) {
            case HardwareBackend::Nvenc: {
                auto backend = create_nvenc_backend(device.nvenc, device.device.ordinal, device.d3d);
                if (!backend)
                    return std::unexpected("NVENC backend unavailable");
                return backend;
            }
            case HardwareBackend::MediaFoundation: {
#if defined(_WIN32)
                auto backend = create_mf_backend(device.d3d, device.mft_name);
                if (!backend)
                    return std::unexpected("Media Foundation backend unavailable");
                return backend;
#else
                return std::unexpected("Media Foundation is only available on Windows");
#endif
            }
            case HardwareBackend::Vaapi:
            case HardwareBackend::VideoToolbox: {
                auto backend = create_platform_h264_backend(device.selection_id);
                if (!backend)
                    return std::unexpected("Platform H.264 backend unavailable");
                return backend;
            }
        }
        return std::unexpected("Unsupported hardware encoder backend");
    }

    namespace detail {
#if !defined(__ANDROID__)
        std::expected<HardwareDevice, std::string> probe_nvenc_device(const NvencLoader& load, const std::string& id) {
            std::optional<int> ordinal;
            if (const auto separator = id.find(':'); separator != std::string::npos) {
                int value{};
                const auto end = id.data() + id.size();
                const auto result = std::from_chars(id.data() + separator + 1, end, value);
                if (result.ec != std::errc{} || result.ptr != end || value < 0)
                    return std::unexpected("Invalid NVIDIA GPU identifier");
                ordinal = value;
            }

            if (!load)
                return std::unexpected("NVENC loader unavailable");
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
                                  mode == VideoEncodingMode::Vaapi ? HardwareBackend::Vaapi
                                                                   : HardwareBackend::VideoToolbox,
                                  {},
                                  id,
                                  found->name};
        }
#endif
    } // namespace detail

} // namespace hwvideo
