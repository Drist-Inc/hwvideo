#include "media/video/codecs/device_discovery.hpp"
#include "media/video/codecs/windows/hardware_adapter.hpp"

#include <charconv>

namespace driscord::media::detail {
    namespace {
        std::optional<int64_t> adapter_id(const std::string& id) {
            const auto separator = id.find(':');
            if (separator == std::string::npos)
                return std::nullopt;

            int64_t value{};
            const auto end = id.data() + id.size();
            const auto result = std::from_chars(id.data() + separator + 1, end, value);
            return result.ec == std::errc{} && result.ptr == end ? std::optional(value) : std::nullopt;
        }
    } // namespace

    void append_platform_encoders(std::vector<VideoEncoderInfo>& result, const NvencLoader& load, bool h264) {
        auto api = load();

        for (const auto& adapter : enumerate_hardware_adapters(api ? *api : nullptr)) {
            const auto& id = adapter.d3d->id;
            if (adapter.backend == HardwareBackend::Nvenc)
                result.push_back({"nvenc:" + id, adapter.d3d->name + nvenc_label(adapter.nvenc)});
            else if (h264) {
                const auto usable = probe_hardware_h264(adapter.d3d->luid);
                result.push_back({"mf:" + id,
                                  adapter.d3d->name + " / Windows H.264",
                                  usable.has_value(),
                                  usable ? "" : usable.error()});
            }
        }
    }

    std::expected<HardwareDevice, std::string>
    probe_platform_device(const NvencLoader& load, const std::string& id, VideoEncodingMode mode) {
        if (mode != VideoEncodingMode::Nvenc && mode != VideoEncodingMode::WindowsH264)
            return std::unexpected("Selected encoder is unavailable on Windows");

        const auto separator = id.find(':');
        const auto suffix =
            separator == std::string::npos ? std::string_view{} : std::string_view(id).substr(separator + 1);
        const std::optional<std::string_view> persistent_id =
            suffix.starts_with("pci-") ? std::optional(suffix) : std::nullopt;
        if (id.contains(':') && !persistent_id && !adapter_id(id))
            return std::unexpected("Invalid GPU identifier");

        std::shared_ptr<NvencApi> api;
        if (mode == VideoEncodingMode::Nvenc) {
            auto loaded = load();
            if (!loaded)
                return std::unexpected(loaded.error());
            api = *loaded;
        }

        auto adapter = select_hardware_adapter(api,
                                               mode == VideoEncodingMode::Nvenc ? HardwareBackend::Nvenc
                                                                                : HardwareBackend::MediaFoundation,
                                               adapter_id(id),
                                               persistent_id);
        if (!adapter)
            return std::unexpected(adapter.error());

        if (adapter->backend == HardwareBackend::MediaFoundation) {
            if (auto usable = probe_hardware_h264(adapter->d3d->luid); !usable)
                return std::unexpected(usable.error());
        }

        return HardwareDevice{api,
                              adapter->nvenc,
                              adapter->d3d,
                              adapter->backend,
                              adapter->mft_name,
                              id,
                              adapter->d3d->name};
    }

    std::expected<HardwareDevice, std::string> probe_auto(const NvencLoader& load, bool h264) {
        auto found = probe(load, "nvenc");
        if (found)
            return found;

        if (!h264)
            return found;

        return probe(load, "mf");
    }
} // namespace driscord::media::detail
