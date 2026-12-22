#include "hwvideo/backends.hpp"
#include "hwvideo/device_discovery.hpp"
#include "hwvideo/platform/windows_mf.hpp"

#include <array>
#include <charconv>

namespace hwvideo {
    namespace detail {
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
            auto api = load ? load() : std::unexpected(std::string("NVENC loader unavailable"));
            for (const auto& adapter : enumerate_hardware_adapters(api ? *api : nullptr)) {
                const auto& id = adapter.d3d->id;
                if (adapter.backend == HardwareBackend::Nvenc) {
                    if (!h264 && !adapter.nvenc.av1.supported)
                        continue;
                    result.push_back({"nvenc:" + id, adapter.d3d->name + nvenc_label(adapter.nvenc), true, {}});
                } else if (h264) {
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
                if (!load)
                    return std::unexpected("NVENC loader unavailable");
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
    } // namespace detail

    std::expected<HardwareDevice, std::string> probe_auto_for(const NvencLoader& load, VideoCodec codec) {
        auto api_res = load ? load() : std::unexpected(std::string("NVENC loader unavailable"));
        const auto api = api_res ? *api_res : nullptr;
        auto adapters = detail::enumerate_hardware_adapters(api);

        // Build AdapterCandidate vector matching the single choose_adapter() policy.
        std::vector<AdapterCandidate> candidates;
        candidates.reserve(adapters.size());
        for (const auto& adapter : adapters) {
            const bool nvenc_ok = adapter.backend == HardwareBackend::Nvenc &&
                                  (codec == VideoCodec::Av1 ? adapter.nvenc.av1.supported : adapter.nvenc.h264.supported);
            const bool mf_ok = codec == VideoCodec::H264 && adapter.backend == HardwareBackend::MediaFoundation;
            candidates.push_back({adapter.d3d->vendor, detail::luid_value(adapter.d3d->luid), nvenc_ok, mf_ok});
        }

        std::string last_error =
            codec == VideoCodec::Av1
                ? (api_res ? "No AV1-capable NVENC adapter found" : api_res.error())
                : "No usable NVENC or hardware H.264 Media Foundation adapter";

        // Phase 1: default choose_adapter() priority (NVENC -> non-NVIDIA Media Foundation).
        // Phase 2 (H.264 only): if no NVENC or non-NVIDIA MF activated, fall back to NVIDIA MF.
        for (const auto preferred : std::array<std::optional<HardwareBackend>, 2>{
                 std::nullopt,
                 codec == VideoCodec::H264 ? std::optional(HardwareBackend::MediaFoundation) : std::nullopt}) {
            if (preferred == HardwareBackend::MediaFoundation && codec != VideoCodec::H264)
                break;
            while (const auto choice = choose_adapter(candidates, preferred)) {
                const auto& adapter = adapters[choice->index];
                if (choice->backend == HardwareBackend::Nvenc) {
                    return HardwareDevice{api,
                                          adapter.nvenc,
                                          adapter.d3d,
                                          HardwareBackend::Nvenc,
                                          {},
                                          "nvenc:" + adapter.d3d->id,
                                          adapter.d3d->name};
                }
                if (auto usable = detail::probe_hardware_h264(adapter.d3d->luid)) {
                    return HardwareDevice{nullptr,
                                          {},
                                          adapter.d3d,
                                          HardwareBackend::MediaFoundation,
                                          adapter.mft_name,
                                          "mf:" + adapter.d3d->id,
                                          adapter.d3d->name};
                } else {
                    last_error = usable.error();
                    candidates[choice->index].h264_mft_ok = false;
                }
            }
            if (codec != VideoCodec::H264)
                break;
        }
        return std::unexpected(last_error);
    }

    std::vector<VideoEncoderInfo> platform_h264_encoders() { return {}; }
    std::shared_ptr<EncoderBackend> create_platform_h264_backend(const std::string&) { return nullptr; }

} // namespace hwvideo
