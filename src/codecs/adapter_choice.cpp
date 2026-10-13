#include "media/video/codecs/adapter_choice.hpp"

namespace driscord::media::detail {

    std::optional<AdapterChoice> choose_adapter(std::span<const AdapterCandidate> adapters,
                                                std::optional<HardwareBackend> preferred) {
        for (size_t i = 0; i < adapters.size(); ++i) {
            if (preferred != HardwareBackend::MediaFoundation && adapters[i].vendor == kNvidiaVendor &&
                adapters[i].nvenc_ok)
                return AdapterChoice{i, HardwareBackend::Nvenc};
        }
        for (size_t i = 0; i < adapters.size(); ++i) {
            if (preferred != HardwareBackend::Nvenc &&
                (adapters[i].vendor != kNvidiaVendor || preferred == HardwareBackend::MediaFoundation) &&
                adapters[i].h264_mft_ok)
                return AdapterChoice{i, HardwareBackend::MediaFoundation};
        }
        return std::nullopt;
    }

} // namespace driscord::media::detail
