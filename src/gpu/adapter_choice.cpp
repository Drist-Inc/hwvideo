#include "media/video/gpu/adapter_choice.hpp"

namespace driscord::media::detail {

    std::optional<AdapterChoice> choose_adapter(std::span<const AdapterCandidate> adapters) {
        for (size_t i = 0; i < adapters.size(); ++i) {
            if (adapters[i].vendor == kNvidiaVendor && adapters[i].nvenc_ok)
                return AdapterChoice{i, HardwareBackend::Nvenc};
        }
        for (size_t i = 0; i < adapters.size(); ++i) {
            if (adapters[i].vendor != kNvidiaVendor && adapters[i].h264_mft_ok)
                return AdapterChoice{i, HardwareBackend::MediaFoundation};
        }
        return std::nullopt;
    }

} // namespace driscord::media::detail
