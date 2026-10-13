#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace driscord::media::detail {

    inline constexpr uint32_t kNvidiaVendor = 0x10DE;

    struct AdapterCandidate {
        uint32_t vendor = 0;
        int64_t luid = 0;
        bool nvenc_ok = false;
        bool h264_mft_ok = false;
    };

    enum class HardwareBackend
    {
        Nvenc,
        MediaFoundation,
        Vaapi,
        VideoToolbox
    };

    struct AdapterChoice {
        size_t index = 0;
        HardwareBackend backend = HardwareBackend::Nvenc;
    };

    std::optional<AdapterChoice> choose_adapter(std::span<const AdapterCandidate> adapters,
                                                std::optional<HardwareBackend> preferred = std::nullopt);

} // namespace driscord::media::detail
