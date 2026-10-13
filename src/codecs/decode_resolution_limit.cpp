#include "media/video/codecs/decode_resolution_limit.hpp"

#include <algorithm>

namespace driscord::media::detail {
    void DecodeResolutionLimit::set(int width, int height, const void* owner) {
        std::scoped_lock lock(mutex_);
        if (width >= 2 && height >= 2)
            requests_[owner] = {width, height};
        else
            requests_.erase(owner);
        webrtc::Resolution maximum{0, 0};
        for (const auto& [request_owner, requested] : requests_) {
            maximum.width = std::max(maximum.width, requested.width);
            maximum.height = std::max(maximum.height, requested.height);
        }
        dimensions_.store((static_cast<uint64_t>(maximum.width) << 32) | static_cast<uint32_t>(maximum.height),
                          std::memory_order_relaxed);
    }

    webrtc::Resolution DecodeResolutionLimit::get() const {
        const auto packed = dimensions_.load(std::memory_order_relaxed);
        return {static_cast<int>(packed >> 32), static_cast<int>(packed & 0xffffffffu)};
    }
} // namespace driscord::media::detail
