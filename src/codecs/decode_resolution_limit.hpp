#pragma once

#include "api/video/resolution.h"

#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>

namespace driscord::media::detail {

    class DecodeResolutionLimit final {
    public:
        void set(int width, int height, const void* owner = nullptr);
        [[nodiscard]] webrtc::Resolution get() const;

    private:
        std::mutex mutex_;
        std::map<const void*, webrtc::Resolution> requests_;
        std::atomic<uint64_t> dimensions_{0};
    };

} // namespace driscord::media::detail
