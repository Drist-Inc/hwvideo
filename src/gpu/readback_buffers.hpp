#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>

namespace driscord::media::detail {
    class ReadbackBuffers {
    public:
        [[nodiscard]] std::shared_ptr<uint8_t[]> acquire(size_t bytes) const {
            std::unique_ptr<uint8_t[]> pixels;
            uint64_t generation;
            {
                std::scoped_lock lock(cache_->mutex);
                if (cache_->bytes != bytes)
                    cache_->reset(bytes);
                generation = cache_->generation;
                for (auto& slot : cache_->free) {
                    if (slot) {
                        pixels = std::move(slot);
                        break;
                    }
                }
            }
            if (!pixels)
                pixels = std::make_unique_for_overwrite<uint8_t[]>(bytes);
            return {pixels.release(), [cache = std::weak_ptr(cache_), generation](uint8_t* data) {
                        std::unique_ptr<uint8_t[]> returned(data);
                        const auto live = cache.lock();
                        if (!live)
                            return;
                        std::scoped_lock lock(live->mutex);
                        // Readers of a previous resolution can finish after the cache is reset.
                        if (live->generation != generation)
                            return;
                        for (auto& slot : live->free) {
                            if (!slot) {
                                slot = std::move(returned);
                                return;
                            }
                        }
                    }};
        }

        void clear() {
            std::scoped_lock lock(cache_->mutex);
            cache_->reset(0);
        }

    private:
        struct Cache {
            std::mutex mutex;
            std::array<std::unique_ptr<uint8_t[]>, 2> free;
            size_t bytes = 0;
            uint64_t generation = 0;

            void reset(size_t size) {
                free = {};
                bytes = size;
                ++generation;
            }
        };
        const std::shared_ptr<Cache> cache_ = std::make_shared<Cache>();
    };
} // namespace driscord::media::detail
