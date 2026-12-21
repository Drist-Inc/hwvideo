#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace hwvideo {

    class ReadbackBuffers final {
    public:
        [[nodiscard]] std::shared_ptr<uint8_t[]> acquire(size_t bytes) const {
            std::unique_ptr<uint8_t[]> data;
            uint64_t generation = 0;
            {
                std::scoped_lock lock(pool_->mutex);
                if (pool_->bytes != bytes) {
                    pool_->free.clear();
                    pool_->bytes = bytes;
                    ++pool_->generation;
                }
                generation = pool_->generation;
                if (!pool_->free.empty()) {
                    data = std::move(pool_->free.back());
                    pool_->free.pop_back();
                }
            }
            if (!data)
                data = std::make_unique_for_overwrite<uint8_t[]>(bytes);
            return {data.release(), [pool = pool_, generation](uint8_t* buffer) {
                        std::unique_ptr<uint8_t[]> returned(buffer);
                        std::scoped_lock lock(pool->mutex);
                        if (pool->generation == generation && pool->free.size() < kMaxBuffers)
                            pool->free.push_back(std::move(returned));
                    }};
        }

        void clear() const {
            std::scoped_lock lock(pool_->mutex);
            pool_->free.clear();
            pool_->bytes = 0;
            ++pool_->generation;
        }

    private:
        static constexpr size_t kMaxBuffers = 4;

        struct Pool {
            std::mutex mutex;
            size_t bytes = 0;
            uint64_t generation = 0;
            std::vector<std::unique_ptr<uint8_t[]>> free;
        };

        std::shared_ptr<Pool> pool_ = std::make_shared<Pool>();
    };

} // namespace hwvideo
