#pragma once

#include <chrono>
#include <condition_variable>
#include <expected>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>

namespace hwvideo::internal {

    struct Timeout {};

    // Executes blocking GPU/driver calls on a dedicated worker thread with a hard deadline.
    // On timeout, the wedged worker is detached so the caller can fail over immediately without
    // deadlocking on a stuck driver call.
    class DeadlineWorker final {
    public:
        DeadlineWorker() = default;
        ~DeadlineWorker() { stop_current(true); }
        DeadlineWorker(const DeadlineWorker&) = delete;
        DeadlineWorker& operator=(const DeadlineWorker&) = delete;

        template<class Function>
        auto run(std::chrono::milliseconds deadline, Function function)
            -> std::expected<std::invoke_result_t<Function&>, Timeout> {
            using Result = std::invoke_result_t<Function&>;
            ensure_worker();
            auto state = worker_;
            auto promise = std::make_shared<std::promise<Result>>();
            auto future = promise->get_future();
            {
                std::scoped_lock lock(state->mutex);
                state->task = [promise, fn = std::move(function)]() mutable {
                    promise->set_value(fn());
                };
                state->has_task = true;
            }
            state->cv.notify_one();
            if (future.wait_for(deadline) != std::future_status::ready) {
                {
                    std::scoped_lock lock(state->mutex);
                    state->stop = true;
                }
                state->cv.notify_one();
                if (thread_.joinable())
                    thread_.detach();
                worker_.reset();
                return std::unexpected(Timeout{});
            }
            return future.get();
        }

    private:
        struct State {
            std::mutex mutex;
            std::condition_variable cv;
            std::function<void()> task;
            bool has_task = false;
            bool stop = false;
        };

        void ensure_worker() {
            if (worker_)
                return;
            auto state = std::make_shared<State>();
            worker_ = state;
            thread_ = std::thread([state] {
                for (;;) {
                    std::function<void()> task;
                    {
                        std::unique_lock lock(state->mutex);
                        state->cv.wait(lock, [&state] { return state->has_task || state->stop; });
                        if (state->stop && !state->has_task)
                            return;
                        task = std::move(state->task);
                        state->has_task = false;
                    }
                    if (task)
                        task();
                }
            });
        }

        void stop_current(bool join) {
            if (!worker_)
                return;
            {
                std::scoped_lock lock(worker_->mutex);
                worker_->stop = true;
            }
            worker_->cv.notify_one();
            if (thread_.joinable()) {
                if (join)
                    thread_.join();
                else
                    thread_.detach();
            }
            worker_.reset();
        }

        std::shared_ptr<State> worker_;
        std::thread thread_;
    };

} // namespace hwvideo::internal
