#include "hwvideo/resilient_encoder.hpp"
#include "hwvideo/log.hpp"
#include "internal/deadline_worker.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

namespace hwvideo {
    namespace {
        struct FrameMeta {
            uint32_t timestamp = 0;
            int width = 0;
            int height = 0;
            bool key_requested = false;
        };

        class AsyncQueue final {
        public:
            void set_callbacks(ResilientEncoder::PacketCallback on_packet, ResilientEncoder::DropCallback on_drop) {
                std::unique_lock lock(mutex_);
                on_packet_ = std::move(on_packet);
                on_drop_ = std::move(on_drop);
                ++generation_;
                wait_idle(lock);
            }

            void expect(FrameMeta meta) {
                std::scoped_lock lock(mutex_);
                pending_.push_back(meta);
            }

            void forget(uint32_t timestamp) {
                std::scoped_lock lock(mutex_);
                std::erase_if(pending_, [timestamp](const FrameMeta& m) { return m.timestamp == timestamp; });
            }

            void clear() {
                std::unique_lock lock(mutex_);
                pending_.clear();
                fault_.reset();
                ++generation_;
                wait_idle(lock);
            }

            [[nodiscard]] std::optional<EncoderFault> take_fault() {
                std::scoped_lock lock(mutex_);
                return std::exchange(fault_, std::nullopt);
            }

            void deliver(uint32_t timestamp, std::expected<EncodedPacket, EncoderFault> result) {
                std::unique_lock lock(mutex_);
                wait_idle(lock);
                const auto match = std::ranges::find(pending_, timestamp, &FrameMeta::timestamp);
                if (match == pending_.end())
                    return;

                std::vector<uint32_t> dropped;
                while (pending_.begin() != match) {
                    dropped.push_back(pending_.front().timestamp);
                    pending_.pop_front();
                }
                const auto meta = pending_.front();
                pending_.pop_front();

                bool emit = false;
                if (!result) {
                    if (!fault_)
                        fault_ = std::move(result.error());
                } else if (result->data.empty()) {
                    dropped.push_back(timestamp);
                } else if (meta.key_requested && !result->key) {
                    if (!fault_)
                        fault_ = EncoderFault{"Encoder did not produce the requested keyframe", false};
                } else {
                    emit = true;
                }

                if (!emit && dropped.empty())
                    return;

                const auto generation = generation_;
                auto on_packet = on_packet_;
                auto on_drop = on_drop_;
                struct Guard {
                    AsyncQueue& owner;
                    std::thread::id previous;
                    ~Guard() {
                        std::scoped_lock lk(owner.mutex_);
                        owner.delivering_ = previous;
                        owner.idle_.notify_all();
                    }
                } guard{*this, std::exchange(delivering_, std::this_thread::get_id())};
                lock.unlock();

                for (const auto ts : dropped) {
                    if (on_drop)
                        on_drop(ts);
                    std::scoped_lock check(mutex_);
                    if (generation_ != generation)
                        return;
                }
                if (emit && on_packet) {
                    on_packet(EncodedResult{
                        .packet = std::move(*result),
                        .timestamp = meta.timestamp,
                        .width = meta.width,
                        .height = meta.height,
                    });
                }
            }

        private:
            void wait_idle(std::unique_lock<std::mutex>& lock) {
                if (delivering_ != std::this_thread::get_id())
                    idle_.wait(lock, [this] { return delivering_ == std::thread::id{}; });
            }

            std::mutex mutex_;
            std::condition_variable idle_;
            std::thread::id delivering_;
            uint64_t generation_ = 0;
            ResilientEncoder::PacketCallback on_packet_;
            ResilientEncoder::DropCallback on_drop_;
            std::deque<FrameMeta> pending_;
            std::optional<EncoderFault> fault_;
        };
        // Ensures CPU planes in `frame` outlive a detached deadline worker after timeout.
        // Zero-copy when `keep_alive` is already populated by the caller.
        [[nodiscard]] bool ensure_host_keep_alive(FrameInput& frame, HostFrameKind kind) {
            if (kind == HostFrameKind::Nv12) {
                auto& v = *frame.nv12;
                if (v.keep_alive)
                    return true;
                if (!v.y || !v.uv || v.y_stride < v.width || v.uv_stride < v.width)
                    return false;
                const size_t y_bytes = static_cast<size_t>(v.width) * static_cast<size_t>(v.height);
                const size_t uv_rows = static_cast<size_t>(v.height / 2);
                const size_t uv_bytes = static_cast<size_t>(v.width) * uv_rows;
                auto buf = std::make_shared<std::vector<uint8_t>>(y_bytes + uv_bytes);
                for (int r = 0; r < v.height; ++r) {
                    std::memcpy(buf->data() + static_cast<size_t>(r) * static_cast<size_t>(v.width),
                                v.y + static_cast<size_t>(r) * static_cast<size_t>(v.y_stride),
                                static_cast<size_t>(v.width));
                }
                for (size_t r = 0; r < uv_rows; ++r) {
                    std::memcpy(buf->data() + y_bytes + r * static_cast<size_t>(v.width),
                                v.uv + r * static_cast<size_t>(v.uv_stride),
                                static_cast<size_t>(v.width));
                }
                v.y = buf->data();
                v.uv = buf->data() + y_bytes;
                v.y_stride = v.width;
                v.uv_stride = v.width;
                v.keep_alive = std::move(buf);
                return true;
            }
            if (kind == HostFrameKind::Bgra) {
                auto& v = *frame.bgra;
                if (v.keep_alive)
                    return true;
                const size_t row_bytes = static_cast<size_t>(v.width) * 4u;
                if (!v.data || static_cast<size_t>(v.stride) < row_bytes)
                    return false;
                auto buf = std::make_shared<std::vector<uint8_t>>(row_bytes * static_cast<size_t>(v.height));
                for (int r = 0; r < v.height; ++r) {
                    std::memcpy(buf->data() + static_cast<size_t>(r) * row_bytes,
                                v.data + static_cast<size_t>(r) * static_cast<size_t>(v.stride),
                                row_bytes);
                }
                v.data = buf->data();
                v.stride = static_cast<int>(row_bytes);
                v.keep_alive = std::move(buf);
                return true;
            }
            if (kind == HostFrameKind::I420) {
                auto& v = *frame.i420;
                if (v.keep_alive)
                    return true;
                const int uv_w = v.width / 2;
                const int uv_h = v.height / 2;
                if (!v.y || !v.u || !v.v || v.y_stride < v.width || v.u_stride < uv_w || v.v_stride < uv_w)
                    return false;
                const size_t y_bytes = static_cast<size_t>(v.width) * static_cast<size_t>(v.height);
                const size_t u_bytes = static_cast<size_t>(uv_w) * static_cast<size_t>(uv_h);
                auto buf = std::make_shared<std::vector<uint8_t>>(y_bytes + u_bytes * 2u);
                for (int r = 0; r < v.height; ++r) {
                    std::memcpy(buf->data() + static_cast<size_t>(r) * static_cast<size_t>(v.width),
                                v.y + static_cast<size_t>(r) * static_cast<size_t>(v.y_stride),
                                static_cast<size_t>(v.width));
                }
                for (int r = 0; r < uv_h; ++r) {
                    std::memcpy(buf->data() + y_bytes + static_cast<size_t>(r) * static_cast<size_t>(uv_w),
                                v.u + static_cast<size_t>(r) * static_cast<size_t>(v.u_stride),
                                static_cast<size_t>(uv_w));
                    std::memcpy(buf->data() + y_bytes + u_bytes + static_cast<size_t>(r) * static_cast<size_t>(uv_w),
                                v.v + static_cast<size_t>(r) * static_cast<size_t>(v.v_stride),
                                static_cast<size_t>(uv_w));
                }
                v.y = buf->data();
                v.u = buf->data() + y_bytes;
                v.v = buf->data() + y_bytes + u_bytes;
                v.y_stride = v.width;
                v.u_stride = uv_w;
                v.v_stride = uv_w;
                v.keep_alive = std::move(buf);
                return true;
            }
            return false;
        }
    } // namespace

    void HardwareHealth::mark_broken(std::string reason, bool device_lost) {
        mark_broken(std::move(reason), device_lost ? FaultKind::DeviceLost : FaultKind::Config);
    }

    void HardwareHealth::mark_broken(std::string reason, FaultKind kind) {
        const bool is_lost = kind == FaultKind::DeviceLost;
        broken_.store(true, std::memory_order_release);
        if (is_lost) {
            device_lost_.store(true, std::memory_order_release);
            fault_kind_.store(FaultKind::DeviceLost, std::memory_order_release);
        } else if (!device_lost_.load(std::memory_order_acquire)) {
            fault_kind_.store(kind, std::memory_order_release);
        }
        std::scoped_lock lock(error_mutex_);
        if (last_error_.empty() || is_lost)
            last_error_ = std::move(reason);
    }

    void HardwareHealth::reset() {
        broken_.store(false, std::memory_order_release);
        device_lost_.store(false, std::memory_order_release);
        fault_kind_.store(FaultKind::Config, std::memory_order_release);
        std::scoped_lock lock(error_mutex_);
        last_error_.clear();
    }

    bool HardwareHealth::broken() const noexcept { return broken_.load(std::memory_order_acquire); }

    bool HardwareHealth::device_lost() const noexcept { return device_lost_.load(std::memory_order_acquire); }

    FaultKind HardwareHealth::last_fault_kind() const noexcept {
        return fault_kind_.load(std::memory_order_acquire);
    }

    std::string HardwareHealth::last_error() const {
        std::scoped_lock lock(error_mutex_);
        return last_error_;
    }

    HardwareHealth::Resources HardwareHealth::resources() const noexcept {
        return {
            .active_backends = active_backends_.load(std::memory_order_relaxed),
            .outstanding_operations = outstanding_operations_.load(std::memory_order_relaxed),
            .pending_cleanup = pending_cleanup_.load(std::memory_order_relaxed),
        };
    }

    std::shared_ptr<void> HardwareHealth::track_backend() {
        active_backends_.fetch_add(1, std::memory_order_relaxed);
        return std::shared_ptr<void>(this, [self = shared_from_this()](void*) {
            self->active_backends_.fetch_sub(1, std::memory_order_relaxed);
        });
    }

    std::shared_ptr<void> HardwareHealth::track_operation() {
        outstanding_operations_.fetch_add(1, std::memory_order_relaxed);
        return std::shared_ptr<void>(this, [self = shared_from_this()](void*) {
            self->outstanding_operations_.fetch_sub(1, std::memory_order_relaxed);
        });
    }

    std::shared_ptr<void> HardwareHealth::track_pending_cleanup() {
        pending_cleanup_.fetch_add(1, std::memory_order_relaxed);
        return std::shared_ptr<void>(this, [self = shared_from_this()](void*) {
            self->pending_cleanup_.fetch_sub(1, std::memory_order_relaxed);
        });
    }

    struct ResilientEncoder::Impl {
        enum class State
        {
            Closed,
            Paused,
            Ready,
            Encoding,
            Failed,
        };

        Impl(EncoderBackendFactory factory, std::shared_ptr<HardwareHealth> health)
            : factory_(std::move(factory))
            , health_(health ? std::move(health) : std::make_shared<HardwareHealth>())
            , backend_(make_backend()) {
            if (backend_) {
                name_ = backend_->name();
                trusted_rc_ = backend_->trusted_rate_control();
                attach_async();
            } else {
                name_ = "Unavailable";
                state_ = State::Failed;
            }
        }

        ~Impl() {
            close_backend(false);
            if (async_)
                async_->set_callbacks({}, {});
            if (backend_)
                (void) run(init_deadline_, [](EncoderBackend&) { return true; }, true);
        }

        std::shared_ptr<EncoderBackend> make_backend() {
            if (!factory_)
                return nullptr;
            auto backend = factory_();
            if (!backend)
                return nullptr;
            auto* ptr = backend.get();
            auto lifetime = health_->track_backend();
            return std::shared_ptr<EncoderBackend>(
                ptr,
                [backend = std::move(backend), lifetime = std::move(lifetime)](EncoderBackend*) mutable {
                    backend.reset();
                    lifetime.reset();
                });
        }

        void attach_async() {
            if (!backend_) {
                async_.reset();
                return;
            }
            auto candidate = std::make_shared<AsyncQueue>();
            if (backend_->deliver_later(
                    [q = candidate](uint32_t ts, std::expected<EncodedPacket, EncoderFault> pkt) {
                        q->deliver(ts, std::move(pkt));
                    })) {
                async_ = std::move(candidate);
            } else {
                async_.reset();
            }
        }

        template<class Fn>
        auto run(std::chrono::milliseconds deadline, Fn fn, bool destroy_backend = false)
            -> std::expected<std::invoke_result_t<Fn&, EncoderBackend&>, internal::Timeout> {
            struct Op {
                std::shared_ptr<void> op_guard;
                std::mutex cleanup_mutex;
                std::shared_ptr<void> cleanup_guard;
                bool finished = false;
                std::shared_ptr<EncoderBackend> backend;
            };
            auto op = std::make_shared<Op>();
            op->op_guard = health_->track_operation();
            op->backend = std::move(backend_);
            auto result = worker_.run(deadline, [op, fn = std::move(fn), destroy_backend]() mutable {
                auto value = fn(*op->backend);
                if (destroy_backend)
                    op->backend.reset();
                std::shared_ptr<void> pending;
                {
                    std::scoped_lock lock(op->cleanup_mutex);
                    op->finished = true;
                    pending = std::move(op->cleanup_guard);
                }
                pending.reset();
                return std::pair(std::move(op), std::move(value));
            });
            if (!result) {
                std::scoped_lock lock(op->cleanup_mutex);
                if (!op->finished)
                    op->cleanup_guard = health_->track_pending_cleanup();
                return std::unexpected(internal::Timeout{});
            }
            if (result->first && !destroy_backend)
                backend_ = std::move(result->first->backend);
            return std::move(result->second);
        }

        void abandon(const char* operation) {
            health_->mark_broken(std::string(operation) + " timed out", FaultKind::Timeout);
            backend_ = make_backend();
            if (async_) {
                async_->clear();
                async_->set_callbacks({}, {});
                attach_async();
                if (async_)
                    async_->set_callbacks(on_packet_, on_drop_);
            }
        }

        void close_backend(bool reuse) {
            if (async_)
                async_->clear();
            if (!backend_ || (state_ != State::Encoding && (reuse || !opened_settings_)))
                return;
            state_ = State::Ready;
            if (!reuse)
                opened_settings_.reset();
            auto closed = run(init_deadline_, [reuse](EncoderBackend& backend) {
                if (reuse)
                    backend.close();
                else
                    backend.release_resources();
                return true;
            });
            if (!closed)
                abandon("close");
        }

        EncodeStatus fail(const EncoderFault& fault) {
            const bool lost = fault.is_device_lost();
            HWVIDEO_LOG_WARNING() << name_ << ": " << fault.message << " (device_lost=" << lost << ")";
            // Only device-level faults invalidate shared hardware health across sessions;
            // ordinary configuration/input errors fail only this encoder instance.
            if (lost)
                health_->mark_broken(fault.message, FaultKind::DeviceLost);
            close_backend(false);
            state_ = State::Failed;
            return EncodeStatus::FallbackSoftware;
        }

        EncodeStatus timed_out(const char* operation) {
            HWVIDEO_LOG_WARNING() << name_ << ": " << operation << " timed out";
            abandon(operation);
            state_ = State::Failed;
            return EncodeStatus::FallbackSoftware;
        }

        EncodeStatus open_backend(int width, int height) {
            if (!backend_) {
                state_ = State::Failed;
                return EncodeStatus::FallbackSoftware;
            }
            close_backend(true);
            if (!backend_ || health_->broken())
                return fail({"hardware device unavailable", true});
            const EncoderSettings settings{
                .codec = config_.codec,
                .h264_main = config_.h264_main,
                .width = width,
                .height = height,
                .bitrate = std::max(1U, bitrate_),
                .fps = fps_,
                .colour = colour_,
                .native = native_,
            };
            auto opened = run(init_deadline_, [settings](EncoderBackend& backend) { return backend.open(settings); });
            if (!opened)
                return timed_out("open");
            state_ = State::Encoding;
            if (!*opened)
                return fail(opened->error());
            name_ = backend_->name();
            opened_settings_ = settings;
            width_ = width;
            height_ = height;
            sent_ = 0;
            return EncodeStatus::Ok;
        }

        std::expected<void, EncoderFault> configure(const ResilientEncoderConfig& config) {
            std::scoped_lock lock(api_mutex_);
            release_locked();
            if (!backend_) {
                state_ = State::Failed;
                return std::unexpected(EncoderFault{"Encoder backend factory returned null", false});
            }
            if (!valid_frame_dimensions(config.width, config.height) || !std::isfinite(config.max_fps) ||
                config.max_fps < kMinEncoderFps || config.max_fps > kMaxEncoderFps ||
                config.init_deadline <= std::chrono::milliseconds::zero() ||
                config.frame_deadline <= std::chrono::milliseconds::zero()) {
                return std::unexpected(EncoderFault::config("Invalid encoder configuration"));
            }
            if (health_->broken()) {
                state_ = State::Failed;
                const auto kind = health_->last_fault_kind();
                return std::unexpected(
                    EncoderFault{"Hardware encoder marked broken", kind == FaultKind::DeviceLost, kind});
            }
            config_ = config;
            init_deadline_ = config.init_deadline;
            frame_deadline_ = config.frame_deadline;
            bitrate_ = config.start_bitrate_bps;
            if (config.max_bitrate_bps > 0)
                bitrate_ = std::min(bitrate_, config.max_bitrate_bps);
            fps_ = config.max_fps;
            colour_ = {};
            native_ = false;
            width_ = config.width;
            height_ = config.height;
            sent_ = 0;
            state_ = bitrate_ > 0 ? State::Ready : State::Paused;
            return {};
        }

        void set_callbacks(PacketCallback on_packet, DropCallback on_drop) {
            std::shared_ptr<AsyncQueue> async;
            {
                std::scoped_lock lock(api_mutex_);
                on_packet_ = on_packet;
                on_drop_ = on_drop;
                async = async_;
            }
            if (async)
                async->set_callbacks(std::move(on_packet), std::move(on_drop));
        }

        void set_rates(uint32_t bitrate_bps, double fps) {
            std::scoped_lock lock(api_mutex_);
            if (state_ == State::Closed || state_ == State::Failed || !backend_)
                return;
            if (bitrate_bps == 0) {
                bitrate_ = 0;
                close_backend(false);
                sent_ = 0;
                state_ = State::Paused;
                return;
            }
            if (!std::isfinite(fps) || fps < kMinEncoderFps || fps > kMaxEncoderFps)
                return;
            if (config_.max_bitrate_bps > 0)
                bitrate_bps = std::min(bitrate_bps, config_.max_bitrate_bps);
            if (state_ != State::Encoding) {
                bitrate_ = bitrate_bps;
                fps_ = fps;
                state_ = State::Ready;
                return;
            }
            const uint64_t diff = bitrate_bps > bitrate_ ? bitrate_bps - bitrate_ : bitrate_ - bitrate_bps;
            const bool bitrate_within =
                bitrate_ > 0 && diff * 100 < static_cast<uint64_t>(bitrate_) * kEncoderRateBitrateHysteresisPercent;
            const bool fps_within = std::abs(fps - fps_) <= kEncoderRateFpsHysteresis;
            if (bitrate_within && fps_within)
                return;

            auto changed = run(frame_deadline_, [bitrate_bps, fps](EncoderBackend& backend) {
                return backend.set_rates(bitrate_bps, fps);
            });
            if (!changed) {
                (void) timed_out("rate_change");
                return;
            }
            if (!*changed) {
                (void) fail(changed->error());
                return;
            }
            bitrate_ = bitrate_bps;
            fps_ = fps;
            if (**changed == RateChange::Applied) {
                if (opened_settings_) {
                    opened_settings_->bitrate = bitrate_bps;
                    opened_settings_->fps = fps;
                }
            } else {
                close_backend(true);
                state_ = State::Ready;
            }
        }

        EncodeStatus encode(const FrameInput& frame, uint32_t timestamp, bool force_key) {
            PacketCallback packet_cb;
            std::optional<EncodedResult> sync_result;
            {
                std::scoped_lock lock(api_mutex_);
                if (state_ == State::Closed)
                    return EncodeStatus::InvalidInput;
                if (state_ == State::Paused)
                    return EncodeStatus::Paused;
                if (state_ == State::Failed || !backend_ || health_->broken()) {
                    state_ = State::Failed;
                    return EncodeStatus::FallbackSoftware;
                }
                if (async_) {
                    if (auto fault = async_->take_fault())
                        return fail(*fault);
                }
                if (!valid_frame_dimensions(frame.width, frame.height))
                    return EncodeStatus::InvalidInput;

                const bool native = backend_->native_input(frame);
                HostFrameKind host_kind = HostFrameKind::None;
                if (!native) {
                    host_kind = select_host_frame(frame);
                    if (host_kind == HostFrameKind::None || host_kind == HostFrameKind::Ambiguous)
                        return EncodeStatus::InvalidInput;
                }

                if (state_ != State::Encoding || frame.width != width_ || frame.height != height_ ||
                    frame.colour != colour_ || native != native_) {
                    colour_ = frame.colour;
                    native_ = native;
                    if (const auto status = open_backend(frame.width, frame.height); status != EncodeStatus::Ok)
                        return status;
                }

                FrameInput frame_copy = frame;
                if (!native && !ensure_host_keep_alive(frame_copy, host_kind))
                    return EncodeStatus::InvalidInput;

                const bool key = force_key || sent_ == 0;
                if (async_) {
                    async_->expect(FrameMeta{
                        .timestamp = timestamp,
                        .width = frame.width,
                        .height = frame.height,
                        .key_requested = key,
                    });
                }

                // Capture `frame_copy` by value (with guaranteed keep_alive / by-value dmabuf & owner)
                // so a detached worker thread after a timeout never dereferences caller stack storage.
                auto encoded = run(frame_deadline_, [frame_copy = std::move(frame_copy), timestamp, key](EncoderBackend& backend) {
                    return backend.encode(frame_copy, timestamp, key);
                });
                if (!encoded) {
                    if (async_)
                        async_->forget(timestamp);
                    return timed_out("encode");
                }
                if (!*encoded) {
                    if (async_)
                        async_->forget(timestamp);
                    return fail(encoded->error());
                }

                ++sent_;
                if (async_ && (*encoded)->data.empty())
                    return EncodeStatus::QueuedAsync;

                if ((*encoded)->data.empty())
                    return fail({"Encoder returned empty output", false});
                if (key && !(*encoded)->key)
                    return fail({"Encoder did not produce the requested keyframe", false});

                packet_cb = on_packet_;
                if (packet_cb) {
                    sync_result = EncodedResult{
                        .packet = std::move(**encoded),
                        .timestamp = timestamp,
                        .width = frame.width,
                        .height = frame.height,
                    };
                }
            }

            // Deliver outside api_mutex_ so re-entrant callbacks (e.g. set_rates / release) never deadlock.
            if (packet_cb && sync_result)
                packet_cb(std::move(*sync_result));
            return EncodeStatus::Ok;
        }

        void release_locked() {
            close_backend(false);
            state_ = backend_ ? State::Closed : State::Failed;
        }

        void release() {
            std::scoped_lock lock(api_mutex_);
            release_locked();
        }

        mutable std::mutex api_mutex_;
        EncoderBackendFactory factory_;
        std::shared_ptr<HardwareHealth> health_;
        internal::DeadlineWorker worker_;
        std::shared_ptr<EncoderBackend> backend_;
        std::shared_ptr<AsyncQueue> async_;
        PacketCallback on_packet_;
        DropCallback on_drop_;
        std::string name_;
        bool trusted_rc_ = false;
        State state_ = State::Closed;
        ResilientEncoderConfig config_{};
        std::chrono::milliseconds init_deadline_ = kHardwareInitDeadline;
        std::chrono::milliseconds frame_deadline_ = kHardwareFrameDeadline;
        std::optional<EncoderSettings> opened_settings_;
        int width_ = 0;
        int height_ = 0;
        EncoderColour colour_{};
        bool native_ = false;
        uint32_t sent_ = 0;
        uint32_t bitrate_ = 0;
        double fps_ = 30.0;
    };

    ResilientEncoder::ResilientEncoder(EncoderBackendFactory factory, std::shared_ptr<HardwareHealth> health)
        : impl_(std::make_unique<Impl>(std::move(factory), std::move(health))) {}

    ResilientEncoder::~ResilientEncoder() = default;

    std::expected<void, EncoderFault> ResilientEncoder::configure(const ResilientEncoderConfig& config) {
        return impl_->configure(config);
    }

    void ResilientEncoder::set_callbacks(PacketCallback on_packet, DropCallback on_drop) {
        impl_->set_callbacks(std::move(on_packet), std::move(on_drop));
    }

    EncodeStatus ResilientEncoder::encode(const FrameInput& frame, uint32_t timestamp, bool force_key) {
        return impl_->encode(frame, timestamp, force_key);
    }

    void ResilientEncoder::set_rates(uint32_t bitrate_bps, double fps) { impl_->set_rates(bitrate_bps, fps); }

    void ResilientEncoder::release() { impl_->release(); }

    std::string ResilientEncoder::name() const {
        std::scoped_lock lock(impl_->api_mutex_);
        return impl_->name_;
    }

    bool ResilientEncoder::trusted_rate_control() const { return impl_->trusted_rc_; }

    bool ResilientEncoder::failed() const {
        std::scoped_lock lock(impl_->api_mutex_);
        return impl_->state_ == Impl::State::Failed;
    }

    const std::shared_ptr<HardwareHealth>& ResilientEncoder::health() const { return impl_->health_; }

} // namespace hwvideo
