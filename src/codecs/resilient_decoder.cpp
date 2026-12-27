#include "hwvideo/decoder.hpp"
#include "hwvideo/log.hpp"
#include "internal/deadline_worker.hpp"

#include <chrono>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace hwvideo {

#ifdef AV_INPUT_BUFFER_PADDING_SIZE
    constexpr size_t kPacketPadding = AV_INPUT_BUFFER_PADDING_SIZE;
#else
    constexpr size_t kPacketPadding = 64;
#endif

    struct ResilientDecoder::Impl {
        enum class State
        {
            Unconfigured,
            Ready,
            Failed,
        };

        Impl(VideoDecoderFactory factory, std::shared_ptr<HardwareHealth> health)
            : factory_(std::move(factory))
            , health_(health ? std::move(health) : std::make_shared<HardwareHealth>())
            , decoder_(make_decoder()) {
            if (decoder_) {
                name_ = decoder_->name() ? decoder_->name() : "HardwareDecoder";
            } else {
                name_ = "Unavailable";
                state_ = State::Failed;
            }
        }

        ~Impl() {
            release();
            if (decoder_)
                (void) run(init_deadline_, [](VideoDecoder&) { return true; }, true);
        }

        std::shared_ptr<VideoDecoder> make_decoder() {
            if (!factory_)
                return nullptr;
            auto decoder = factory_();
            if (!decoder)
                return nullptr;
            auto* ptr = decoder.get();
            auto lifetime = health_->track_backend();
            return std::shared_ptr<VideoDecoder>(
                ptr,
                [owned = std::shared_ptr<VideoDecoder>(std::move(decoder)),
                 lifetime = std::move(lifetime)](VideoDecoder*) mutable {
                    owned.reset();
                    lifetime.reset();
                });
        }

        template<class Fn>
        auto run(std::chrono::milliseconds deadline, Fn fn, bool destroy_decoder = false)
            -> std::expected<std::invoke_result_t<Fn&, VideoDecoder&>, internal::Timeout> {
            struct Op {
                std::shared_ptr<void> op_guard;
                std::mutex cleanup_mutex;
                std::shared_ptr<void> cleanup_guard;
                bool finished = false;
                std::shared_ptr<VideoDecoder> decoder;
            };
            auto op = std::make_shared<Op>();
            op->op_guard = health_->track_operation();
            op->decoder = std::move(decoder_);
            auto result = worker_.run(deadline, [op, fn = std::move(fn), destroy_decoder]() mutable {
                auto value = fn(*op->decoder);
                if (destroy_decoder)
                    op->decoder.reset();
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
            if (result->first && !destroy_decoder)
                decoder_ = std::move(result->first->decoder);
            return std::move(result->second);
        }

        void abandon(const char* operation) {
            const auto fault = DecoderFault::timeout(std::string(operation) + " timed out");
            last_fault_ = fault;
            health_->mark_broken(fault.message, FaultKind::Timeout);
            decoder_ = make_decoder();
            state_ = State::Failed;
            ++delivery_generation_;
        }

        DecodeStatus fail(DecoderFault fault) {
            const bool lost = fault.is_device_lost();
            HWVIDEO_LOG_WARNING() << name_ << ": " << fault.message << " (device_lost=" << lost << ")";
            if (lost)
                health_->mark_broken(fault.message, FaultKind::DeviceLost);
            last_fault_ = std::move(fault);
            ++delivery_generation_;
            if (decoder_) {
                if (!run(init_deadline_, [](VideoDecoder& d) {
                        d.release();
                        return true;
                    })) {
                    abandon("release");
                    return DecodeStatus::FallbackSoftware;
                }
            }
            state_ = State::Failed;
            return DecodeStatus::FallbackSoftware;
        }

        std::expected<void, DecoderFault> configure(const ResilientDecoderConfig& config) {
            std::scoped_lock lock(api_mutex_);
            release_locked();
            if (!decoder_) {
                state_ = State::Failed;
                last_fault_ = DecoderFault::config("Video decoder factory returned null");
                return std::unexpected(*last_fault_);
            }
            if (config.init_deadline <= std::chrono::milliseconds::zero() ||
                config.frame_deadline <= std::chrono::milliseconds::zero()) {
                last_fault_ = DecoderFault::config("Invalid decoder deadline configuration");
                return std::unexpected(*last_fault_);
            }
            if (health_->broken()) {
                state_ = State::Failed;
                const auto kind = health_->last_fault_kind();
                last_fault_ = DecoderFault{
                    health_->last_error().empty() ? "Hardware decoder marked broken" : health_->last_error(),
                    kind == FaultKind::DeviceLost,
                    kind};
                return std::unexpected(*last_fault_);
            }
            init_deadline_ = config.init_deadline;
            frame_deadline_ = config.frame_deadline;
            last_fault_.reset();

            auto configured = run(init_deadline_, [](VideoDecoder& d) {
                const bool ok = d.configure();
                return std::pair(ok, ok ? std::optional<DecoderFault>{} : d.last_fault());
            });
            if (!configured) {
                abandon("configure");
                return std::unexpected(*last_fault_);
            }
            if (!configured->first) {
                auto fault = configured->second.value_or(DecoderFault::config("Hardware decoder configure failed"));
                (void) fail(fault);
                return std::unexpected(std::move(fault));
            }
            name_ = decoder_->name() ? decoder_->name() : "HardwareDecoder";
            state_ = State::Ready;
            return {};
        }

        void set_callback(DecodedCallback callback) {
            std::scoped_lock lock(api_mutex_);
            callback_ = std::move(callback);
            ++delivery_generation_;
        }

        DecodeStatus decode(const EncodedInput& input) {
            DecodedCallback cb;
            std::vector<std::pair<GpuVideoFrameView, int32_t>> delivered;
            DecodeStatus status = DecodeStatus::Ok;
            uint64_t expected_gen = 0;
            {
                std::scoped_lock lock(api_mutex_);
                if (state_ == State::Unconfigured || !callback_)
                    return DecodeStatus::Uninitialized;
                if (state_ == State::Failed || !decoder_)
                    return DecodeStatus::FallbackSoftware;
                if (health_->broken()) {
                    release_locked();
                    state_ = State::Failed;
                    return DecodeStatus::FallbackSoftware;
                }
                if (input.data.empty() || input.data.size() > kMaxBitstreamBytes)
                    return DecodeStatus::InvalidInput;

                // A timed-out worker keeps its own storage. Only completed calls return it for reuse.
                const auto padded_size = input.data.size() + kPacketPadding;
                bytes_.reserve(padded_size);
                bytes_.assign(input.data.begin(), input.data.end());
                bytes_.resize(padded_size, 0);
                struct Batch {
                    std::vector<uint8_t> bytes;
                    decltype(delivered) frames;
                    DecodeStatus status;
                    std::optional<DecoderFault> fault;
                };
                auto decoded = run(
                    frame_deadline_,
                    [bytes = std::move(bytes_), owned_input = input](VideoDecoder& d) mutable {
                        Batch batch{};
                        owned_input.data = std::span(bytes).first(bytes.size() - kPacketPadding);
                        d.set_callback([&batch](const GpuVideoFrameView& frame, int32_t decode_ms) {
                            batch.frames.emplace_back(frame, decode_ms);
                        });
                        batch.status = d.decode(owned_input);
                        d.set_callback({});
                        if (batch.status == DecodeStatus::FallbackSoftware)
                            batch.fault = d.last_fault();
                        batch.bytes = std::move(bytes);
                        return batch;
                    });
                if (!decoded) {
                    abandon("decode");
                    return DecodeStatus::FallbackSoftware;
                }
                status = decoded->status;
                if (status == DecodeStatus::FallbackSoftware) {
                    return fail(decoded->fault.value_or(DecoderFault::config("Hardware decoder failed")));
                }
                bytes_ = std::move(decoded->bytes);
                cb = callback_;
                expected_gen = delivery_generation_;
                delivered = std::move(decoded->frames);
            }

            // Deliver outside api_mutex_ so re-entrant callbacks (e.g. release()) never deadlock;
            // stop delivering remaining frames in the batch if release() or set_callback() ran.
            if (cb) {
                for (const auto& [frame, decode_ms] : delivered) {
                    {
                        std::scoped_lock lock(api_mutex_);
                        if (delivery_generation_ != expected_gen)
                            break;
                    }
                    cb(frame, decode_ms);
                }
            }
            return status;
        }

        void release_locked() {
            ++delivery_generation_;
            std::vector<uint8_t>().swap(bytes_);
            if (decoder_ && state_ == State::Ready) {
                if (!run(init_deadline_, [](VideoDecoder& d) {
                        d.set_callback({});
                        d.release();
                        return true;
                    })) {
                    abandon("release");
                    return;
                }
            }
            if (state_ != State::Failed)
                state_ = decoder_ ? State::Unconfigured : State::Failed;
        }

        void release() {
            std::scoped_lock lock(api_mutex_);
            release_locked();
        }

        mutable std::mutex api_mutex_;
        VideoDecoderFactory factory_;
        std::shared_ptr<HardwareHealth> health_;
        internal::DeadlineWorker worker_;
        std::shared_ptr<VideoDecoder> decoder_;
        std::vector<uint8_t> bytes_;
        DecodedCallback callback_;
        std::string name_;
        State state_ = State::Unconfigured;
        std::chrono::milliseconds init_deadline_ = kHardwareInitDeadline;
        std::chrono::milliseconds frame_deadline_ = kHardwareFrameDeadline;
        uint64_t delivery_generation_ = 0;
        std::optional<DecoderFault> last_fault_;
    };

    ResilientDecoder::ResilientDecoder(VideoDecoderFactory factory, std::shared_ptr<HardwareHealth> health)
        : impl_(std::make_unique<Impl>(std::move(factory), std::move(health))) {}

    ResilientDecoder::~ResilientDecoder() = default;

    std::expected<void, DecoderFault> ResilientDecoder::configure(const ResilientDecoderConfig& config) {
        return impl_->configure(config);
    }

    void ResilientDecoder::set_callback(DecodedCallback callback) { impl_->set_callback(std::move(callback)); }

    DecodeStatus ResilientDecoder::decode(const EncodedInput& input) { return impl_->decode(input); }

    void ResilientDecoder::release() { impl_->release(); }

    std::string ResilientDecoder::name() const {
        std::scoped_lock lock(impl_->api_mutex_);
        return impl_->name_;
    }

    bool ResilientDecoder::failed() const {
        std::scoped_lock lock(impl_->api_mutex_);
        return impl_->state_ == Impl::State::Failed;
    }

    std::optional<DecoderFault> ResilientDecoder::last_fault() const {
        std::scoped_lock lock(impl_->api_mutex_);
        return impl_->last_fault_;
    }

    const std::shared_ptr<HardwareHealth>& ResilientDecoder::health() const { return impl_->health_; }

} // namespace hwvideo
