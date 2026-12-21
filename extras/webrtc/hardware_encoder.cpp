#include "media/video/codecs/hardware_encoder.hpp"
#include "media/media_config.hpp"
#include "media/video/codecs/h264_bitstream.hpp"
#include "media/video/codecs/hardware_encoding.hpp"

#include "api/video/color_space.h"
#include "api/video_codecs/h264_profile_level_id.h"
#include "common_video/h264/h264_bitstream_parser.h"
#include "modules/video_coding/include/video_codec_interface.h"
#include "modules/video_coding/include/video_error_codes.h"
#include "modules/video_coding/svc/create_scalability_structure.h"
#include "rtc_base/logging.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <limits>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

namespace driscord::media::detail {
    void EncoderBackend::release_resources() { close(); }

    namespace {
        using Clock = utils::MetricsClock;

        double milliseconds(Clock::duration elapsed) {
            return std::chrono::duration<double, std::milli>(elapsed).count();
        }

        std::atomic<uint64_t> next_backend_id{0};

        struct CleanupTiming {
            enum class Phase
            {
                Operating,
                Cleaning,
                Finished
            };
            explicit CleanupTiming(const void* owner)
                : hardware_owner(owner) {}
            const void* hardware_owner;
            std::mutex mutex;
            std::optional<Clock::time_point> retired_at;
            std::shared_ptr<void> pending;
            Phase phase = Phase::Operating;
            const char* operation = "unknown";
            Clock::time_point previous_sample_at{};
        };

        void schedule_cleanup_sample(std::chrono::seconds delay, std::function<void()> sample) {
            static utils::DelayedWorker observer;
            observer.schedule_after(delay, std::move(sample));
        }

        void observe_cleanup(std::weak_ptr<CleanupTiming> weak, uint64_t backend_id, const CleanupScheduler& schedule) {
            schedule(std::chrono::seconds(10), [weak, backend_id, schedule] {
                auto timing = weak.lock();
                if (!timing)
                    return;
                double age_ms = 0;
                bool cleaning = false;
                double interval_ms = 0;
                const char* operation = nullptr;
                {
                    std::scoped_lock lock(timing->mutex);
                    if (timing->phase == CleanupTiming::Phase::Finished || !timing->retired_at)
                        return;
                    const auto now = Clock::now();
                    age_ms = milliseconds(now - *timing->retired_at);
                    interval_ms = milliseconds(now - timing->previous_sample_at);
                    timing->previous_sample_at = now;
                    operation = timing->operation;
                    cleaning = timing->phase == CleanupTiming::Phase::Cleaning;
                }
                LOG_WARNING() << "Hardware encoder cleanup pending id=" << backend_id
                              << " hardware_owner=" << timing->hardware_owner << " operation=" << operation
                              << " phase=" << (cleaning ? "destruction" : "driver_operation")
                              << " wait_after_timeout_ms=" << age_ms << " sample_interval_ms=" << interval_ms;
                timing.reset();
                observe_cleanup(weak, backend_id, schedule);
            });
        }

        struct BackendOperation {
            BackendOperation(std::shared_ptr<void> guard,
                             std::shared_ptr<EncoderBackend> backend,
                             uint64_t id,
                             std::shared_ptr<CleanupTiming> timing);
            ~BackendOperation();

            std::shared_ptr<void> guard;
            std::shared_ptr<EncoderBackend> backend;
            uint64_t id;
            std::shared_ptr<CleanupTiming> timing;
        };

        BackendOperation::BackendOperation(std::shared_ptr<void> guard,
                                           std::shared_ptr<EncoderBackend> backend,
                                           uint64_t id,
                                           std::shared_ptr<CleanupTiming> timing)
            : guard(std::move(guard))
            , backend(std::move(backend))
            , id(id)
            , timing(std::move(timing)) {}

        BackendOperation::~BackendOperation() {
            if (!backend)
                return;
            const auto started = Clock::now();
            double wait_ms = 0;
            {
                std::scoped_lock lock(timing->mutex);
                if (timing->retired_at)
                    wait_ms = std::max(0.0, milliseconds(started - *timing->retired_at));
                timing->phase = CleanupTiming::Phase::Cleaning;
            }
            LOG_INFO() << "Hardware encoder cleanup started id=" << id << " hardware_owner=" << timing->hardware_owner
                       << " wait_after_timeout_ms=" << wait_ms;
            // Keep the operation guard until driver destruction finishes, including a stalled close.
            backend.reset();
            const auto finished = Clock::now();
            std::optional<Clock::time_point> retired_at;
            std::shared_ptr<void> pending;
            {
                std::scoped_lock lock(timing->mutex);
                timing->phase = CleanupTiming::Phase::Finished;
                retired_at = timing->retired_at;
                pending = std::move(timing->pending);
            }
            pending.reset();
            LOG_INFO() << "Hardware encoder cleanup finished id=" << id << " hardware_owner=" << timing->hardware_owner
                       << " duration_ms=" << milliseconds(finished - started) << " total_after_timeout_ms="
                       << (retired_at ? std::max(0.0, milliseconds(finished - *retired_at)) : 0);
        }

        EncoderColour colour_of(const std::optional<webrtc::ColorSpace>& space) {
            if (!space)
                return {};
            return {static_cast<int>(space->primaries()),
                    static_cast<int>(space->transfer()),
                    static_cast<int>(space->matrix()),
                    space->range() == webrtc::ColorSpace::RangeID::kFull};
        }

        VideoCodec codec_of(const webrtc::SdpVideoFormat& format) {
            return webrtc::PayloadStringToCodecType(format.name) == webrtc::kVideoCodecH264 ? VideoCodec::H264
                                                                                            : VideoCodec::Av1;
        }

        bool main_profile(const webrtc::SdpVideoFormat& format) {
            const auto id = webrtc::ParseSdpForH264ProfileLevelId(format.parameters);
            return id && id->profile == webrtc::H264Profile::kProfileMain;
        }

        webrtc::VideoCodecType webrtc_codec(VideoCodec codec) {
            switch (codec) {
                case VideoCodec::Av1:
                    return webrtc::kVideoCodecAV1;
                case VideoCodec::H264:
                    return webrtc::kVideoCodecH264;
            }
            LOG_ERROR() << "webrtc_codec: no codec " << static_cast<int>(codec);
            return webrtc::kVideoCodecGeneric;
        }

        struct FrameMetadata {
            uint32_t rtp_timestamp;
            int64_t ntp_time_ms;
            int64_t capture_time_ms;
            webrtc::VideoRotation rotation;
            std::optional<webrtc::ColorSpace> color_space;
            int width;
            int height;
            webrtc::VideoContentType content;
            bool key_requested;
        };

        webrtc::EncodedImage encoded_image(const FrameMetadata& source, EncodedFrame&& frame) {
            webrtc::EncodedImage image;
            image.SetEncodedData(std::move(frame.data));
            image._encodedWidth = source.width;
            image._encodedHeight = source.height;
            image.SetRtpTimestamp(source.rtp_timestamp);
            image.SetSimulcastIndex(0);
            image.ntp_time_ms_ = source.ntp_time_ms;
            image.capture_time_ms_ = source.capture_time_ms;
            image.rotation_ = source.rotation;
            image.SetColorSpace(source.color_space);
            image.content_type_ = source.content;
            image._frameType =
                frame.key ? webrtc::VideoFrameType::kVideoFrameKey : webrtc::VideoFrameType::kVideoFrameDelta;
            image.qp_ = -1;
            image.timing_.flags = webrtc::VideoSendTiming::kInvalid;
            return image;
        }

        class AsyncFrames final {
        public:
            AsyncFrames(webrtc::H264PacketizationMode mode, uint64_t backend_id, const void* hardware_owner);
            [[nodiscard]] size_t pending();
            [[nodiscard]] webrtc::EncodedImageCallback* callback();
            void set_callback(webrtc::EncodedImageCallback* callback);
            void expect(FrameMetadata&& source);
            void forget(uint32_t rtp_timestamp);
            void clear();
            [[nodiscard]] std::optional<EncoderFault> take_fault();
            void deliver(uint32_t rtp_timestamp, std::expected<EncodedFrame, EncoderFault> frame);

        private:
            void wait_idle(std::unique_lock<std::mutex>& lock);

            const webrtc::H264PacketizationMode mode_;
            const uint64_t backend_id_;
            const void* hardware_owner_;
            bool active_logged_ = false;
            std::mutex mutex_;
            std::condition_variable idle_;
            std::thread::id delivering_;
            uint64_t generation_ = 0;
            webrtc::EncodedImageCallback* callback_ = nullptr;
            std::deque<FrameMetadata> pending_;
            std::optional<EncoderFault> fault_;
            webrtc::H264BitstreamParser parser_;
        };

        AsyncFrames::AsyncFrames(webrtc::H264PacketizationMode mode, uint64_t backend_id, const void* hardware_owner)
            : mode_(mode)
            , backend_id_(backend_id)
            , hardware_owner_(hardware_owner) {}

        size_t AsyncFrames::pending() {
            std::scoped_lock lock(mutex_);
            return pending_.size();
        }

        webrtc::EncodedImageCallback* AsyncFrames::callback() {
            std::scoped_lock lock(mutex_);
            return callback_;
        }

        void AsyncFrames::wait_idle(std::unique_lock<std::mutex>& lock) {
            if (delivering_ != std::this_thread::get_id())
                idle_.wait(lock, [this] { return delivering_ == std::thread::id{}; });
        }

        void AsyncFrames::set_callback(webrtc::EncodedImageCallback* callback) {
            std::unique_lock lock(mutex_);
            callback_ = callback;
            ++generation_;
            wait_idle(lock);
        }

        void AsyncFrames::expect(FrameMetadata&& source) {
            std::scoped_lock lock(mutex_);
            pending_.push_back(std::move(source));
        }

        void AsyncFrames::forget(uint32_t rtp_timestamp) {
            std::scoped_lock lock(mutex_);
            std::erase_if(pending_, [rtp_timestamp](const FrameMetadata& source) {
                return source.rtp_timestamp == rtp_timestamp;
            });
        }

        void AsyncFrames::clear() {
            std::unique_lock lock(mutex_);
            pending_.clear();
            fault_.reset();
            active_logged_ = false;
            ++generation_;
            wait_idle(lock);
        }

        std::optional<EncoderFault> AsyncFrames::take_fault() {
            std::scoped_lock lock(mutex_);
            return std::exchange(fault_, std::nullopt);
        }

        void AsyncFrames::deliver(uint32_t rtp_timestamp, std::expected<EncodedFrame, EncoderFault> frame) {
            std::unique_lock lock(mutex_);
            wait_idle(lock);
            const auto match = std::ranges::find(pending_, rtp_timestamp, &FrameMetadata::rtp_timestamp);
            if (match == pending_.end())
                return;

            std::vector<uint32_t> dropped;
            while (pending_.begin() != match) {
                dropped.push_back(pending_.front().rtp_timestamp);
                pending_.pop_front();
            }
            auto source = std::move(pending_.front());
            pending_.pop_front();

            bool encode = false;
            if (!frame) {
                if (!fault_)
                    fault_ = std::move(frame.error());
            } else if (!frame->data || !frame->data->size()) {
                dropped.push_back(rtp_timestamp);
            } else if (source.key_requested && !frame->key) {
                if (!fault_)
                    fault_ = EncoderFault{"Encoder did not produce the requested keyframe", false};
            } else {
                encode = true;
            }
            if (!encode && dropped.empty())
                return;

            const bool log_active = encode && !std::exchange(active_logged_, true);
            const auto generation = generation_;
            auto* callback = callback_;
            struct Delivery {
                AsyncFrames& owner;
                std::thread::id previous;
                ~Delivery() {
                    std::scoped_lock lock(owner.mutex_);
                    owner.delivering_ = previous;
                    owner.idle_.notify_all();
                }
            } delivery{*this, std::exchange(delivering_, std::this_thread::get_id())};
            lock.unlock();

            if (log_active)
                LOG_INFO() << "Hardware encoder output id=" << backend_id_ << " hardware_owner=" << hardware_owner_
                           << " path=hardware result=frame_encoded";
            std::optional<webrtc::EncodedImage> encoded;
            const bool key = encode && frame->key;
            if (encode) {
                encoded = encoded_image(source, std::move(*frame));
                h264_set_qp(parser_, *encoded);
            }
            if (!callback)
                return;
            for (const auto timestamp : dropped) {
                callback->OnFrameDropped(timestamp, 0, true);
                // A drop can unregister and re-register even the same callback.
                std::scoped_lock check(mutex_);
                if (generation_ != generation)
                    return;
            }
            if (encoded) {
                const auto info = h264_codec_info(mode_, key);
                callback->OnEncodedImage(*encoded, &info);
            }
        }

        class HardwareEncoder final : public webrtc::VideoEncoder {
        public:
            HardwareEncoder(const webrtc::SdpVideoFormat& format,
                            std::shared_ptr<HardwareEncoding> hardware,
                            EncoderBackendFactory make,
                            CleanupScheduler schedule_cleanup);
            ~HardwareEncoder() override;
            int InitEncode(const webrtc::VideoCodec* codec, const Settings& settings) override;
            int32_t RegisterEncodeCompleteCallback(webrtc::EncodedImageCallback* callback) override;
            int32_t Release() override;
            int32_t Encode(const webrtc::VideoFrame& frame,
                           const std::vector<webrtc::VideoFrameType>* frame_types) override;
            void SetRates(const RateControlParameters& rates) override;
            EncoderInfo GetEncoderInfo() const override;

        private:
            enum class State
            {
                Closed,
                Paused,
                Ready,
                Encoding,
                Failed
            };
            int open(int width, int height, const char* reason);
            std::shared_ptr<EncoderBackend> make_backend();
            void log_resources(const char* reason);
            void hardware_active();
            void attach_output();
            int fail(const EncoderFault& fault);
            int timed_out(const char* operation);
            void abandon(const char* operation);
            void close(const char* reason, bool reuse = false);
            template<class Function>
            auto run(utils::DeadlineWorker::Clock::duration deadline,
                     const char* operation,
                     Function function,
                     bool destroy_backend = false)
                -> std::expected<std::invoke_result_t<Function&, EncoderBackend&>, utils::Timeout>;
            std::optional<webrtc::CodecSpecificInfo>
            codec_info(webrtc::EncodedImage& image,
                       bool key,
                       std::optional<webrtc::ScalableVideoController::LayerFrameConfig>& layer);

            const VideoCodec codec_type_;
            const bool h264_main_;
            const webrtc::H264PacketizationMode h264_mode_;
            const std::shared_ptr<HardwareEncoding> hardware_;
            const EncoderBackendFactory make_;
            const CleanupScheduler schedule_cleanup_;
            utils::DeadlineWorker worker_;
            uint64_t backend_id_ = ++next_backend_id;
            std::shared_ptr<EncoderBackend> backend_;
            std::shared_ptr<CleanupTiming> cleanup_timing_ = std::make_shared<CleanupTiming>(hardware_.get());
            std::string name_;
            const bool trusted_rate_control_;
            State state_{State::Closed};
            webrtc::VideoCodec codec_{};
            webrtc::EncodedImageCallback* sync_callback_{};
            int width_{};
            int height_{};
            EncoderColour colour_;
            bool native_{};
            uint32_t sent_{};
            uint32_t bitrate_{};
            double fps_{};
            std::unique_ptr<webrtc::ScalableVideoController> controller_;
            webrtc::H264BitstreamParser parser_;
            std::shared_ptr<AsyncFrames> async_;
            std::optional<EncoderSettings> opened_settings_;
            const char* open_reason_ = "initial_frame";
            Clock::time_point last_resources_at_{};
            bool active_logged_ = false;
        };

        HardwareEncoder::HardwareEncoder(const webrtc::SdpVideoFormat& format,
                                         std::shared_ptr<HardwareEncoding> hardware,
                                         EncoderBackendFactory make,
                                         CleanupScheduler schedule_cleanup)
            : codec_type_(codec_of(format))
            , h264_main_(main_profile(format))
            , h264_mode_(h264_packetization_mode(format).value_or(webrtc::H264PacketizationMode::SingleNalUnit))
            , hardware_(std::move(hardware))
            , make_(std::move(make))
            , schedule_cleanup_(schedule_cleanup ? std::move(schedule_cleanup) : schedule_cleanup_sample)
            , backend_(make_backend())
            , name_(backend_->name())
            , trusted_rate_control_(backend_->trusted_rate_control()) {
            if (codec_type_ == VideoCodec::H264)
                async_ = std::make_shared<AsyncFrames>(h264_mode_, backend_id_, hardware_.get());
            attach_output();
        }
        HardwareEncoder::~HardwareEncoder() {
            close("destroy");
            if (async_)
                async_->set_callback(nullptr);
            if (!run(kHardwareInitDeadline, "destroy", [](EncoderBackend&) { return true; }, true))
                LOG_WARNING() << "Hardware encoder destruction timed out id=" << backend_id_;
        }

        std::shared_ptr<EncoderBackend> HardwareEncoder::make_backend() {
            auto backend = make_();
            auto* pointer = backend.get();
            return std::shared_ptr<EncoderBackend>(
                pointer,
                [backend = std::move(backend),
                 lifetime = hardware_->backend_lifetime(backend_id_)](EncoderBackend*) mutable {
                    backend.reset();
                    lifetime.reset();
                });
        }

        void HardwareEncoder::log_resources(const char* reason) {
            const auto now = Clock::now();
            const auto resources = hardware_->resources();
            LOG_INFO() << "Hardware encoder resources id=" << backend_id_ << " hardware_owner=" << hardware_.get()
                       << " encoder=" << name_ << " reason=" << reason
                       << " active_backend_objects=" << resources.active_backends
                       << " outstanding_operations=" << resources.outstanding_operations
                       << " pending_cleanup=" << resources.pending_cleanup
                       << " async_frames_pending=" << (async_ ? async_->pending() : 0) << " sample_interval_ms="
                       << (last_resources_at_ == Clock::time_point{} ? 0 : milliseconds(now - last_resources_at_));
            last_resources_at_ = now;
        }

        void HardwareEncoder::hardware_active() {
            if (active_logged_)
                return;
            active_logged_ = true;
            LOG_INFO() << "Hardware encoder output id=" << backend_id_ << " hardware_owner=" << hardware_.get()
                       << " encoder=" << name_ << " path=hardware result=frame_encoded";
        }

        void HardwareEncoder::attach_output() {
            if (!async_)
                return;
            if (!backend_->deliver_later(
                    [frames = async_](uint32_t rtp_timestamp, std::expected<EncodedFrame, EncoderFault> frame) {
                        frames->deliver(rtp_timestamp, std::move(frame));
                    }))
                async_.reset();
        }

        template<class Function>
        auto HardwareEncoder::run(utils::DeadlineWorker::Clock::duration deadline,
                                  const char* operation,
                                  Function function,
                                  bool destroy_backend)
            -> std::expected<std::invoke_result_t<Function&, EncoderBackend&>, utils::Timeout> {
            auto timing = cleanup_timing_;
            auto result = worker_.run(deadline,
                                      [owner = std::make_shared<BackendOperation>(hardware_->operation(),
                                                                                  std::move(backend_),
                                                                                  backend_id_,
                                                                                  timing),
                                       function = std::move(function),
                                       destroy_backend]() mutable {
                                          auto value = function(*owner->backend);
                                          if (destroy_backend)
                                              owner.reset();
                                          return std::pair(std::move(owner), std::move(value));
                                      });
            if (!result) {
                bool pending = false;
                {
                    std::scoped_lock lock(timing->mutex);
                    if (timing->phase != CleanupTiming::Phase::Finished) {
                        timing->retired_at = Clock::now();
                        timing->previous_sample_at = *timing->retired_at;
                        timing->operation = operation;
                        timing->pending = hardware_->pending_cleanup();
                        pending = true;
                    }
                }
                if (pending)
                    observe_cleanup(timing, backend_id_, schedule_cleanup_);
            }

            if (!result)
                return std::unexpected(result.error());
            if (result->first)
                backend_ = std::move(result->first->backend);
            return std::move(result->second);
        }

        void HardwareEncoder::close(const char* reason, bool reuse) {
            controller_.reset();
            if (async_)
                async_->clear();
            if (state_ != State::Encoding && (reuse || !opened_settings_))
                return;
            state_ = State::Ready;
            if (!reuse)
                opened_settings_.reset();
            const auto started = Clock::now();
            LOG_INFO() << "Hardware encoder close started id=" << backend_id_ << " hardware_owner=" << hardware_.get()
                       << " encoder=" << name_ << " reason=" << reason;
            auto closed = run(kHardwareInitDeadline, "close", [reuse](EncoderBackend& backend) {
                if (reuse)
                    backend.close();
                else
                    backend.release_resources();
                return true;
            });
            LOG_INFO() << "Hardware encoder close finished id=" << backend_id_ << " hardware_owner=" << hardware_.get()
                       << " encoder=" << name_ << " reason=" << reason << " result=" << (closed ? "ok" : "timeout")
                       << " duration_ms=" << milliseconds(Clock::now() - started);
            if (!closed)
                abandon("close timed out");
            log_resources("close");
        }

        void HardwareEncoder::abandon(const char* operation) {
            hardware_->mark_broken(operation);
            LOG_WARNING() << "Hardware encoder retired id=" << backend_id_ << " hardware_owner=" << hardware_.get()
                          << " encoder=" << name_ << " operation=" << operation << " size=" << width_ << "x" << height_
                          << " native=" << native_ << "; cleanup waits for the driver";
            backend_id_ = ++next_backend_id;
            backend_ = make_backend();
            cleanup_timing_ = std::make_shared<CleanupTiming>(hardware_.get());
            log_resources("retired");
            if (async_) {
                async_->clear();
                auto* callback = async_->callback();
                async_->set_callback(nullptr);
                async_ = std::make_shared<AsyncFrames>(h264_mode_, backend_id_, hardware_.get());
                attach_output();
                RegisterEncodeCompleteCallback(callback);
            }
        }

        int32_t HardwareEncoder::Release() {
            close("release");
            state_ = State::Closed;
            return WEBRTC_VIDEO_CODEC_OK;
        }

        int HardwareEncoder::fail(const EncoderFault& fault) {
            if (state_ != State::Failed)
                RTC_LOG(LS_WARNING) << name_ << ": " << fault.message << "; falling back to software";
            LOG_WARNING() << "Hardware encoder fallback_requested id=" << backend_id_
                          << " hardware_owner=" << hardware_.get() << " encoder=" << name_
                          << " reason=" << fault.message << " device_lost=" << fault.device_lost;
            hardware_->mark_broken(fault.message.c_str(), fault.device_lost);
            close("fault");
            state_ = State::Failed;
            return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
        }

        int HardwareEncoder::timed_out(const char* operation) {
            RTC_LOG(LS_WARNING) << name_ << ": " << operation << " timed out; falling back to software";
            LOG_WARNING() << "Hardware encoder fallback_requested id=" << backend_id_
                          << " hardware_owner=" << hardware_.get() << " encoder=" << name_ << " reason=" << operation
                          << " result=timeout";
            abandon(operation);
            controller_.reset();
            state_ = State::Failed;
            return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
        }

        int HardwareEncoder::open(int width, int height, const char* reason) {
            const auto started = Clock::now();
            const bool reopening = opened_settings_.has_value();
            const auto old = opened_settings_.value_or(EncoderSettings{codec_type_, h264_main_, 0, 0, 0, 0, {}, false});
            LOG_INFO() << "Hardware encoder " << (reopening ? "reopen" : "open") << " started id=" << backend_id_
                       << " hardware_owner=" << hardware_.get() << " encoder=" << name_ << " reason=" << reason
                       << " old_width=" << old.width << " old_height=" << old.height << " old_fps=" << old.fps
                       << " old_bitrate_bps=" << old.bitrate << " width=" << width << " height=" << height
                       << " fps=" << fps_ << " bitrate_bps=" << bitrate_ << " native=" << native_;
            close(reason, true);
            if (hardware_->broken()) {
                LOG_WARNING() << "Hardware encoder open finished id=" << backend_id_
                              << " hardware_owner=" << hardware_.get() << " reason=" << reason
                              << " result=unavailable duration_ms=" << milliseconds(Clock::now() - started);
                return fail({"hardware device unavailable", true});
            }
            const EncoderSettings
                settings{codec_type_, h264_main_, width, height, std::max(1U, bitrate_), fps_, colour_, native_};
            auto opened = run(kHardwareInitDeadline, "open", [settings](EncoderBackend& backend) {
                return backend.open(settings);
            });
            LOG_INFO() << "Hardware encoder " << (reopening ? "reopen" : "open") << " finished id=" << backend_id_
                       << " hardware_owner=" << hardware_.get() << " encoder=" << name_ << " reason=" << reason
                       << " result=" << (!opened ? "timeout" : (*opened ? "ok" : "error"))
                       << " duration_ms=" << milliseconds(Clock::now() - started)
                       << " error=" << (opened && !*opened ? opened->error().message : "");
            if (!opened)
                return timed_out("open");
            state_ = State::Encoding;
            if (!*opened)
                return fail(opened->error());
            name_ = backend_->name();
            opened_settings_ = settings;
            active_logged_ = false;
            open_reason_ = "frame_change";
            log_resources(reopening ? "reopened" : "opened");
            width_ = width;
            height_ = height;
            sent_ = 0;
            if (native_)
                RTC_LOG(LS_INFO) << name_ << ": encoding native frames (zero-copy) at " << width << "x" << height;
            if (codec_type_ == VideoCodec::Av1)
                controller_ = webrtc::CreateScalabilityStructure(webrtc::ScalabilityMode::kL1T1);
            return WEBRTC_VIDEO_CODEC_OK;
        }

        int HardwareEncoder::InitEncode(const webrtc::VideoCodec* codec, const Settings&) {
            Release();
            if (!codec || codec->codecType != webrtc_codec(codec_type_) || codec->width < 2 || codec->height < 2 ||
                codec->width % 2 || codec->height % 2 || codec->maxFramerate == 0 ||
                codec->maxFramerate > std::numeric_limits<uint32_t>::max() / 1000 ||
                codec->startBitrate > std::numeric_limits<uint32_t>::max() / 1000 ||
                codec->maxBitrate > std::numeric_limits<uint32_t>::max() / 1000)
                return WEBRTC_VIDEO_CODEC_ERR_PARAMETER;
            if (codec->numberOfSimulcastStreams > 1)
                return WEBRTC_VIDEO_CODEC_ERR_SIMULCAST_PARAMETERS_NOT_SUPPORTED;
            if (hardware_->broken() ||
                (codec_type_ == VideoCodec::H264 && h264_mode_ != webrtc::H264PacketizationMode::NonInterleaved)) {
                state_ = State::Failed;
                return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
            }
            if (codec->GetScalabilityMode().value_or(webrtc::ScalabilityMode::kL1T1) != webrtc::ScalabilityMode::kL1T1)
                return fail({"Only L1T1 is supported", false});
            codec_ = *codec;
            bitrate_ = codec_.startBitrate * 1000;
            if (codec_.maxBitrate)
                bitrate_ = std::min(bitrate_, codec_.maxBitrate * 1000);
            fps_ = codec_.maxFramerate;
            colour_ = {};
            native_ = false;
            open_reason_ = "initial_frame";
            width_ = codec_.width;
            height_ = codec_.height;
            sent_ = 0;
            state_ = bitrate_ ? State::Ready : State::Paused;
            return WEBRTC_VIDEO_CODEC_OK;
        }

        int32_t HardwareEncoder::RegisterEncodeCompleteCallback(webrtc::EncodedImageCallback* callback) {
            if (async_)
                async_->set_callback(callback);
            else
                sync_callback_ = callback;
            return WEBRTC_VIDEO_CODEC_OK;
        }

        void HardwareEncoder::SetRates(const RateControlParameters& rates) {
            if (state_ == State::Closed || state_ == State::Failed)
                return;
            uint32_t bitrate = rates.bitrate.get_sum_bps();
            if (!bitrate) {
                bitrate_ = 0;
                close("pause");
                open_reason_ = "resume";
                sent_ = 0;
                state_ = State::Paused;
                return;
            }
            if (!std::isfinite(rates.framerate_fps) || rates.framerate_fps < 1 ||
                rates.framerate_fps > std::numeric_limits<uint32_t>::max() / 1000)
                return;
            if (rates.bitrate.GetBitrate(0, 0) != bitrate) {
                fail({"Only L1T1 rates are supported", false});
                return;
            }
            if (codec_.maxBitrate)
                bitrate = std::min(bitrate, codec_.maxBitrate * 1000);
            const double fps = rates.framerate_fps;
            if (state_ != State::Encoding) {
                bitrate_ = bitrate;
                fps_ = fps;
                state_ = State::Ready;
                return;
            }
            const uint64_t bitrate_diff = bitrate > bitrate_ ? bitrate - bitrate_ : bitrate_ - bitrate;
            const bool bitrate_within_hysteresis =
                bitrate_ > 0 &&
                bitrate_diff * 100 < static_cast<uint64_t>(bitrate_) * kEncoderRateBitrateHysteresisPercent;
            const bool fps_within_hysteresis = std::abs(fps - fps_) <= kEncoderRateFpsHysteresis;
            if (bitrate_within_hysteresis && fps_within_hysteresis)
                return;
            const auto started = Clock::now();
            LOG_INFO() << "Hardware encoder rates started id=" << backend_id_ << " hardware_owner=" << hardware_.get()
                       << " encoder=" << name_ << " old_bitrate_bps=" << bitrate_ << " old_fps=" << fps_
                       << " bitrate_bps=" << bitrate << " fps=" << fps;
            auto changed = run(kHardwareFrameDeadline, "rate_change", [bitrate, fps](EncoderBackend& backend) {
                return backend.set_rates(bitrate, fps);
            });
            LOG_INFO() << "Hardware encoder rates finished id=" << backend_id_ << " hardware_owner=" << hardware_.get()
                       << " encoder=" << name_ << " result="
                       << (!changed ? "timeout"
                                    : (!*changed ? "error"
                                                 : (**changed == RateChange::Applied ? "applied" : "needs_reopen")))
                       << " duration_ms=" << milliseconds(Clock::now() - started);
            if (!changed) {
                timed_out("rate change");
                return;
            }
            if (!*changed) {
                fail(changed->error());
                return;
            }
            bitrate_ = bitrate;
            fps_ = fps;
            switch (**changed) {
                case RateChange::Applied:
                    if (opened_settings_) {
                        opened_settings_->bitrate = bitrate;
                        opened_settings_->fps = fps;
                    }
                    return;
                case RateChange::NeedsReopen:
                    close("rate_change", true);
                    open_reason_ = "rate_change";
                    state_ = State::Ready;
                    return;
            }
            LOG_ERROR() << "SetRates: no rate change " << static_cast<int>(**changed);
        }

        std::optional<webrtc::CodecSpecificInfo>
        HardwareEncoder::codec_info(webrtc::EncodedImage& image,
                                    bool key,
                                    std::optional<webrtc::ScalableVideoController::LayerFrameConfig>& layer) {
            switch (codec_type_) {
                case VideoCodec::Av1: {
                    if (key)
                        layer->Keyframe();
                    webrtc::CodecSpecificInfo info;
                    info.codecType = webrtc::kVideoCodecAV1;
                    info.scalability_mode = webrtc::ScalabilityMode::kL1T1;
                    info.generic_frame_info = controller_->OnEncodeDone(*layer);
                    if (key)
                        info.template_structure = controller_->DependencyStructure();
                    return info;
                }
                case VideoCodec::H264:
                    h264_set_qp(parser_, image);
                    return h264_codec_info(h264_mode_, key);
            }
            LOG_ERROR() << "codec_info: no codec " << static_cast<int>(codec_type_);
            return std::nullopt;
        }

        int32_t HardwareEncoder::Encode(const webrtc::VideoFrame& frame,
                                        const std::vector<webrtc::VideoFrameType>* frame_types) {
            if (last_resources_at_ == Clock::time_point{} ||
                Clock::now() - last_resources_at_ >= std::chrono::seconds(10))
                log_resources("interval");
            if (state_ == State::Failed)
                return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
            if (state_ == State::Closed || !(async_ ? async_->callback() : sync_callback_))
                return WEBRTC_VIDEO_CODEC_UNINITIALIZED;
            if (state_ == State::Paused ||
                (frame_types && !frame_types->empty() && frame_types->front() == webrtc::VideoFrameType::kEmptyFrame))
                return WEBRTC_VIDEO_CODEC_NO_OUTPUT;
            if (!frame.video_frame_buffer() || frame.width() < 2 || frame.height() < 2)
                return fail({"Invalid input dimensions", false});
            const int encode_width = frame.width() & ~1;
            const int encode_height = frame.height() & ~1;
            const EncoderColour colour = colour_of(frame.color_space());
            webrtc::scoped_refptr<webrtc::VideoFrameBuffer> buffer = frame.video_frame_buffer();
            if (encode_width != buffer->width() || encode_height != buffer->height()) {
                buffer = buffer->CropAndScale(0, 0, encode_width, encode_height, encode_width, encode_height);
                if (!buffer || buffer->width() != encode_width || buffer->height() != encode_height)
                    return fail({"Even dimension crop failed", false});
            }
            const bool native = backend_->native_input(*buffer);
            if (state_ == State::Ready || encode_width != width_ || encode_height != height_ || colour != colour_ ||
                native != native_) {
                const char* reason = state_ == State::Ready
                                         ? open_reason_
                                         : (encode_width != width_ || encode_height != height_
                                                ? "resize"
                                                : (native != native_ ? "input_path_change" : "colour_change"));
                colour_ = colour;
                native_ = native;
                const int result = open(encode_width, encode_height, reason);
                if (result != WEBRTC_VIDEO_CODEC_OK)
                    return result;
            }
            if (!native) {
                buffer = buffer->ToI420();
                if (!buffer)
                    return fail({"I420 conversion failed", false});
            }
            const bool requested_key =
                frame_types &&
                std::ranges::find(*frame_types, webrtc::VideoFrameType::kVideoFrameKey) != frame_types->end();
            std::optional<webrtc::ScalableVideoController::LayerFrameConfig> layer;
            if (controller_)
                layer = controller_->NextFrameConfig(requested_key).front();
            const bool force_key = layer ? layer->IsKeyframe() : requested_key || sent_ == 0;
            FrameMetadata source{
                .rtp_timestamp = frame.rtp_timestamp(),
                .ntp_time_ms = frame.ntp_time_ms(),
                .capture_time_ms = frame.render_time_ms(),
                .rotation = frame.rotation(),
                .color_space = frame.color_space(),
                .width = encode_width,
                .height = encode_height,
                .content = codec_.mode == webrtc::VideoCodecMode::kScreensharing
                               ? webrtc::VideoContentType::SCREENSHARE
                               : webrtc::VideoContentType::UNSPECIFIED,
                .key_requested = force_key,
            };
            if (async_) {
                if (auto fault = async_->take_fault())
                    return fail(*fault);
                async_->expect(std::move(source));
            }
            // A session's first frame also pays for the driver's deferred setup.
            auto result = run(sent_ == 0 ? kHardwareInitDeadline : kHardwareFrameDeadline,
                              "encode",
                              [buffer, timestamp = frame.rtp_timestamp(), force_key](EncoderBackend& backend) {
                                  return backend.encode(*buffer, timestamp, force_key);
                              });
            if (!result)
                return timed_out("encode");
            if (!*result) {
                if (async_)
                    async_->forget(frame.rtp_timestamp());
                return fail(result->error());
            }
            if (async_) {
                ++sent_;
                return WEBRTC_VIDEO_CODEC_OK;
            }
            if (!(*result)->data || !(*result)->data->size())
                return fail({"Encoder returned an empty frame", false});
            ++sent_;
            hardware_active();
            const bool key = (*result)->key;
            auto encoded = encoded_image(source, std::move(**result));
            const auto info = codec_info(encoded, key, layer);
            if (!info)
                return fail({"Unknown codec", false});
            const auto delivered = sync_callback_->OnEncodedImage(encoded, &*info);
            return delivered.error == webrtc::EncodedImageCallback::Result::OK ? WEBRTC_VIDEO_CODEC_OK
                                                                               : WEBRTC_VIDEO_CODEC_ERROR;
        }

        webrtc::VideoEncoder::EncoderInfo HardwareEncoder::GetEncoderInfo() const {
            EncoderInfo info;
            info.implementation_name = name_;
            info.is_hardware_accelerated = true;
            info.supports_simulcast = false;
            info.supports_native_handle = false;
            info.has_trusted_rate_controller = trusted_rate_control_;
            info.requested_resolution_alignment = 2;
            info.apply_alignment_to_all_simulcast_layers = true;
            info.scaling_settings = ScalingSettings::kOff;
            info.preferred_pixel_formats = {webrtc::VideoFrameBuffer::Type::kI420};
            return info;
        }
    } // namespace

    std::unique_ptr<webrtc::VideoEncoder> create_hardware_encoder(const webrtc::SdpVideoFormat& format,
                                                                  std::shared_ptr<HardwareEncoding> hardware,
                                                                  EncoderBackendFactory make,
                                                                  CleanupScheduler schedule_cleanup) {
        return std::make_unique<HardwareEncoder>(format,
                                                 std::move(hardware),
                                                 std::move(make),
                                                 std::move(schedule_cleanup));
    }

} // namespace driscord::media::detail
