#include "media/video/codecs/hardware_encoding.hpp"
#include "media/media_config.hpp"
#include "media/video/codecs/device_discovery.hpp"
#include "rtc_base/logging.h"
#include "utils/log.hpp"
#include <algorithm>
#include <utility>

namespace driscord::media::detail {
    using Clock = utils::MetricsClock;

    namespace {
        VideoEncodingMode backend_mode(HardwareBackend backend) {
            switch (backend) {
                case HardwareBackend::Nvenc:
                    return VideoEncodingMode::Nvenc;
                case HardwareBackend::MediaFoundation:
                    return VideoEncodingMode::WindowsH264;
                case HardwareBackend::Vaapi:
                    return VideoEncodingMode::Vaapi;
                case HardwareBackend::VideoToolbox:
                    return VideoEncodingMode::VideoToolbox;
            }
            LOG_ERROR() << "Hardware video encoding: invalid backend " << static_cast<int>(backend);
            return VideoEncodingMode::Software;
        }
    } // namespace

    HardwareEncoding::HardwareEncoding(NvencLoader load, bool software_h264, DecodeProbe decode_probe)
        : load_(std::move(load))
        , software_h264_(software_h264)
        , decode_probe_(std::move(decode_probe)) {}
    void HardwareEncoding::set_mode(VideoEncodingMode mode) {
        switch (mode) {
            case VideoEncodingMode::Software:
                return set_encoder("software");
            case VideoEncodingMode::Nvenc:
                return set_encoder("nvenc");
            case VideoEncodingMode::WindowsH264:
                return set_encoder("mf");
            case VideoEncodingMode::Vaapi:
            case VideoEncodingMode::VideoToolbox:
                break;
        }
        LOG_ERROR() << "Hardware video encoding: a device identifier is required for mode " << static_cast<int>(mode);
    }
    VideoEncodingMode HardwareEncoding::mode() const {
        std::scoped_lock lock(mutex_);
        if (encoder_ == "auto")
            return found_.id.empty() ? VideoEncodingMode::Software : backend_mode(found_.backend);
        return encoding_mode(encoder_).value_or(VideoEncodingMode::Software);
    }
    void HardwareEncoding::set_encoder(std::string id) {
#if defined(__ANDROID__)
        if (id != "software" && id != "auto") {
            LOG_INFO() << "Video encoder '" << id << "' is unavailable on Android; using software video encoding";
            id = "auto";
        }
#endif
        if (!encoding_mode(id)) {
            RTC_LOG(LS_WARNING) << "Unknown video encoder: " << id;
            return;
        }
        LOG_INFO() << "Video encoder: " << id;
        std::scoped_lock lock(mutex_);
        if (encoder_ == id)
            return;
        encoder_ = std::move(id);
        state_ = State::Pending;
        found_ = {};
    }
    std::string HardwareEncoding::encoder() const {
        std::scoped_lock lock(mutex_);
        return encoder_;
    }
    std::vector<VideoEncoderInfo> HardwareEncoding::available_encoders() {
        utils::DeadlineWorker discovery;
        auto result = discovery.run(kHardwareInitDeadline * 4,
                                    [load = load_, h264 = software_h264_] { return discover(load, h264); });
        return result ? std::move(*result) : default_encoders();
    }
    void HardwareEncoding::list_encoders(std::function<void(std::vector<VideoEncoderInfo>)> done) {
        discovery_worker_.schedule([load = load_, h264 = software_h264_, done = std::move(done)] {
            utils::DeadlineWorker discovery;
            auto result = discovery.run(kHardwareInitDeadline * 4, [load, h264] { return discover(load, h264); });
            done(result ? std::move(*result) : default_encoders());
        });
    }
    void HardwareEncoding::new_call() {
        std::scoped_lock lock(mutex_);
        release_when_idle_ = false;
        if (state_ != State::Broken || operations_->load() != 0)
            return;
        state_ = State::Pending;
        found_ = {};
    }
    void HardwareEncoding::release_idle() {
        HardwareDevice released;
        {
            std::scoped_lock lock(mutex_);
            if (state_ != State::Ready)
                return;
            if (operations_->load() != 0 || backends_->load() != 0 || cleanup_->load() != 0) {
                release_when_idle_ = true;
                return;
            }
            release_when_idle_ = false;
            released = std::move(found_);
            found_ = {};
            state_ = State::Pending;
        }
        if (!released.id.empty()) {
            LOG_INFO() << "Hardware video encoding: released idle device " << released.id << " on " << released.name;
        }
    }
    void HardwareEncoding::release_if_pending_idle() {
        HardwareDevice released;
        {
            std::scoped_lock lock(mutex_);
            if (!release_when_idle_ || state_ != State::Ready || operations_->load() != 0 || backends_->load() != 0 ||
                cleanup_->load() != 0)
                return;
            release_when_idle_ = false;
            released = std::move(found_);
            found_ = {};
            state_ = State::Pending;
        }
        if (!released.id.empty()) {
            LOG_INFO() << "Hardware video encoding: released idle device " << released.id << " on " << released.name;
        }
    }
    void HardwareEncoding::mark_broken(const char* reason, bool device_lost) {
        std::scoped_lock lock(mutex_);
        RTC_LOG(LS_WARNING) << "Hardware video encoding: " << reason << "; retrying after a cooldown";
        if (device_lost || state_ == State::Broken)
            state_ = State::Broken;
        else
            state_ = State::Retry;
        retry_at_ = Clock::now() + kHardwareRetryInterval;
    }
    std::shared_ptr<void> HardwareEncoding::operation() {
        ++*operations_;
        return std::shared_ptr<void>(nullptr, [self = weak_from_this(), pending = operations_](void*) {
            if (--*pending == 0) {
                if (auto locked = self.lock())
                    locked->release_if_pending_idle();
            }
        });
    }
    std::shared_ptr<void> HardwareEncoding::backend_lifetime(uint64_t backend_id) {
        ++*backends_;
        return std::shared_ptr<void>(
            nullptr,
            [self = weak_from_this(), active = backends_, backend_id, hardware_owner = static_cast<const void*>(this)](
                void*) {
                const auto remaining = --*active;
                LOG_INFO() << "Hardware encoder backend released id=" << backend_id
                           << " hardware_owner=" << hardware_owner << " active_backend_objects=" << remaining;
                if (remaining == 0) {
                    if (auto locked = self.lock())
                        locked->release_if_pending_idle();
                }
            });
    }
    std::shared_ptr<void> HardwareEncoding::pending_cleanup() {
        ++*cleanup_;
        return std::shared_ptr<void>(
            nullptr,
            [self = weak_from_this(), pending = cleanup_, hardware_owner = static_cast<const void*>(this)](void*) {
                const auto remaining = --*pending;
                LOG_INFO() << "Hardware encoder cleanup resources hardware_owner=" << hardware_owner
                           << " pending_cleanup=" << remaining;
                if (remaining == 0) {
                    if (auto locked = self.lock())
                        locked->release_if_pending_idle();
                }
            });
    }
    EncoderResources HardwareEncoding::resources() const {
        return {backends_->load(), operations_->load(), cleanup_->load()};
    }
    bool HardwareEncoding::retry(Clock::time_point now) {
        std::scoped_lock lock(mutex_);
        if (encoder_ == "software" || now < retry_at_ || operations_->load() != 0)
            return false;
        switch (state_) {
            case State::Pending:
            case State::Ready:
                return false;
            case State::Retry:
                state_ = State::Ready;
                break;
            case State::Unavailable:
            case State::Broken:
                state_ = State::Pending;
                found_ = {};
                break;
        }
        retry_at_ = now + kHardwareRetryInterval;
        LOG_INFO() << "Hardware video encoding: retrying GPU encoding";
        return true;
    }
    bool HardwareEncoding::broken() const {
        std::scoped_lock lock(mutex_);
        return state_ == State::Broken;
    }
    void HardwareEncoding::probe_if_pending() {
#if defined(__ANDROID__)
        std::scoped_lock lock(mutex_);
        if (state_ == State::Pending)
            state_ = State::Unavailable;
#else
        std::scoped_lock probe_lock(probe_mutex_);
        std::string selected;
        {
            std::scoped_lock lock(mutex_);
            if (state_ != State::Pending || encoder_ == "software")
                return;
            selected = encoder_;
        }
        const auto automatic = selected == "auto";
        auto result = worker_.run(automatic ? kHardwareInitDeadline * 2 : kHardwareInitDeadline,
                                  [operation = operation(), load = load_, selected, automatic, h264 = software_h264_] {
                                      return automatic ? probe_auto(load, h264) : probe(load, selected);
                                  });
        std::scoped_lock lock(mutex_);
        if (state_ != State::Pending || encoder_ != selected)
            return;
        if (!result) {
            RTC_LOG(LS_WARNING) << "Hardware video encoding: probe timed out; retrying after a cooldown";
            state_ = State::Broken;
            retry_at_ = Clock::now() + kHardwareRetryInterval;
        } else if (*result) {
            found_ = std::move(**result);
            state_ = State::Ready;
            LOG_INFO() << "Hardware video encoding: " << found_.id << " on " << found_.name;
        } else {
            LOG_WARNING() << "Hardware video encoding: " << result->error() << "; using software video encoding";
            state_ = State::Unavailable;
            retry_at_ = Clock::now() + kHardwareRetryInterval;
        }
#endif
    }
    std::optional<HardwareDevice> HardwareEncoding::device() {
        if (encoder() == "software")
            return std::nullopt;
        probe_if_pending();
        return device_snapshot();
    }
    std::optional<HardwareDevice> HardwareEncoding::device_snapshot() const {
        std::scoped_lock lock(mutex_);
        return state_ == State::Ready || state_ == State::Retry ? std::optional(found_) : std::nullopt;
    }
    VideoCodec HardwareEncoding::screen_codec() {
        if (encoder() == "auto")
            probe_if_pending();
        switch (mode()) {
            case VideoEncodingMode::WindowsH264:
            case VideoEncodingMode::Vaapi:
            case VideoEncodingMode::VideoToolbox:
                return software_h264_ ? VideoCodec::H264 : VideoCodec::Av1;
            case VideoEncodingMode::Software:
                return VideoCodec::Av1;
            case VideoEncodingMode::Nvenc: {
                const auto hardware = device();
                return hardware && !hardware->device.av1.supported && software_h264_ && hardware->device.h264.supported
                           ? VideoCodec::H264
                           : VideoCodec::Av1;
            }
        }
        LOG_ERROR() << "screen_codec: invalid encoding mode";
        return VideoCodec::Av1;
    }
    void HardwareEncoding::set_render_adapter(int64_t luid) {
        {
            std::scoped_lock lock(mutex_);
            render_adapter_ = luid;
        }
        discovery_worker_.schedule([this] { (void) decode_support(); });
    }
    int64_t HardwareEncoding::render_adapter() const {
        std::scoped_lock lock(mutex_);
        return render_adapter_;
    }
    DecodeSupport HardwareEncoding::decode_support() {
        if (!decode_probe_ || encoder() == "software")
            return {};
        std::scoped_lock probe_lock(decode_probe_mutex_);
        int64_t luid = 0;
        {
            std::scoped_lock lock(mutex_);
            luid = render_adapter_;
            if (const auto found = decode_support_.find(luid); found != decode_support_.end())
                return found->second;
        }
        const auto result =
            decode_worker_.run(kHardwareInitDeadline, [probe = decode_probe_, luid] { return probe(luid); });
        if (!result)
            LOG_WARNING() << "Hardware video decoding: probe timed out; using software video decoding";
        const auto support = result.value_or(DecodeSupport{});
        std::scoped_lock lock(mutex_);
        decode_support_.emplace(luid, support);
        return support;
    }
} // namespace driscord::media::detail
