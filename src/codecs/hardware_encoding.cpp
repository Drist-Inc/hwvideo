#include "media/video/codecs/hardware_encoding.hpp"

#include "media/media_config.hpp"

#include "rtc_base/logging.h"

#include <utility>

namespace driscord::media::detail {

    HardwareEncoding::HardwareEncoding(NvencLoader load, bool software_h264)
        : load_(std::move(load))
        , software_h264_(software_h264) {}

    void HardwareEncoding::set_enabled(bool enabled) {
        std::scoped_lock lock(mutex_);
        enabled_ = enabled;
    }

    bool HardwareEncoding::enabled() const {
        std::scoped_lock lock(mutex_);
        return enabled_;
    }

    void HardwareEncoding::new_call() {
        std::scoped_lock lock(mutex_);
        if (state_ != State::Broken)
            return;
        state_ = State::Pending;
        found_ = {};
    }

    void HardwareEncoding::mark_broken(const char* reason) {
        std::scoped_lock lock(mutex_);
        if (state_ != State::Broken)
            RTC_LOG(LS_WARNING) << "NVENC: " << reason << "; software video encoding until the next call";
        state_ = State::Broken;
    }

    bool HardwareEncoding::broken() const {
        std::scoped_lock lock(mutex_);
        return state_ == State::Broken;
    }

    void HardwareEncoding::probe_if_pending() {
        std::scoped_lock probe_lock(probe_mutex_);
        {
            std::scoped_lock lock(mutex_);
            if (state_ != State::Pending)
                return;
        }
        auto probed =
            worker_.run(kHardwareInitDeadline, [load = load_]() -> std::expected<HardwareDevice, std::string> {
                auto api = load();
                if (!api)
                    return std::unexpected(api.error());
                auto device = find_nvenc_device(*api);
                if (!device)
                    return std::unexpected(device.error());
                return HardwareDevice{*api, *device};
            });
        if (!probed) {
            mark_broken("probe timed out");
            return;
        }
        std::scoped_lock lock(mutex_);
        if (state_ != State::Pending)
            return;
        if (*probed) {
            found_ = std::move(**probed);
            state_ = State::Ready;
            return;
        }
        RTC_LOG(LS_INFO) << "NVENC: " << probed->error() << "; using software video encoding";
        state_ = State::Unavailable;
    }

    std::optional<HardwareDevice> HardwareEncoding::device() {
        if (!enabled())
            return std::nullopt;
        probe_if_pending();
        std::scoped_lock lock(mutex_);
        if (state_ != State::Ready)
            return std::nullopt;
        return found_;
    }

    VideoCodec HardwareEncoding::screen_codec() {
        const auto hardware = device();
        if (!hardware || hardware->device.av1.supported)
            return VideoCodec::Av1;
        return software_h264_ && hardware->device.h264.supported ? VideoCodec::H264 : VideoCodec::Av1;
    }

} // namespace driscord::media::detail
