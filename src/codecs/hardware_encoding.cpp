#include "media/video/codecs/hardware_encoding.hpp"

#include "media/media_config.hpp"

#include "rtc_base/logging.h"

#if defined(_WIN32)
#include "media/video/gpu/d3d11_device_win.hpp"
#endif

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
            RTC_LOG(LS_WARNING) << "Hardware video encoding: " << reason
                                << "; software video encoding until the next call";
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
#if defined(_WIN32)
                auto adapter = select_hardware_adapter(api ? *api : nullptr);
                if (!adapter)
                    return std::unexpected(api ? adapter.error() : api.error());
                return HardwareDevice{api ? *api : nullptr,
                                      adapter->nvenc,
                                      adapter->d3d,
                                      adapter->backend,
                                      adapter->mft_name};
#else
                if (!api)
                    return std::unexpected(api.error());
                auto device = find_nvenc_device(*api);
                if (!device)
                    return std::unexpected(device.error());
                return HardwareDevice{*api, *device, nullptr, HardwareBackend::Nvenc, {}};
#endif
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
        RTC_LOG(LS_INFO) << "Hardware video encoding: " << probed->error() << "; using software video encoding";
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
        if (!hardware)
            return VideoCodec::Av1;
        switch (hardware->backend) {
            case HardwareBackend::MediaFoundation:
                return software_h264_ ? VideoCodec::H264 : VideoCodec::Av1;
            case HardwareBackend::Nvenc:
                return !hardware->device.av1.supported && software_h264_ && hardware->device.h264.supported
                           ? VideoCodec::H264
                           : VideoCodec::Av1;
        }
        LOG_ERROR() << "screen_codec: no backend " << static_cast<int>(hardware->backend);
        return VideoCodec::Av1;
    }

} // namespace driscord::media::detail
