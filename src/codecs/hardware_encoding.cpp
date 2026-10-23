#include "media/video/codecs/hardware_encoding.hpp"
#include "media/media_config.hpp"
#include "rtc_base/logging.h"
#include "utils/log.hpp"
#if defined(_WIN32)
#include "media/video/codecs/hardware_adapter_win.hpp"
#elif !defined(__ANDROID__)
#include "media/video/codecs/platform_h264.hpp"
#endif
#include <algorithm>
#include <charconv>
#include <utility>

namespace driscord::media::detail {
    namespace {
        std::optional<VideoEncodingMode> encoding_mode(std::string_view id) {
            if (id == "software" || id == "auto")
                return VideoEncodingMode::Software;
            if (id == "nvenc" || id.starts_with("nvenc:"))
                return VideoEncodingMode::Nvenc;
            if (id == "mf" || id.starts_with("mf:"))
                return VideoEncodingMode::WindowsH264;
            if (id.starts_with("vaapi:"))
                return VideoEncodingMode::Vaapi;
            if (id.starts_with("videotoolbox:"))
                return VideoEncodingMode::VideoToolbox;
            return std::nullopt;
        }
        template<typename Integer>
        std::optional<Integer> adapter_id(const std::string& id) {
            const auto separator = id.find(':');
            if (separator == std::string::npos)
                return std::nullopt;
            Integer value{};
            const auto end = id.data() + id.size();
            const auto result = std::from_chars(id.data() + separator + 1, end, value);
            return result.ec == std::errc{} && result.ptr == end ? std::optional(value) : std::nullopt;
        }
#if !defined(__ANDROID__)
        std::string nvenc_label(const NvencDevice& device) {
            if (device.av1.supported && device.h264.supported)
                return " / NVENC (AV1, H.264)";
            return device.av1.supported ? " / NVENC (AV1)" : " / NVENC (H.264)";
        }
#endif
        std::vector<VideoEncoderInfo> default_encoders() {
#if defined(__ANDROID__)
            return {{"auto", "Automatic"}, {"software", "CPU (software)"}};
#else
            return {{"auto", "Automatic (GPU first)"}, {"software", "CPU (software)"}};
#endif
        }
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
        std::vector<VideoEncoderInfo> discover(const NvencLoader& load, bool h264) {
            auto result = default_encoders();
#if defined(__ANDROID__)
            (void) load;
            (void) h264;
#elif defined(_WIN32)
            auto api = load();
            for (const auto& adapter : enumerate_hardware_adapters(api ? *api : nullptr)) {
                const auto& id = adapter.d3d->id;
                if (adapter.backend == HardwareBackend::Nvenc)
                    result.push_back({"nvenc:" + id, adapter.d3d->name + nvenc_label(adapter.nvenc)});
                else if (h264) {
                    const auto usable = probe_hardware_h264(adapter.d3d->luid);
                    result.push_back({"mf:" + id,
                                      adapter.d3d->name + " / Windows H.264",
                                      usable.has_value(),
                                      usable ? "" : usable.error()});
                }
            }
#else
#if !defined(__APPLE__)
            if (auto api = load()) {
                for (const auto& device : find_nvenc_devices(*api))
                    result.push_back({"nvenc:" + std::to_string(device.ordinal),
                                      nvenc_device_name(*api, device.ordinal) + nvenc_label(device)});
            }
#else
            (void) load;
#endif
            if (h264) {
                auto platform = platform_h264_encoders();
                result.insert(result.end(),
                              std::make_move_iterator(platform.begin()),
                              std::make_move_iterator(platform.end()));
            }
#endif
            return result;
        }
#if !defined(__ANDROID__)
        std::expected<HardwareDevice, std::string> probe(const NvencLoader& load, const std::string& id) {
            const auto mode = encoding_mode(id);
            if (!mode || *mode == VideoEncodingMode::Software)
                return std::unexpected("No hardware encoder selected");
#if defined(_WIN32)
            if (*mode != VideoEncodingMode::Nvenc && *mode != VideoEncodingMode::WindowsH264)
                return std::unexpected("Selected encoder is unavailable on Windows");
            const auto separator = id.find(':');
            const auto suffix =
                separator == std::string::npos ? std::string_view{} : std::string_view(id).substr(separator + 1);
            const std::optional<std::string_view> persistent_id =
                suffix.starts_with("pci-") ? std::optional(suffix) : std::nullopt;
            if (id.contains(':') && !persistent_id && !adapter_id<int64_t>(id))
                return std::unexpected("Invalid GPU identifier");
            std::shared_ptr<NvencApi> api;
            if (*mode == VideoEncodingMode::Nvenc) {
                auto loaded = load();
                if (!loaded)
                    return std::unexpected(loaded.error());
                api = *loaded;
            }
            auto adapter = select_hardware_adapter(api,
                                                   *mode == VideoEncodingMode::Nvenc ? HardwareBackend::Nvenc
                                                                                     : HardwareBackend::MediaFoundation,
                                                   adapter_id<int64_t>(id),
                                                   persistent_id);
            if (!adapter)
                return std::unexpected(adapter.error());
            if (adapter->backend == HardwareBackend::MediaFoundation) {
                if (auto usable = probe_hardware_h264(adapter->d3d->luid); !usable)
                    return std::unexpected(usable.error());
            }
            return HardwareDevice{api,
                                  adapter->nvenc,
                                  adapter->d3d,
                                  adapter->backend,
                                  adapter->mft_name,
                                  id,
                                  adapter->d3d->name};
#else
            if (*mode == VideoEncodingMode::Nvenc) {
                if (id.contains(':') && !adapter_id<int>(id))
                    return std::unexpected("Invalid NVIDIA GPU identifier");
                auto api = load();
                if (!api)
                    return std::unexpected(api.error());
                auto device = find_nvenc_device(*api, nullptr, adapter_id<int>(id));
                if (!device)
                    return std::unexpected(device.error());
                return HardwareDevice{*api,
                                      *device,
                                      nullptr,
                                      HardwareBackend::Nvenc,
                                      {},
                                      id,
                                      nvenc_device_name(*api, device->ordinal)};
            }
            const auto encoders = platform_h264_encoders();
            const auto found = std::ranges::find(encoders, id, &VideoEncoderInfo::id);
            if (found == encoders.end())
                return std::unexpected("Selected hardware H.264 encoder is unavailable");
            return HardwareDevice{nullptr,
                                  {},
                                  nullptr,
                                  *mode == VideoEncodingMode::Vaapi ? HardwareBackend::Vaapi
                                                                    : HardwareBackend::VideoToolbox,
                                  {},
                                  id,
                                  found->name};
#endif
        }
        std::expected<HardwareDevice, std::string> probe_auto(const NvencLoader& load, bool h264) {
            std::string error = "No hardware encoder found";
#if !defined(__APPLE__)
            if (auto found = probe(load, "nvenc"))
                return found;
            else
                error = found.error();
#endif
            if (!h264)
                return std::unexpected(error);
#if defined(_WIN32)
            return probe(load, "mf");
#else
            for (const auto& encoder : platform_h264_encoders()) {
                if (encoder.available)
                    return probe(load, encoder.id);
            }
            return std::unexpected(error);
#endif
        }
#endif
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
        if (state_ != State::Broken || operations_->load() != 0)
            return;
        state_ = State::Pending;
        found_ = {};
    }
    void HardwareEncoding::mark_broken(const char* reason, bool device_lost) {
        std::scoped_lock lock(mutex_);
        RTC_LOG(LS_WARNING) << "Hardware video encoding: " << reason << "; retrying after a cooldown";
        if (device_lost || state_ == State::Broken)
            state_ = State::Broken;
        else
            state_ = State::Retry;
        retry_at_ = std::chrono::steady_clock::now() + kHardwareRetryInterval;
    }
    std::shared_ptr<void> HardwareEncoding::operation() {
        ++*operations_;
        return std::shared_ptr<void>(nullptr, [pending = operations_](void*) { --*pending; });
    }
    bool HardwareEncoding::retry(std::chrono::steady_clock::time_point now) {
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
            retry_at_ = std::chrono::steady_clock::now() + kHardwareRetryInterval;
        } else if (*result) {
            found_ = std::move(**result);
            state_ = State::Ready;
            LOG_INFO() << "Hardware video encoding: " << found_.id << " on " << found_.name;
        } else {
            LOG_WARNING() << "Hardware video encoding: " << result->error() << "; using software video encoding";
            state_ = State::Unavailable;
            retry_at_ = std::chrono::steady_clock::now() + kHardwareRetryInterval;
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
