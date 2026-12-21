#pragma once

#include "media/enums.hpp"
#include "media/types.hpp"
#include "media/video/codecs/adapter_choice.hpp"
#include "media/video/codecs/nvenc_api.hpp"
#include "utils/delayed_worker.hpp"
#include "utils/metrics.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace driscord::media::detail {

    using NvencLoader = std::function<std::expected<std::shared_ptr<NvencApi>, std::string>()>;

    struct DecodeSupport {
        bool av1 = false;
        bool h264 = false;

        bool operator==(const DecodeSupport&) const = default;
    };

    using DecodeProbe = std::function<DecodeSupport(int64_t adapter_luid)>;

    struct HardwareDevice {
        std::shared_ptr<NvencApi> api;
        NvencDevice device;
        std::shared_ptr<D3dDevice> d3d;
        HardwareBackend backend = HardwareBackend::Nvenc;
        std::string mft_name;
        std::string id;
        std::string name;
    };

    struct EncoderResources {
        unsigned active_backends = 0;
        unsigned outstanding_operations = 0;
        unsigned pending_cleanup = 0;
    };

    class HardwareEncoding final : public std::enable_shared_from_this<HardwareEncoding> {
    public:
        HardwareEncoding(NvencLoader load, bool software_h264, DecodeProbe decode_probe = {});

        void set_mode(VideoEncodingMode mode);
        [[nodiscard]] VideoEncodingMode mode() const;
        void set_encoder(std::string id);
        [[nodiscard]] std::string encoder() const;
        [[nodiscard]] std::vector<VideoEncoderInfo> available_encoders();
        void list_encoders(std::function<void(std::vector<VideoEncoderInfo>)> done);
        void new_call();
        void release_idle();
        void mark_broken(const char* reason, bool device_lost = true);
        [[nodiscard]] std::shared_ptr<void> operation();
        [[nodiscard]] std::shared_ptr<void> backend_lifetime(uint64_t backend_id);
        [[nodiscard]] std::shared_ptr<void> pending_cleanup();
        [[nodiscard]] EncoderResources resources() const;
        bool retry(utils::MetricsClock::time_point now);
        [[nodiscard]] bool broken() const;
        [[nodiscard]] std::optional<HardwareDevice> device();
        [[nodiscard]] std::optional<HardwareDevice> device_snapshot() const;
        [[nodiscard]] VideoCodec screen_codec();
        void set_render_adapter(int64_t luid);
        [[nodiscard]] int64_t render_adapter() const;
        [[nodiscard]] DecodeSupport decode_support();

    private:
        enum class State
        {
            Pending,
            Ready,
            Retry,
            Unavailable,
            Broken
        };

        void probe_if_pending();
        void release_if_pending_idle();

        const NvencLoader load_;
        const bool software_h264_;
        const DecodeProbe decode_probe_;
        std::mutex probe_mutex_;
        utils::DeadlineWorker worker_;
        mutable std::mutex mutex_;
        std::string encoder_ = "software";
        int64_t render_adapter_ = 0;
        std::map<int64_t, DecodeSupport> decode_support_;
        std::mutex decode_probe_mutex_;
        utils::DeadlineWorker decode_worker_;
        utils::DelayedWorker discovery_worker_;
        State state_ = State::Pending;
        bool release_when_idle_ = false;
        HardwareDevice found_;
        utils::MetricsClock::time_point retry_at_{};
        const std::shared_ptr<std::atomic<unsigned>> operations_ = std::make_shared<std::atomic<unsigned>>(0);
        const std::shared_ptr<std::atomic<unsigned>> backends_ = std::make_shared<std::atomic<unsigned>>(0);
        const std::shared_ptr<std::atomic<unsigned>> cleanup_ = std::make_shared<std::atomic<unsigned>>(0);
    };

} // namespace driscord::media::detail
