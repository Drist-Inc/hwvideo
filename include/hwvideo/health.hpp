#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

namespace hwvideo {

    enum class FaultKind : uint8_t
    {
        Config,
        DeviceLost,
        Timeout,
    };

    // Unified aggregate fault descriptor shared by hardware encoders and decoders.
    // Construct via `config()`, `device()`, or `timeout()` to keep `kind` and `device_lost`
    // in sync; aggregate initialization (`EncoderFault{"msg"}` / `EncoderFault{"msg", true}`)
    // remains supported for backwards compatibility.
    struct HardwareFault {
        std::string message;
        bool device_lost = false;
        FaultKind kind = FaultKind::Config;

        [[nodiscard]] bool is_device_lost() const noexcept { return device_lost || kind == FaultKind::DeviceLost; }
        [[nodiscard]] FaultKind effective_kind() const noexcept {
            return device_lost ? FaultKind::DeviceLost : kind;
        }

        [[nodiscard]] static HardwareFault config(std::string msg) {
            return HardwareFault{std::move(msg), false, FaultKind::Config};
        }

        [[nodiscard]] static HardwareFault device(std::string msg) {
            return HardwareFault{std::move(msg), true, FaultKind::DeviceLost};
        }

        [[nodiscard]] static HardwareFault timeout(std::string msg) {
            return HardwareFault{std::move(msg), false, FaultKind::Timeout};
        }
    };

    using EncoderFault = HardwareFault;
    using DecoderFault = HardwareFault;

    // Shared hardware circuit-breaker and live resource tracker for both encoders and decoders.
    class HardwareHealth final : public std::enable_shared_from_this<HardwareHealth> {
    public:
        struct Resources {
            size_t active_backends = 0;
            size_t outstanding_operations = 0;
            size_t pending_cleanup = 0;
        };

        void mark_broken(std::string reason, bool device_lost = false);
        void mark_broken(std::string reason, FaultKind kind);
        void reset();
        [[nodiscard]] bool broken() const noexcept;
        [[nodiscard]] bool device_lost() const noexcept;
        [[nodiscard]] FaultKind last_fault_kind() const noexcept;
        [[nodiscard]] std::string last_error() const;
        [[nodiscard]] Resources resources() const noexcept;

        [[nodiscard]] std::shared_ptr<void> track_backend();
        [[nodiscard]] std::shared_ptr<void> track_operation();
        [[nodiscard]] std::shared_ptr<void> track_pending_cleanup();

    private:
        std::atomic<bool> broken_{false};
        std::atomic<bool> device_lost_{false};
        std::atomic<FaultKind> fault_kind_{FaultKind::Config};
        std::atomic<size_t> active_backends_{0};
        std::atomic<size_t> outstanding_operations_{0};
        std::atomic<size_t> pending_cleanup_{0};
        mutable std::mutex error_mutex_;
        std::string last_error_;
    };

} // namespace hwvideo
