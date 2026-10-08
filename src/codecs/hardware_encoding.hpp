#pragma once

#include "media/types.hpp"
#include "media/video/codecs/nvenc_api.hpp"
#include "media/video/gpu/adapter_choice.hpp"
#include "utils/delayed_worker.hpp"

#include <expected>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

namespace driscord::media::detail {

    using NvencLoader = std::function<std::expected<std::shared_ptr<NvencApi>, std::string>()>;

    struct HardwareDevice {
        std::shared_ptr<NvencApi> api;
        NvencDevice device;
        std::shared_ptr<D3dDevice> d3d;
        HardwareBackend backend = HardwareBackend::Nvenc;
        std::string mft_name;
    };

    class HardwareEncoding final {
    public:
        HardwareEncoding(NvencLoader load, bool software_h264);

        void set_enabled(bool enabled);
        [[nodiscard]] bool enabled() const;
        void new_call();
        void mark_broken(const char* reason);
        [[nodiscard]] bool broken() const;
        [[nodiscard]] std::optional<HardwareDevice> device();
        [[nodiscard]] VideoCodec screen_codec();

    private:
        enum class State
        {
            Pending,
            Ready,
            Unavailable,
            Broken
        };

        void probe_if_pending();

        const NvencLoader load_;
        const bool software_h264_;
        std::mutex probe_mutex_;
        utils::DeadlineWorker worker_;
        mutable std::mutex mutex_;
        bool enabled_ = false;
        State state_ = State::Pending;
        HardwareDevice found_;
    };

} // namespace driscord::media::detail
