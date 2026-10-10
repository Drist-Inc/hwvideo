#pragma once

#include "media/enums.hpp"
#include "media/types.hpp"
#include "media/video/codecs/nvenc_api.hpp"
#include "media/video/gpu/adapter_choice.hpp"
#include "utils/delayed_worker.hpp"

#include "api/video/resolution.h"

#include <atomic>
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

    class DecodeResolutionLimit final {
    public:
        void set(int width, int height);
        [[nodiscard]] webrtc::Resolution get() const;

    private:
        std::atomic<uint64_t> dimensions_{0};
    };

    using NvencLoader = std::function<std::expected<std::shared_ptr<NvencApi>, std::string>()>;

    struct HardwareDevice {
        std::shared_ptr<NvencApi> api;
        NvencDevice device;
        std::shared_ptr<D3dDevice> d3d;
        HardwareBackend backend = HardwareBackend::Nvenc;
        std::string mft_name;
        std::string id;
        std::string name;
    };

    class HardwareEncoding final {
    public:
        HardwareEncoding(NvencLoader load, bool software_h264);

        void set_mode(VideoEncodingMode mode);
        [[nodiscard]] VideoEncodingMode mode() const;
        void set_encoder(std::string id);
        [[nodiscard]] std::string encoder() const;
        [[nodiscard]] std::vector<VideoEncoderInfo> available_encoders();
        void list_encoders(std::function<void(std::vector<VideoEncoderInfo>)> done);
        void new_call();
        void mark_broken(const char* reason);
        [[nodiscard]] bool broken() const;
        [[nodiscard]] std::optional<HardwareDevice> device();
        [[nodiscard]] std::optional<HardwareDevice> decoding_device();
        void set_decode_resolution(int width, int height, const void* owner = nullptr);
        [[nodiscard]] std::shared_ptr<const DecodeResolutionLimit> decode_resolution_limit() const;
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
        const std::shared_ptr<DecodeResolutionLimit> decode_resolution_limit_ =
            std::make_shared<DecodeResolutionLimit>();
        std::mutex probe_mutex_;
        utils::DeadlineWorker worker_;
        mutable std::mutex mutex_;
        std::map<const void*, webrtc::Resolution> decode_resolution_requests_;
        std::string encoder_ = "software";
        utils::DelayedWorker discovery_worker_;
        State state_ = State::Pending;
        HardwareDevice found_;
    };

} // namespace driscord::media::detail
