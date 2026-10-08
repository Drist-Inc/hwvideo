#include "media/video/codecs/factory.hpp"
#include "media/video/codecs/h264_bitstream.hpp"
#include "media/video/codecs/hardware_encoding.hpp"
#include "media/video/codecs/nvenc_api.hpp"
#include "media/video/codecs/nvenc_encoder.hpp"

#include "api/video_codecs/av1_profile.h"
#include "api/video_codecs/builtin_video_encoder_factory.h"
#include "api/video_codecs/h264_profile_level_id.h"
#include "media/engine/internal_encoder_factory.h"
#include "media/engine/simulcast_encoder_adapter.h"
#include "rtc_base/logging.h"

#include <algorithm>
#include <mutex>
#include <utility>
#include <vector>

namespace driscord::media::detail {
    bool nvenc_encodes(const NvencDevice& device, const webrtc::SdpVideoFormat& format) {
        const auto type = webrtc::PayloadStringToCodecType(format.name);
        if (type == webrtc::kVideoCodecAV1)
            return device.av1.supported &&
                   webrtc::ParseSdpForAV1Profile(format.parameters) == webrtc::AV1Profile::kProfile0;
        if (type == webrtc::kVideoCodecH264) {
            const auto id = webrtc::ParseSdpForH264ProfileLevelId(format.parameters);
            return device.h264.supported &&
                   h264_packetization_mode(format) == webrtc::H264PacketizationMode::NonInterleaved && id &&
                   (id->profile == webrtc::H264Profile::kProfileConstrainedBaseline ||
                    id->profile == webrtc::H264Profile::kProfileBaseline ||
                    id->profile == webrtc::H264Profile::kProfileMain);
        }
        return false;
    }

    bool builtin_offers_h264() {
        const auto formats = webrtc::CreateBuiltinVideoEncoderFactory()->GetSupportedFormats();
        return std::ranges::any_of(formats, [](const webrtc::SdpVideoFormat& format) {
            return webrtc::PayloadStringToCodecType(format.name) == webrtc::kVideoCodecH264;
        });
    }

    namespace {
        class NvencFactory final : public webrtc::InternalEncoderFactory {
        public:
            NvencFactory(std::shared_ptr<NvencApi> api, NvencDevice device, std::shared_ptr<HardwareEncoding> hardware);
            std::unique_ptr<webrtc::VideoEncoder> Create(const webrtc::Environment& env,
                                                         const webrtc::SdpVideoFormat& format) override;

        private:
            std::shared_ptr<NvencApi> api_;
            const NvencDevice device_;
            std::shared_ptr<HardwareEncoding> hardware_;
        };

        NvencFactory::NvencFactory(std::shared_ptr<NvencApi> api,
                                   NvencDevice device,
                                   std::shared_ptr<HardwareEncoding> hardware)
            : api_(std::move(api))
            , device_(device)
            , hardware_(std::move(hardware)) {}

        std::unique_ptr<webrtc::VideoEncoder> NvencFactory::Create(const webrtc::Environment&,
                                                                   const webrtc::SdpVideoFormat& format) {
            return nvenc_encodes(device_, format) ? create_nvenc_encoder(api_, device_.ordinal, format, hardware_)
                                                  : nullptr;
        }

        class EncoderFactory final : public webrtc::InternalEncoderFactory {
        public:
            EncoderFactory(std::shared_ptr<NvencApi> api,
                           NvencDevice device,
                           std::shared_ptr<HardwareEncoding> hardware);
            std::unique_ptr<webrtc::VideoEncoder> Create(const webrtc::Environment& env,
                                                         const webrtc::SdpVideoFormat& format) override;
            CodecSupport QueryCodecSupport(const webrtc::SdpVideoFormat& format,
                                           std::optional<std::string> scalability_mode,
                                           std::optional<webrtc::Resolution> resolution) const override;

        private:
            webrtc::InternalEncoderFactory software_;
            NvencFactory hardware_;
            const NvencDevice device_;
        };

        EncoderFactory::EncoderFactory(std::shared_ptr<NvencApi> api,
                                       NvencDevice device,
                                       std::shared_ptr<HardwareEncoding> hardware)
            : hardware_(std::move(api), device, std::move(hardware))
            , device_(device) {}

        std::unique_ptr<webrtc::VideoEncoder> EncoderFactory::Create(const webrtc::Environment& env,
                                                                     const webrtc::SdpVideoFormat& format) {
            if (!format.IsCodecInList(GetSupportedFormats()))
                return nullptr;
            if (nvenc_encodes(device_, format))
                return std::make_unique<webrtc::SimulcastEncoderAdapter>(env, &hardware_, &software_, format);
            return std::make_unique<webrtc::SimulcastEncoderAdapter>(env, &software_, nullptr, format);
        }

        webrtc::VideoEncoderFactory::CodecSupport
        EncoderFactory::QueryCodecSupport(const webrtc::SdpVideoFormat& format,
                                          std::optional<std::string> scalability_mode,
                                          std::optional<webrtc::Resolution> resolution) const {
            auto support = software_.QueryCodecSupport(format, scalability_mode, resolution);
            if (!support.is_supported || !nvenc_encodes(device_, format) ||
                (scalability_mode && *scalability_mode != "L1T1"))
                return support;
            const auto& limits =
                webrtc::PayloadStringToCodecType(format.name) == webrtc::kVideoCodecAV1 ? device_.av1 : device_.h264;
            if (!resolution || (resolution->width <= limits.max_width && resolution->height <= limits.max_height))
                support.is_power_efficient = true;
            return support;
        }

        class SwitchableFactory final : public webrtc::VideoEncoderFactory {
        public:
            explicit SwitchableFactory(std::shared_ptr<HardwareEncoding> hardware);
            std::vector<webrtc::SdpVideoFormat> GetSupportedFormats() const override;
            std::unique_ptr<webrtc::VideoEncoder> Create(const webrtc::Environment& env,
                                                         const webrtc::SdpVideoFormat& format) override;
            CodecSupport QueryCodecSupport(const webrtc::SdpVideoFormat& format,
                                           std::optional<std::string> scalability_mode,
                                           std::optional<webrtc::Resolution> resolution) const override;

        private:
            webrtc::VideoEncoderFactory& active() const;

            const std::shared_ptr<HardwareEncoding> hardware_;
            const std::unique_ptr<webrtc::VideoEncoderFactory> software_;
            mutable std::mutex mutex_;
            mutable std::vector<std::unique_ptr<EncoderFactory>> probed_;
            mutable std::shared_ptr<NvencApi> current_api_;
        };

        SwitchableFactory::SwitchableFactory(std::shared_ptr<HardwareEncoding> hardware)
            : hardware_(std::move(hardware))
            , software_(webrtc::CreateBuiltinVideoEncoderFactory()) {}

        webrtc::VideoEncoderFactory& SwitchableFactory::active() const {
            const auto found = hardware_->device();
            if (!found)
                return *software_;
            std::scoped_lock lock(mutex_);
            if (probed_.empty() || current_api_ != found->api) {
                probed_.push_back(std::make_unique<EncoderFactory>(found->api, found->device, hardware_));
                current_api_ = found->api;
            }
            return *probed_.back();
        }

        std::vector<webrtc::SdpVideoFormat> SwitchableFactory::GetSupportedFormats() const {
            return active().GetSupportedFormats();
        }

        std::unique_ptr<webrtc::VideoEncoder> SwitchableFactory::Create(const webrtc::Environment& env,
                                                                        const webrtc::SdpVideoFormat& format) {
            return active().Create(env, format);
        }

        webrtc::VideoEncoderFactory::CodecSupport
        SwitchableFactory::QueryCodecSupport(const webrtc::SdpVideoFormat& format,
                                             std::optional<std::string> scalability_mode,
                                             std::optional<webrtc::Resolution> resolution) const {
            return active().QueryCodecSupport(format, std::move(scalability_mode), resolution);
        }
    } // namespace

    std::unique_ptr<webrtc::VideoEncoderFactory>
    create_video_encoder_factory(std::shared_ptr<HardwareEncoding> hardware) {
        return std::make_unique<SwitchableFactory>(std::move(hardware));
    }

    std::unique_ptr<webrtc::VideoEncoderFactory> create_video_encoder_factory(std::shared_ptr<NvencApi> api) {
        auto hardware = std::make_shared<HardwareEncoding>(
            [api = std::move(api)]() -> std::expected<std::shared_ptr<NvencApi>, std::string> {
                if (!api)
                    return std::unexpected("NVENC unavailable");
                return api;
            },
            builtin_offers_h264());
        hardware->set_enabled(true);
        return create_video_encoder_factory(std::move(hardware));
    }
} // namespace driscord::media::detail
