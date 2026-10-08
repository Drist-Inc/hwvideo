#include "media/video/codecs/factory.hpp"
#include "media/video/codecs/nvenc_api.hpp"
#include "media/video/codecs/nvenc_encoder.hpp"

#include "api/video_codecs/av1_profile.h"
#include "api/video_codecs/builtin_video_encoder_factory.h"
#include "media/engine/internal_encoder_factory.h"
#include "media/engine/simulcast_encoder_adapter.h"
#include "rtc_base/logging.h"

#include <mutex>
#include <utility>

namespace driscord::media::detail {
    namespace {
        bool nvenc_format(const webrtc::SdpVideoFormat& format) {
            return webrtc::PayloadStringToCodecType(format.name) == webrtc::kVideoCodecAV1 &&
                   webrtc::ParseSdpForAV1Profile(format.parameters) == webrtc::AV1Profile::kProfile0;
        }

        class NvencFactory final : public webrtc::InternalEncoderFactory {
        public:
            NvencFactory(std::shared_ptr<NvencApi> api, int device);
            std::unique_ptr<webrtc::VideoEncoder> Create(const webrtc::Environment& env,
                                                         const webrtc::SdpVideoFormat& format) override;

        private:
            std::shared_ptr<NvencApi> api_;
            const int device_;
        };

        NvencFactory::NvencFactory(std::shared_ptr<NvencApi> api, int device)
            : api_(std::move(api))
            , device_(device) {}

        std::unique_ptr<webrtc::VideoEncoder> NvencFactory::Create(const webrtc::Environment&,
                                                                   const webrtc::SdpVideoFormat& format) {
            return nvenc_format(format) ? create_nvenc_encoder(api_, device_) : nullptr;
        }

        class EncoderFactory final : public webrtc::InternalEncoderFactory {
        public:
            EncoderFactory(std::shared_ptr<NvencApi> api, NvencDevice device);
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

        EncoderFactory::EncoderFactory(std::shared_ptr<NvencApi> api, NvencDevice device)
            : hardware_(std::move(api), device.ordinal)
            , device_(device) {}

        std::unique_ptr<webrtc::VideoEncoder> EncoderFactory::Create(const webrtc::Environment& env,
                                                                     const webrtc::SdpVideoFormat& format) {
            if (!format.IsCodecInList(GetSupportedFormats()))
                return nullptr;
            if (nvenc_format(format))
                return std::make_unique<webrtc::SimulcastEncoderAdapter>(env, &hardware_, &software_, format);
            return std::make_unique<webrtc::SimulcastEncoderAdapter>(env, &software_, nullptr, format);
        }

        webrtc::VideoEncoderFactory::CodecSupport
        EncoderFactory::QueryCodecSupport(const webrtc::SdpVideoFormat& format,
                                          std::optional<std::string> scalability_mode,
                                          std::optional<webrtc::Resolution> resolution) const {
            auto support = software_.QueryCodecSupport(format, scalability_mode, resolution);
            if (support.is_supported && nvenc_format(format) && (!scalability_mode || *scalability_mode == "L1T1") &&
                (!resolution || (resolution->width <= device_.max_width && resolution->height <= device_.max_height)))
                support.is_power_efficient = true;
            return support;
        }

        class SwitchableFactory final : public webrtc::VideoEncoderFactory {
        public:
            SwitchableFactory(std::shared_ptr<const std::atomic<bool>> hardware, NvencLoader load);
            std::vector<webrtc::SdpVideoFormat> GetSupportedFormats() const override;
            std::unique_ptr<webrtc::VideoEncoder> Create(const webrtc::Environment& env,
                                                         const webrtc::SdpVideoFormat& format) override;
            CodecSupport QueryCodecSupport(const webrtc::SdpVideoFormat& format,
                                           std::optional<std::string> scalability_mode,
                                           std::optional<webrtc::Resolution> resolution) const override;

        private:
            webrtc::VideoEncoderFactory& active() const;

            const std::shared_ptr<const std::atomic<bool>> hardware_;
            const NvencLoader load_;
            const std::unique_ptr<webrtc::VideoEncoderFactory> software_;
            mutable std::mutex mutex_;
            mutable bool probed_ = false;
            mutable std::unique_ptr<webrtc::VideoEncoderFactory> probed_hardware_;
        };

        SwitchableFactory::SwitchableFactory(std::shared_ptr<const std::atomic<bool>> hardware, NvencLoader load)
            : hardware_(std::move(hardware))
            , load_(std::move(load))
            , software_(webrtc::CreateBuiltinVideoEncoderFactory()) {}

        webrtc::VideoEncoderFactory& SwitchableFactory::active() const {
            if (!hardware_->load())
                return *software_;
            std::lock_guard lock(mutex_);
            if (!probed_) {
                probed_ = true;
                auto api = load_();
                if (api)
                    probed_hardware_ = create_video_encoder_factory(std::move(*api));
                else
                    RTC_LOG(LS_INFO) << "NVENC: " << api.error() << "; using software AV1";
            }
            return probed_hardware_ ? *probed_hardware_ : *software_;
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

    std::unique_ptr<webrtc::VideoEncoderFactory> create_video_encoder_factory(std::shared_ptr<NvencApi> api) {
        const auto device = find_nvenc_av1_device(api);
        if (device)
            return std::make_unique<EncoderFactory>(std::move(api), *device);
        RTC_LOG(LS_INFO) << "NVENC: " << device.error() << "; using software AV1";
        return webrtc::CreateBuiltinVideoEncoderFactory();
    }

    std::unique_ptr<webrtc::VideoEncoderFactory>
    create_video_encoder_factory(std::shared_ptr<const std::atomic<bool>> hardware, NvencLoader load) {
        return std::make_unique<SwitchableFactory>(std::move(hardware), std::move(load));
    }
} // namespace driscord::media::detail
