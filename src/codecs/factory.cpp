#include "media/video/codecs/factory.hpp"
#include "media/video/codecs/h264_bitstream.hpp"
#include "media/video/codecs/hardware_encoding.hpp"
#if !defined(__ANDROID__)
#include "media/video/codecs/nvenc_api.hpp"
#include "media/video/codecs/nvenc_encoder.hpp"

#if defined(_WIN32)
#include "media/video/codecs/windows/mf_encoder.hpp"
#else
#include "media/video/codecs/platform_h264.hpp"
#endif
#endif

#include "api/video_codecs/av1_profile.h"
#include "api/video_codecs/builtin_video_encoder_factory.h"
#include "api/video_codecs/h264_profile_level_id.h"
#include "media/engine/internal_encoder_factory.h"
#include "media/engine/simulcast_encoder_adapter.h"
#include "rtc_base/logging.h"
#include "utils/delayed_worker.hpp"

#include <algorithm>
#include <mutex>
#include <utility>
#include <vector>

namespace driscord::media::detail {
    namespace {
        bool h264_hardware_format(const webrtc::SdpVideoFormat& format) {
            const auto id = webrtc::ParseSdpForH264ProfileLevelId(format.parameters);
            return webrtc::PayloadStringToCodecType(format.name) == webrtc::kVideoCodecH264 &&
                   h264_packetization_mode(format) == webrtc::H264PacketizationMode::NonInterleaved && id &&
                   (id->profile == webrtc::H264Profile::kProfileConstrainedBaseline ||
                    id->profile == webrtc::H264Profile::kProfileBaseline ||
                    id->profile == webrtc::H264Profile::kProfileMain);
        }
    } // namespace

    bool mf_encodes(const webrtc::SdpVideoFormat& format) { return h264_hardware_format(format); }

    bool nvenc_encodes(const NvencDevice& device, const webrtc::SdpVideoFormat& format) {
        const auto type = webrtc::PayloadStringToCodecType(format.name);
        if (type == webrtc::kVideoCodecAV1)
            return device.av1.supported &&
                   webrtc::ParseSdpForAV1Profile(format.parameters) == webrtc::AV1Profile::kProfile0;
        if (type == webrtc::kVideoCodecH264)
            return device.h264.supported && h264_hardware_format(format);
        return false;
    }

    bool builtin_offers_h264() {
        const auto formats = webrtc::CreateBuiltinVideoEncoderFactory()->GetSupportedFormats();
        return std::ranges::any_of(formats, [](const webrtc::SdpVideoFormat& format) {
            return webrtc::PayloadStringToCodecType(format.name) == webrtc::kVideoCodecH264;
        });
    }

#if !defined(__ANDROID__)
    namespace {
        bool hardware_encodes(const HardwareDevice& found, const webrtc::SdpVideoFormat& format) {
            switch (found.backend) {
                case HardwareBackend::Nvenc:
                    return nvenc_encodes(found.device, format);
                case HardwareBackend::MediaFoundation:
                case HardwareBackend::Vaapi:
                case HardwareBackend::VideoToolbox:
                    return mf_encodes(format);
            }
            LOG_ERROR() << "hardware_encodes: no backend " << static_cast<int>(found.backend);
            return false;
        }

        class HardwareFactory final : public webrtc::InternalEncoderFactory {
        public:
            HardwareFactory(HardwareDevice found, std::shared_ptr<HardwareEncoding> hardware);
            std::unique_ptr<webrtc::VideoEncoder> Create(const webrtc::Environment& env,
                                                         const webrtc::SdpVideoFormat& format) override;

        private:
            const HardwareDevice found_;
            std::shared_ptr<HardwareEncoding> hardware_;
        };

        HardwareFactory::HardwareFactory(HardwareDevice found, std::shared_ptr<HardwareEncoding> hardware)
            : found_(std::move(found))
            , hardware_(std::move(hardware)) {}

        std::unique_ptr<webrtc::VideoEncoder> HardwareFactory::Create(const webrtc::Environment&,
                                                                      const webrtc::SdpVideoFormat& format) {
            if (!hardware_encodes(found_, format))
                return nullptr;
            switch (found_.backend) {
                case HardwareBackend::Nvenc:
                    return create_nvenc_encoder(found_.api, found_.device.ordinal, format, hardware_, found_.d3d);
                case HardwareBackend::MediaFoundation:
#if defined(_WIN32)
                    return create_mf_encoder(found_.d3d, found_.mft_name, format, hardware_);
#else
                    return nullptr;
#endif
                case HardwareBackend::Vaapi:
                case HardwareBackend::VideoToolbox:
#if !defined(_WIN32)
                    return create_platform_h264_encoder(found_.id, format, hardware_);
#else
                    return nullptr;
#endif
            }
            LOG_ERROR() << "HardwareFactory::Create: no backend " << static_cast<int>(found_.backend);
            return nullptr;
        }

        class EncoderFactory final : public webrtc::InternalEncoderFactory {
        public:
            EncoderFactory(HardwareDevice found, std::shared_ptr<HardwareEncoding> hardware);
            std::unique_ptr<webrtc::VideoEncoder> Create(const webrtc::Environment& env,
                                                         const webrtc::SdpVideoFormat& format) override;
            CodecSupport QueryCodecSupport(const webrtc::SdpVideoFormat& format,
                                           std::optional<std::string> scalability_mode,
                                           std::optional<webrtc::Resolution> resolution) const override;

        private:
            webrtc::InternalEncoderFactory software_;
            HardwareFactory hardware_;
            const HardwareDevice found_;
        };

        EncoderFactory::EncoderFactory(HardwareDevice found, std::shared_ptr<HardwareEncoding> hardware)
            : hardware_(found, std::move(hardware))
            , found_(std::move(found)) {}

        std::unique_ptr<webrtc::VideoEncoder> EncoderFactory::Create(const webrtc::Environment& env,
                                                                     const webrtc::SdpVideoFormat& format) {
            if (!format.IsCodecInList(GetSupportedFormats()))
                return nullptr;
            if (hardware_encodes(found_, format))
                return std::make_unique<webrtc::SimulcastEncoderAdapter>(env, &hardware_, &software_, format);
            return std::make_unique<webrtc::SimulcastEncoderAdapter>(env, &software_, nullptr, format);
        }

        webrtc::VideoEncoderFactory::CodecSupport
        EncoderFactory::QueryCodecSupport(const webrtc::SdpVideoFormat& format,
                                          std::optional<std::string> scalability_mode,
                                          std::optional<webrtc::Resolution> resolution) const {
            auto support = software_.QueryCodecSupport(format, scalability_mode, resolution);
            if (!support.is_supported || !hardware_encodes(found_, format) ||
                (scalability_mode && *scalability_mode != "L1T1"))
                return support;
            switch (found_.backend) {
                case HardwareBackend::MediaFoundation:
                case HardwareBackend::Vaapi:
                case HardwareBackend::VideoToolbox:
                    support.is_power_efficient = true;
                    return support;
                case HardwareBackend::Nvenc: {
                    const auto& limits = webrtc::PayloadStringToCodecType(format.name) == webrtc::kVideoCodecAV1
                                             ? found_.device.av1
                                             : found_.device.h264;
                    if (!resolution ||
                        (resolution->width <= limits.max_width && resolution->height <= limits.max_height))
                        support.is_power_efficient = true;
                    return support;
                }
            }
            LOG_ERROR() << "QueryCodecSupport: no backend " << static_cast<int>(found_.backend);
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
            mutable std::shared_ptr<D3dDevice> current_d3d_;
            mutable std::string current_id_;
        };

        SwitchableFactory::SwitchableFactory(std::shared_ptr<HardwareEncoding> hardware)
            : hardware_(std::move(hardware))
            , software_(webrtc::CreateBuiltinVideoEncoderFactory()) {}

        webrtc::VideoEncoderFactory& SwitchableFactory::active() const {
            const auto found = hardware_->device();
            if (!found)
                return *software_;
            std::scoped_lock lock(mutex_);
            if (probed_.empty() || current_api_ != found->api || current_d3d_ != found->d3d ||
                current_id_ != found->id) {
                probed_.push_back(std::make_unique<EncoderFactory>(*found, hardware_));
                current_api_ = found->api;
                current_d3d_ = found->d3d;
                current_id_ = found->id;
            }
            return *probed_.back();
        }

        std::vector<webrtc::SdpVideoFormat> SwitchableFactory::GetSupportedFormats() const {
            // Hardware accelerates formats already advertised by the software factory.
            return software_->GetSupportedFormats();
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
#endif

    std::unique_ptr<webrtc::VideoEncoderFactory>
    create_video_encoder_factory(std::shared_ptr<HardwareEncoding> hardware) {
#if defined(__ANDROID__)
        (void) hardware;
        return webrtc::CreateBuiltinVideoEncoderFactory();
#else
        return std::make_unique<SwitchableFactory>(std::move(hardware));
#endif
    }

    std::unique_ptr<webrtc::VideoEncoderFactory> create_video_encoder_factory(std::shared_ptr<NvencApi> api) {
        auto hardware = std::make_shared<HardwareEncoding>(
            [api = std::move(api)]() -> std::expected<std::shared_ptr<NvencApi>, std::string> {
                if (!api)
                    return std::unexpected("NVENC unavailable");
                return api;
            },
            builtin_offers_h264());
        hardware->set_mode(VideoEncodingMode::Nvenc);
        return create_video_encoder_factory(std::move(hardware));
    }
} // namespace driscord::media::detail
