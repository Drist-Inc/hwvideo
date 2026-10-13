#include "media/video/codecs/decode_resolution_limit.hpp"
#include "media/video/codecs/factory.hpp"
#include "media/video/codecs/hardware_encoding.hpp"
#include "media/video/codecs/nvdec_api.hpp"
#include "media/video/codecs/nvdec_decoder.hpp"

#include "api/video_codecs/builtin_video_decoder_factory.h"
#include "api/video_codecs/video_decoder_software_fallback_wrapper.h"

#include <utility>

namespace driscord::media::detail {
    namespace {
        class DecoderFactory final : public webrtc::VideoDecoderFactory {
        public:
            DecoderFactory(std::shared_ptr<HardwareEncoding> hardware,
                           std::shared_ptr<const DecodeResolutionLimit> limit);
            std::vector<webrtc::SdpVideoFormat> GetSupportedFormats() const override;
            CodecSupport QueryCodecSupport(const webrtc::SdpVideoFormat& format,
                                           bool reference_scaling,
                                           std::optional<webrtc::Resolution> resolution) const override;
            std::unique_ptr<webrtc::VideoDecoder> Create(const webrtc::Environment& env,
                                                         const webrtc::SdpVideoFormat& format) override;

        private:
            const std::shared_ptr<HardwareEncoding> hardware_;
            const std::shared_ptr<const DecodeResolutionLimit> limit_;
            const std::unique_ptr<webrtc::VideoDecoderFactory> software_;
        };

        DecoderFactory::DecoderFactory(std::shared_ptr<HardwareEncoding> hardware,
                                       std::shared_ptr<const DecodeResolutionLimit> limit)
            : hardware_(std::move(hardware))
            , limit_(std::move(limit))
            , software_(webrtc::CreateBuiltinVideoDecoderFactory()) {}

        std::vector<webrtc::SdpVideoFormat> DecoderFactory::GetSupportedFormats() const {
            return software_->GetSupportedFormats();
        }

        webrtc::VideoDecoderFactory::CodecSupport
        DecoderFactory::QueryCodecSupport(const webrtc::SdpVideoFormat& format,
                                          bool reference_scaling,
                                          std::optional<webrtc::Resolution> resolution) const {
            auto support = software_->QueryCodecSupport(format, reference_scaling, resolution);
            if (!support.is_supported || reference_scaling)
                return support;
            const auto device = hardware_->decoding_device();
            if (device && nvdec_decodes(*device, format, resolution))
                support.is_power_efficient = true;
            return support;
        }

        std::unique_ptr<webrtc::VideoDecoder> DecoderFactory::Create(const webrtc::Environment& env,
                                                                     const webrtc::SdpVideoFormat& format) {
            auto software = software_->Create(env, format);
            if (!software)
                return nullptr;
            const auto device = hardware_->decoding_device();
            auto hardware =
                device && nvdec_decodes(*device, format) ? create_nvdec_decoder(*device, format, limit_) : nullptr;
            if (!hardware)
                return software;
            return webrtc::CreateVideoDecoderSoftwareFallbackWrapper(env, std::move(software), std::move(hardware));
        }
    } // namespace

    bool prefers_h264_receive(bool hardware_av1, bool hardware_h264) { return hardware_h264 && !hardware_av1; }

    bool prefers_h264_receive(HardwareEncoding& hardware) {
        if (hardware.mode() == VideoEncodingMode::WindowsH264)
            return true;
        const auto device = hardware.decoding_device();
        if (!device)
            return false;
        const auto av1 = nvdec_decodes(*device, webrtc::SdpVideoFormat::AV1Profile0());
        const auto h264 = !av1 && nvdec_decodes(*device, webrtc::SdpVideoFormat("H264"));
        return prefers_h264_receive(av1, h264);
    }

    std::unique_ptr<webrtc::VideoDecoderFactory>
    create_video_decoder_factory(std::shared_ptr<HardwareEncoding> hardware,
                                 std::shared_ptr<const DecodeResolutionLimit> limit) {
        return std::make_unique<DecoderFactory>(std::move(hardware), std::move(limit));
    }
} // namespace driscord::media::detail
