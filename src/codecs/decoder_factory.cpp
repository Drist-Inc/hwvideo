#include "media/video/codecs/factory.hpp"
#if !defined(__ANDROID__)
#include "media/video/codecs/ffmpeg_decoder.hpp"
#endif
#include "media/video/codecs/hardware_encoding.hpp"
#include "utils/log.hpp"

#include "absl/strings/match.h"
#include "api/video_codecs/builtin_video_decoder_factory.h"
#include "api/video_codecs/video_decoder_software_fallback_wrapper.h"

#include <optional>
#include <utility>

namespace driscord::media::detail {
    namespace {
        std::optional<VideoCodec> decoded_codec(const webrtc::SdpVideoFormat& format) {
            if (absl::EqualsIgnoreCase(format.name, "H264"))
                return VideoCodec::H264;
            if (absl::EqualsIgnoreCase(format.name, "AV1")) {
                const auto profile = format.parameters.find("profile");
                if (profile == format.parameters.end() || profile->second == "0")
                    return VideoCodec::Av1;
            }
            return std::nullopt;
        }

        bool decodes(const DecodeSupport& support, VideoCodec codec) {
            switch (codec) {
                case VideoCodec::Av1:
                    return support.av1;
                case VideoCodec::H264:
                    return support.h264;
            }
            LOG_ERROR() << "Hardware video decoding: no codec " << static_cast<int>(codec);
            return false;
        }

        class DecoderFactory final : public webrtc::VideoDecoderFactory {
        public:
            explicit DecoderFactory(std::shared_ptr<HardwareEncoding> hardware);
            std::vector<webrtc::SdpVideoFormat> GetSupportedFormats() const override;
            CodecSupport QueryCodecSupport(const webrtc::SdpVideoFormat& format,
                                           bool reference_scaling,
                                           std::optional<webrtc::Resolution> resolution) const override;
            std::unique_ptr<webrtc::VideoDecoder> Create(const webrtc::Environment& env,
                                                         const webrtc::SdpVideoFormat& format) override;

        private:
            const std::shared_ptr<HardwareEncoding> hardware_;
            const std::unique_ptr<webrtc::VideoDecoderFactory> software_;
        };

        DecoderFactory::DecoderFactory(std::shared_ptr<HardwareEncoding> hardware)
            : hardware_(std::move(hardware))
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
            const auto codec = decoded_codec(format);
            support.is_power_efficient = codec && decodes(hardware_->decode_support(), *codec);
            return support;
        }

        std::unique_ptr<webrtc::VideoDecoder> DecoderFactory::Create(const webrtc::Environment& env,
                                                                     const webrtc::SdpVideoFormat& format) {
            auto software = software_->Create(env, format);
            if (!software)
                return nullptr;
#if !defined(__ANDROID__)
            std::unique_ptr<webrtc::VideoDecoder> hardware;
            const auto codec = decoded_codec(format);
            if (codec && decodes(hardware_->decode_support(), *codec)) {
                auto api = load_ffmpeg_api();
                auto frames = api ? create_decode_frames(api, hardware_->render_adapter()) : nullptr;
                hardware = create_ffmpeg_decoder(std::move(api), *codec, std::move(frames));
            }
            if (!hardware)
                return software;
            return webrtc::CreateVideoDecoderSoftwareFallbackWrapper(env, std::move(software), std::move(hardware));
#else
            return software;
#endif
        }
    } // namespace

    bool prefers_h264_receive(bool hardware_av1, bool hardware_h264) { return hardware_h264 && !hardware_av1; }

    bool prefers_h264_receive(HardwareEncoding& hardware) {
        const auto support = hardware.decode_support();
        return prefers_h264_receive(support.av1, support.h264);
    }

    std::unique_ptr<webrtc::VideoDecoderFactory>
    create_video_decoder_factory(std::shared_ptr<HardwareEncoding> hardware) {
        return std::make_unique<DecoderFactory>(std::move(hardware));
    }
} // namespace driscord::media::detail
