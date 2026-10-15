#include "media/video/codecs/decode_resolution_limit.hpp"
#include "media/video/codecs/factory.hpp"
#include "media/video/codecs/hardware_encoding.hpp"
#if defined(_WIN32)
#include "media/video/codecs/ffmpeg_decoder.hpp"
#include "utils/log.hpp"

#include "absl/strings/match.h"
#else
#include "media/video/codecs/nvdec_api.hpp"
#include "media/video/codecs/nvdec_decoder.hpp"
#endif

#include "api/video_codecs/builtin_video_decoder_factory.h"
#include "api/video_codecs/video_decoder_software_fallback_wrapper.h"

#include <optional>
#include <utility>

namespace driscord::media::detail {
    namespace {
#if defined(_WIN32)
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
#endif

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
            [[maybe_unused]] const std::shared_ptr<const DecodeResolutionLimit> limit_;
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
#if defined(_WIN32)
            const auto codec = decoded_codec(format);
            support.is_power_efficient = codec && decodes(hardware_->decode_support(), *codec);
#else
            const auto device = hardware_->decoding_device();
            if (device && nvdec_decodes(*device, format, resolution))
                support.is_power_efficient = true;
#endif
            return support;
        }

        std::unique_ptr<webrtc::VideoDecoder> DecoderFactory::Create(const webrtc::Environment& env,
                                                                     const webrtc::SdpVideoFormat& format) {
            auto software = software_->Create(env, format);
            if (!software)
                return nullptr;
#if defined(_WIN32)
            std::unique_ptr<webrtc::VideoDecoder> hardware;
            const auto codec = decoded_codec(format);
            if (codec && decodes(hardware_->decode_support(), *codec)) {
                auto api = load_ffmpeg_api();
                auto frames = api ? create_d3d11_frames(hardware_->render_adapter()) : nullptr;
                hardware = create_ffmpeg_decoder(std::move(api), *codec, std::move(frames));
            }
#else
            const auto device = hardware_->decoding_device();
            auto hardware =
                device && nvdec_decodes(*device, format) ? create_nvdec_decoder(*device, format, limit_) : nullptr;
#endif
            if (!hardware)
                return software;
            return webrtc::CreateVideoDecoderSoftwareFallbackWrapper(env, std::move(software), std::move(hardware));
        }
    } // namespace

    bool prefers_h264_receive(bool hardware_av1, bool hardware_h264) { return hardware_h264 && !hardware_av1; }

    bool prefers_h264_receive(HardwareEncoding& hardware) {
#if defined(_WIN32)
        const auto support = hardware.decode_support();
        return prefers_h264_receive(support.av1, support.h264);
#else
        const auto device = hardware.decoding_device();
        if (!device)
            return false;
        const auto av1 = nvdec_decodes(*device, webrtc::SdpVideoFormat::AV1Profile0());
        const auto h264 = !av1 && nvdec_decodes(*device, webrtc::SdpVideoFormat("H264"));
        return prefers_h264_receive(av1, h264);
#endif
    }

    std::unique_ptr<webrtc::VideoDecoderFactory>
    create_video_decoder_factory(std::shared_ptr<HardwareEncoding> hardware,
                                 std::shared_ptr<const DecodeResolutionLimit> limit) {
        return std::make_unique<DecoderFactory>(std::move(hardware), std::move(limit));
    }
} // namespace driscord::media::detail
