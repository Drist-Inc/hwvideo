#include "media/video/codecs/platform_h264.hpp"
#include "api/video_codecs/h264_profile_level_id.h"
#include "media/media_config.hpp"
#include "media/video/codecs/h264_bitstream.hpp"
#include "media/video/codecs/hardware_encoding.hpp"
#include "media/video/codecs/platform_h264_session.hpp"
#include "modules/video_coding/include/video_error_codes.h"
#include "rtc_base/logging.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace driscord::media::detail {
    namespace {
        class PlatformH264Encoder final : public webrtc::VideoEncoder {
        public:
            PlatformH264Encoder(std::string id,
                                bool main,
                                std::shared_ptr<HardwareEncoding> hardware,
                                PlatformH264SessionFactory load);
            ~PlatformH264Encoder() override;
            int InitEncode(const webrtc::VideoCodec* codec, const Settings&) override;
            int32_t RegisterEncodeCompleteCallback(webrtc::EncodedImageCallback* callback) override;
            int32_t Release() override;
            int32_t Encode(const webrtc::VideoFrame& frame, const std::vector<webrtc::VideoFrameType>* types) override;
            void SetRates(const RateControlParameters& rates) override;
            EncoderInfo GetEncoderInfo() const override;

        private:
            enum class State
            {
                Closed,
                Encoding,
                Paused,
                Failed
            };
            int open();
            int fail(const std::string& error);
            const std::string id_;
            const bool main_;
            const std::shared_ptr<HardwareEncoding> hardware_;
            const PlatformH264SessionFactory load_;
            utils::DeadlineWorker worker_;
            std::shared_ptr<PlatformH264Session> session_;
            webrtc::EncodedImageCallback* callback_ = nullptr;
            webrtc::H264BitstreamParser parser_;
            webrtc::VideoCodec codec_{};
            H264Settings settings_{};
            State state_ = State::Closed;
            bool reopen_ = false;
            bool first_ = true;
            std::string name_;
        };

        PlatformH264Encoder::PlatformH264Encoder(std::string id,
                                                 bool main,
                                                 std::shared_ptr<HardwareEncoding> hardware,
                                                 PlatformH264SessionFactory load)
            : id_(std::move(id))
            , main_(main)
            , hardware_(std::move(hardware))
            , load_(load ? std::move(load) : create_platform_h264_session) {}
        PlatformH264Encoder::~PlatformH264Encoder() { Release(); }

        int PlatformH264Encoder::fail(const std::string& error) {
            RTC_LOG(LS_WARNING) << "Hardware H.264: " << error << "; using software encoding";
            hardware_->mark_broken(error.c_str());
            state_ = State::Failed;
            return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
        }
        int PlatformH264Encoder::open() {
            using Opened = std::pair<std::shared_ptr<PlatformH264Session>, std::string>;
            auto opened =
                worker_.run(kHardwareInitDeadline,
                            [load = load_, id = id_, settings = settings_]() -> std::expected<Opened, std::string> {
                                auto session = load(id);
                                if (!session)
                                    return std::unexpected("Selected encoder is unavailable");
                                if (auto result = session->open(settings); !result)
                                    return std::unexpected(result.error());
                                return Opened{session, session->name()};
                            });
            if (!opened)
                return fail("Initialization timed out");
            if (!*opened)
                return fail(opened->error());
            session_ = std::move((*opened)->first);
            name_ = std::move((*opened)->second);
            reopen_ = false;
            first_ = true;
            state_ = settings_.bitrate ? State::Encoding : State::Paused;
            return WEBRTC_VIDEO_CODEC_OK;
        }
        int PlatformH264Encoder::InitEncode(const webrtc::VideoCodec* codec, const Settings&) {
            Release();
            if (!codec || codec->codecType != webrtc::kVideoCodecH264 || codec->width < 2 || codec->height < 2 ||
                codec->width % 2 || codec->height % 2 || !codec->maxFramerate || codec->maxFramerate > 1000 ||
                codec->startBitrate > std::numeric_limits<unsigned>::max() / 1000)
                return WEBRTC_VIDEO_CODEC_ERR_PARAMETER;
            if (codec->numberOfSimulcastStreams > 1)
                return WEBRTC_VIDEO_CODEC_ERR_SIMULCAST_PARAMETERS_NOT_SUPPORTED;
            if (hardware_->broken() ||
                codec->GetScalabilityMode().value_or(webrtc::ScalabilityMode::kL1T1) != webrtc::ScalabilityMode::kL1T1)
                return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
            codec_ = *codec;
            settings_ = {codec->width, codec->height, codec->startBitrate * 1000, codec->maxFramerate, main_};
            return open();
        }
        int32_t PlatformH264Encoder::RegisterEncodeCompleteCallback(webrtc::EncodedImageCallback* callback) {
            callback_ = callback;
            return WEBRTC_VIDEO_CODEC_OK;
        }
        int32_t PlatformH264Encoder::Release() {
            if (session_) {
                auto closed = worker_.run(kHardwareInitDeadline, [session = std::exchange(session_, {})] {
                    session->close();
                    return true;
                });
                if (!closed)
                    RTC_LOG(LS_WARNING) << "Hardware H.264: release timed out";
            }
            state_ = State::Closed;
            return WEBRTC_VIDEO_CODEC_OK;
        }
        void PlatformH264Encoder::SetRates(const RateControlParameters& rates) {
            if (state_ == State::Closed || state_ == State::Failed)
                return;
            const auto bitrate = rates.bitrate.get_sum_bps();
            if (!bitrate) {
                settings_.bitrate = 0;
                state_ = State::Paused;
                return;
            }
            if (!std::isfinite(rates.framerate_fps) || rates.framerate_fps < 1 || rates.framerate_fps > 1000)
                return;
            if (rates.bitrate.GetBitrate(0, 0) != bitrate) {
                fail("Only L1T1 rates are supported");
                return;
            }
            const auto fps = static_cast<unsigned>(std::lround(rates.framerate_fps));
            reopen_ = reopen_ || bitrate != settings_.bitrate || fps != settings_.fps;
            settings_.bitrate = bitrate;
            settings_.fps = fps;
            state_ = State::Encoding;
        }
        int32_t PlatformH264Encoder::Encode(const webrtc::VideoFrame& frame,
                                            const std::vector<webrtc::VideoFrameType>* types) {
            if (state_ == State::Failed)
                return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
            if (state_ == State::Closed || !callback_)
                return WEBRTC_VIDEO_CODEC_UNINITIALIZED;
            if (state_ == State::Paused ||
                (types && !types->empty() && types->front() == webrtc::VideoFrameType::kEmptyFrame))
                return WEBRTC_VIDEO_CODEC_NO_OUTPUT;
            if (!frame.video_frame_buffer() || frame.width() < 2 || frame.height() < 2 || frame.width() % 2 ||
                frame.height() % 2)
                return fail("Invalid frame dimensions");
            if (frame.width() != settings_.width || frame.height() != settings_.height) {
                settings_.width = frame.width();
                settings_.height = frame.height();
                reopen_ = true;
            }
            if (reopen_) {
                Release();
                if (open() != WEBRTC_VIDEO_CODEC_OK)
                    return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
            }
            const auto i420 = frame.video_frame_buffer()->ToI420();
            if (!i420)
                return fail("I420 conversion failed");
            const bool key =
                first_ || (types && std::ranges::find(*types, webrtc::VideoFrameType::kVideoFrameKey) != types->end());
            auto output = worker_.run(first_ ? kHardwareInitDeadline : kHardwareFrameDeadline,
                                      [session = session_, i420, key] { return session->encode(*i420, key); });
            if (!output) {
                // The timed-out worker owns the session until the driver returns.
                // Release must not close a session with an encode still in progress.
                session_.reset();
                return fail("Encoding timed out");
            }
            if (!*output)
                return fail(output->error());
            if (!(*output)->data || !(*output)->data->size())
                return fail("Encoder returned an empty frame");
            first_ = false;
            webrtc::EncodedImage encoded;
            encoded.SetEncodedData(std::move((*output)->data));
            encoded._encodedWidth = frame.width();
            encoded._encodedHeight = frame.height();
            encoded.SetRtpTimestamp(frame.rtp_timestamp());
            encoded.SetSimulcastIndex(0);
            encoded.ntp_time_ms_ = frame.ntp_time_ms();
            encoded.capture_time_ms_ = frame.render_time_ms();
            encoded.rotation_ = frame.rotation();
            encoded.SetColorSpace(frame.color_space());
            encoded.content_type_ = codec_.mode == webrtc::VideoCodecMode::kScreensharing
                                        ? webrtc::VideoContentType::SCREENSHARE
                                        : webrtc::VideoContentType::UNSPECIFIED;
            encoded._frameType =
                (*output)->key ? webrtc::VideoFrameType::kVideoFrameKey : webrtc::VideoFrameType::kVideoFrameDelta;
            encoded.timing_.flags = webrtc::VideoSendTiming::kInvalid;
            h264_set_qp(parser_, encoded);
            auto info = h264_codec_info(webrtc::H264PacketizationMode::NonInterleaved, (*output)->key);
            const auto delivered = callback_->OnEncodedImage(encoded, &info);
            return delivered.error == webrtc::EncodedImageCallback::Result::OK ? WEBRTC_VIDEO_CODEC_OK
                                                                               : WEBRTC_VIDEO_CODEC_ERROR;
        }
        webrtc::VideoEncoder::EncoderInfo PlatformH264Encoder::GetEncoderInfo() const {
            EncoderInfo info;
            info.implementation_name = name_.empty() ? id_ : name_;
            info.is_hardware_accelerated = true;
            info.supports_native_handle = false;
            info.has_trusted_rate_controller = true;
            info.requested_resolution_alignment = 2;
            info.scaling_settings = VideoEncoder::ScalingSettings::kOff;
            return info;
        }
    } // namespace
    std::unique_ptr<webrtc::VideoEncoder> create_platform_h264_encoder(const std::string& id,
                                                                       const webrtc::SdpVideoFormat& format,
                                                                       std::shared_ptr<HardwareEncoding> hardware,
                                                                       PlatformH264SessionFactory load) {
        const auto profile = webrtc::ParseSdpForH264ProfileLevelId(format.parameters);
        if (!profile || h264_packetization_mode(format) != webrtc::H264PacketizationMode::NonInterleaved)
            return nullptr;
        return std::make_unique<PlatformH264Encoder>(id,
                                                     profile->profile == webrtc::H264Profile::kProfileMain,
                                                     std::move(hardware),
                                                     std::move(load));
    }
} // namespace driscord::media::detail
