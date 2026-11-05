#include "media/video/codecs/hardware_encoder.hpp"
#include "media/media_config.hpp"
#include "media/video/codecs/h264_bitstream.hpp"
#include "media/video/codecs/hardware_encoding.hpp"

#include "api/video/color_space.h"
#include "api/video_codecs/h264_profile_level_id.h"
#include "common_video/h264/h264_bitstream_parser.h"
#include "modules/video_coding/include/video_codec_interface.h"
#include "modules/video_coding/include/video_error_codes.h"
#include "modules/video_coding/svc/create_scalability_structure.h"
#include "rtc_base/logging.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <deque>
#include <limits>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace driscord::media::detail {
    namespace {
        std::atomic<uint64_t> next_backend_id{0};

        struct BackendOperation {
            BackendOperation(std::shared_ptr<void> guard, std::shared_ptr<EncoderBackend> backend, uint64_t id);
            ~BackendOperation();

            std::shared_ptr<void> guard;
            std::shared_ptr<EncoderBackend> backend;
            uint64_t id;
        };

        BackendOperation::BackendOperation(std::shared_ptr<void> guard,
                                           std::shared_ptr<EncoderBackend> backend,
                                           uint64_t id)
            : guard(std::move(guard))
            , backend(std::move(backend))
            , id(id) {}

        BackendOperation::~BackendOperation() {
            if (!backend)
                return;
            LOG_INFO() << "Hardware encoder cleanup started id=" << id;
            // Keep the operation guard until driver destruction finishes, including a stalled close.
            backend.reset();
            LOG_INFO() << "Hardware encoder cleanup finished id=" << id;
        }

        EncoderColour colour_of(const std::optional<webrtc::ColorSpace>& space) {
            if (!space)
                return {};
            return {static_cast<int>(space->primaries()),
                    static_cast<int>(space->transfer()),
                    static_cast<int>(space->matrix()),
                    space->range() == webrtc::ColorSpace::RangeID::kFull};
        }

        VideoCodec codec_of(const webrtc::SdpVideoFormat& format) {
            return webrtc::PayloadStringToCodecType(format.name) == webrtc::kVideoCodecH264 ? VideoCodec::H264
                                                                                            : VideoCodec::Av1;
        }

        bool main_profile(const webrtc::SdpVideoFormat& format) {
            const auto id = webrtc::ParseSdpForH264ProfileLevelId(format.parameters);
            return id && id->profile == webrtc::H264Profile::kProfileMain;
        }

        webrtc::VideoCodecType webrtc_codec(VideoCodec codec) {
            switch (codec) {
                case VideoCodec::Av1:
                    return webrtc::kVideoCodecAV1;
                case VideoCodec::H264:
                    return webrtc::kVideoCodecH264;
            }
            LOG_ERROR() << "webrtc_codec: no codec " << static_cast<int>(codec);
            return webrtc::kVideoCodecGeneric;
        }

        class AsyncFrames final {
        public:
            explicit AsyncFrames(webrtc::H264PacketizationMode mode);

            void set_callback(webrtc::EncodedImageCallback* callback);
            void expect(const webrtc::VideoFrame& frame, bool key, webrtc::VideoContentType content);
            void forget(uint32_t rtp_timestamp);
            void clear();
            [[nodiscard]] std::optional<EncoderFault> take_fault();
            void deliver(uint32_t rtp_timestamp, std::expected<EncodedFrame, EncoderFault> frame);

        private:
            struct Pending {
                uint32_t rtp_timestamp = 0;
                int64_t ntp_time_ms = 0;
                int64_t capture_time_ms = 0;
                webrtc::VideoRotation rotation = webrtc::kVideoRotation_0;
                std::optional<webrtc::ColorSpace> color_space;
                int width = 0;
                int height = 0;
                bool key = false;
                webrtc::VideoContentType content = webrtc::VideoContentType::UNSPECIFIED;
            };

            const webrtc::H264PacketizationMode mode_;
            std::mutex mutex_;
            webrtc::EncodedImageCallback* callback_ = nullptr;
            std::deque<Pending> pending_;
            std::optional<EncoderFault> fault_;
            webrtc::H264BitstreamParser parser_;
        };

        AsyncFrames::AsyncFrames(webrtc::H264PacketizationMode mode)
            : mode_(mode) {}

        void AsyncFrames::set_callback(webrtc::EncodedImageCallback* callback) {
            std::scoped_lock lock(mutex_);
            callback_ = callback;
        }

        void AsyncFrames::expect(const webrtc::VideoFrame& frame, bool key, webrtc::VideoContentType content) {
            std::scoped_lock lock(mutex_);
            pending_.push_back({.rtp_timestamp = frame.rtp_timestamp(),
                                .ntp_time_ms = frame.ntp_time_ms(),
                                .capture_time_ms = frame.render_time_ms(),
                                .rotation = frame.rotation(),
                                .color_space = frame.color_space(),
                                .width = frame.width(),
                                .height = frame.height(),
                                .key = key,
                                .content = content});
        }

        void AsyncFrames::forget(uint32_t rtp_timestamp) {
            std::scoped_lock lock(mutex_);
            std::erase_if(pending_,
                          [rtp_timestamp](const Pending& pending) { return pending.rtp_timestamp == rtp_timestamp; });
        }

        void AsyncFrames::clear() {
            std::scoped_lock lock(mutex_);
            pending_.clear();
            fault_.reset();
        }

        std::optional<EncoderFault> AsyncFrames::take_fault() {
            std::scoped_lock lock(mutex_);
            return std::exchange(fault_, std::nullopt);
        }

        void AsyncFrames::deliver(uint32_t rtp_timestamp, std::expected<EncodedFrame, EncoderFault> frame) {
            std::scoped_lock lock(mutex_);
            while (!pending_.empty() && pending_.front().rtp_timestamp != rtp_timestamp) {
                if (callback_)
                    callback_->OnFrameDropped(pending_.front().rtp_timestamp, 0, true);
                pending_.pop_front();
            }
            if (pending_.empty())
                return;
            const Pending source = pending_.front();
            pending_.pop_front();
            if (!frame) {
                if (!fault_)
                    fault_ = frame.error();
                return;
            }
            if (!frame->data || !frame->data->size()) {
                if (callback_)
                    callback_->OnFrameDropped(rtp_timestamp, 0, true);
                return;
            }
            if (source.key && !frame->key) {
                if (!fault_)
                    fault_ = EncoderFault{"Encoder did not produce the requested keyframe", false};
                return;
            }
            webrtc::EncodedImage encoded;
            encoded.SetEncodedData(std::move(frame->data));
            encoded._encodedWidth = source.width;
            encoded._encodedHeight = source.height;
            encoded.SetRtpTimestamp(source.rtp_timestamp);
            encoded.SetSimulcastIndex(0);
            encoded.ntp_time_ms_ = source.ntp_time_ms;
            encoded.capture_time_ms_ = source.capture_time_ms;
            encoded.rotation_ = source.rotation;
            encoded.SetColorSpace(source.color_space);
            encoded.content_type_ = source.content;
            encoded._frameType =
                frame->key ? webrtc::VideoFrameType::kVideoFrameKey : webrtc::VideoFrameType::kVideoFrameDelta;
            encoded.qp_ = -1;
            encoded.timing_.flags = webrtc::VideoSendTiming::kInvalid;
            h264_set_qp(parser_, encoded);
            const auto info = h264_codec_info(mode_, frame->key);
            if (callback_)
                callback_->OnEncodedImage(encoded, &info);
        }

        class HardwareEncoder final : public webrtc::VideoEncoder {
        public:
            HardwareEncoder(const webrtc::SdpVideoFormat& format,
                            std::shared_ptr<HardwareEncoding> hardware,
                            EncoderBackendFactory make);
            ~HardwareEncoder() override;
            int InitEncode(const webrtc::VideoCodec* codec, const Settings& settings) override;
            int32_t RegisterEncodeCompleteCallback(webrtc::EncodedImageCallback* callback) override;
            int32_t Release() override;
            int32_t Encode(const webrtc::VideoFrame& frame,
                           const std::vector<webrtc::VideoFrameType>* frame_types) override;
            void SetRates(const RateControlParameters& rates) override;
            EncoderInfo GetEncoderInfo() const override;

        private:
            enum class State
            {
                Closed,
                Paused,
                Ready,
                Encoding,
                Failed
            };
            int open(int width, int height);
            void attach_output();
            int fail(const EncoderFault& fault);
            int timed_out(const char* operation);
            void abandon(const char* operation);
            void close();
            template<class Function>
            auto run(utils::DeadlineWorker::Clock::duration deadline, Function function)
                -> std::expected<std::invoke_result_t<Function&, EncoderBackend&>, utils::Timeout>;
            std::optional<webrtc::CodecSpecificInfo>
            codec_info(webrtc::EncodedImage& image,
                       bool key,
                       std::optional<webrtc::ScalableVideoController::LayerFrameConfig>& layer);

            const VideoCodec codec_type_;
            const bool h264_main_;
            const webrtc::H264PacketizationMode h264_mode_;
            const std::shared_ptr<HardwareEncoding> hardware_;
            const EncoderBackendFactory make_;
            utils::DeadlineWorker worker_;
            std::shared_ptr<EncoderBackend> backend_;
            uint64_t backend_id_ = ++next_backend_id;
            std::string name_;
            const bool trusted_rate_control_;
            State state_{State::Closed};
            webrtc::VideoCodec codec_{};
            webrtc::EncodedImageCallback* callback_{};
            int width_{};
            int height_{};
            EncoderColour colour_;
            bool native_{};
            uint32_t sent_{};
            uint32_t bitrate_{};
            double fps_{};
            std::unique_ptr<webrtc::ScalableVideoController> controller_;
            webrtc::H264BitstreamParser parser_;
            std::shared_ptr<AsyncFrames> async_;
        };

        HardwareEncoder::HardwareEncoder(const webrtc::SdpVideoFormat& format,
                                         std::shared_ptr<HardwareEncoding> hardware,
                                         EncoderBackendFactory make)
            : codec_type_(codec_of(format))
            , h264_main_(main_profile(format))
            , h264_mode_(h264_packetization_mode(format).value_or(webrtc::H264PacketizationMode::SingleNalUnit))
            , hardware_(std::move(hardware))
            , make_(std::move(make))
            , backend_(make_())
            , name_(backend_->name())
            , trusted_rate_control_(backend_->trusted_rate_control()) {
            if (codec_type_ == VideoCodec::H264)
                async_ = std::make_shared<AsyncFrames>(h264_mode_);
            attach_output();
        }
        HardwareEncoder::~HardwareEncoder() {
            close();
            if (async_)
                async_->set_callback(nullptr);
        }

        void HardwareEncoder::attach_output() {
            if (!async_)
                return;
            if (!backend_->deliver_later(
                    [frames = async_](uint32_t rtp_timestamp, std::expected<EncodedFrame, EncoderFault> frame) {
                        frames->deliver(rtp_timestamp, std::move(frame));
                    }))
                async_.reset();
        }

        template<class Function>
        auto HardwareEncoder::run(utils::DeadlineWorker::Clock::duration deadline, Function function)
            -> std::expected<std::invoke_result_t<Function&, EncoderBackend&>, utils::Timeout> {
            auto result = worker_.run(
                deadline,
                [owner = std::make_shared<BackendOperation>(hardware_->operation(), std::move(backend_), backend_id_),
                 function = std::move(function)]() mutable {
                    auto value = function(*owner->backend);
                    return std::pair(std::move(owner), std::move(value));
                });
            if (!result)
                return std::unexpected(result.error());
            backend_ = std::move(result->first->backend);
            return std::move(result->second);
        }

        void HardwareEncoder::close() {
            controller_.reset();
            if (async_)
                async_->clear();
            if (state_ != State::Encoding)
                return;
            state_ = State::Ready;
            auto closed = run(kHardwareInitDeadline, [](EncoderBackend& backend) {
                backend.close();
                return true;
            });
            if (!closed)
                abandon("close timed out");
        }

        void HardwareEncoder::abandon(const char* operation) {
            hardware_->mark_broken(operation);
            LOG_WARNING() << "Hardware encoder retired id=" << backend_id_ << " encoder=" << name_
                          << " operation=" << operation << " size=" << width_ << "x" << height_ << " native=" << native_
                          << "; cleanup waits for the driver";
            backend_ = make_();
            backend_id_ = ++next_backend_id;
            if (async_) {
                async_->set_callback(nullptr);
                async_->clear();
                async_ = std::make_shared<AsyncFrames>(h264_mode_);
                async_->set_callback(callback_);
                attach_output();
            }
        }

        int32_t HardwareEncoder::Release() {
            close();
            state_ = State::Closed;
            return WEBRTC_VIDEO_CODEC_OK;
        }

        int HardwareEncoder::fail(const EncoderFault& fault) {
            if (state_ != State::Failed)
                RTC_LOG(LS_WARNING) << name_ << ": " << fault.message << "; falling back to software";
            hardware_->mark_broken(fault.message.c_str(), fault.device_lost);
            close();
            state_ = State::Failed;
            return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
        }

        int HardwareEncoder::timed_out(const char* operation) {
            RTC_LOG(LS_WARNING) << name_ << ": " << operation << " timed out; falling back to software";
            abandon(operation);
            controller_.reset();
            state_ = State::Failed;
            return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
        }

        int HardwareEncoder::open(int width, int height) {
            close();
            if (hardware_->broken())
                return fail({"hardware device unavailable", true});
            const EncoderSettings
                settings{codec_type_, h264_main_, width, height, std::max(1U, bitrate_), fps_, colour_, native_};
            auto opened =
                run(kHardwareInitDeadline, [settings](EncoderBackend& backend) { return backend.open(settings); });
            if (!opened)
                return timed_out("open");
            state_ = State::Encoding;
            if (!*opened)
                return fail(opened->error());
            name_ = backend_->name();
            width_ = width;
            height_ = height;
            sent_ = 0;
            if (native_)
                RTC_LOG(LS_INFO) << name_ << ": encoding native frames (zero-copy) at " << width << "x" << height;
            if (codec_type_ == VideoCodec::Av1)
                controller_ = webrtc::CreateScalabilityStructure(webrtc::ScalabilityMode::kL1T1);
            return WEBRTC_VIDEO_CODEC_OK;
        }

        int HardwareEncoder::InitEncode(const webrtc::VideoCodec* codec, const Settings&) {
            Release();
            if (!codec || codec->codecType != webrtc_codec(codec_type_) || codec->width < 2 || codec->height < 2 ||
                codec->width % 2 || codec->height % 2 || codec->maxFramerate == 0 ||
                codec->maxFramerate > std::numeric_limits<uint32_t>::max() / 1000 ||
                codec->startBitrate > std::numeric_limits<uint32_t>::max() / 1000 ||
                codec->maxBitrate > std::numeric_limits<uint32_t>::max() / 1000)
                return WEBRTC_VIDEO_CODEC_ERR_PARAMETER;
            if (codec->numberOfSimulcastStreams > 1)
                return WEBRTC_VIDEO_CODEC_ERR_SIMULCAST_PARAMETERS_NOT_SUPPORTED;
            if (hardware_->broken() ||
                (codec_type_ == VideoCodec::H264 && h264_mode_ != webrtc::H264PacketizationMode::NonInterleaved)) {
                state_ = State::Failed;
                return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
            }
            if (codec->GetScalabilityMode().value_or(webrtc::ScalabilityMode::kL1T1) != webrtc::ScalabilityMode::kL1T1)
                return fail({"Only L1T1 is supported", false});
            codec_ = *codec;
            bitrate_ = codec_.startBitrate * 1000;
            if (codec_.maxBitrate)
                bitrate_ = std::min(bitrate_, codec_.maxBitrate * 1000);
            fps_ = codec_.maxFramerate;
            colour_ = {};
            native_ = false;
            width_ = codec_.width;
            height_ = codec_.height;
            sent_ = 0;
            state_ = bitrate_ ? State::Ready : State::Paused;
            return WEBRTC_VIDEO_CODEC_OK;
        }

        int32_t HardwareEncoder::RegisterEncodeCompleteCallback(webrtc::EncodedImageCallback* callback) {
            callback_ = callback;
            if (async_)
                async_->set_callback(callback);
            return WEBRTC_VIDEO_CODEC_OK;
        }

        void HardwareEncoder::SetRates(const RateControlParameters& rates) {
            if (state_ == State::Closed || state_ == State::Failed)
                return;
            uint32_t bitrate = rates.bitrate.get_sum_bps();
            if (!bitrate) {
                bitrate_ = 0;
                close();
                sent_ = 0;
                state_ = State::Paused;
                return;
            }
            if (!std::isfinite(rates.framerate_fps) || rates.framerate_fps < 1 ||
                rates.framerate_fps > std::numeric_limits<uint32_t>::max() / 1000)
                return;
            if (rates.bitrate.GetBitrate(0, 0) != bitrate) {
                fail({"Only L1T1 rates are supported", false});
                return;
            }
            if (codec_.maxBitrate)
                bitrate = std::min(bitrate, codec_.maxBitrate * 1000);
            const double fps = rates.framerate_fps;
            if (state_ != State::Encoding) {
                bitrate_ = bitrate;
                fps_ = fps;
                state_ = State::Ready;
                return;
            }
            if (bitrate_ == bitrate && fps_ == fps)
                return;
            auto changed = run(kHardwareFrameDeadline,
                               [bitrate, fps](EncoderBackend& backend) { return backend.set_rates(bitrate, fps); });
            if (!changed) {
                timed_out("rate change");
                return;
            }
            if (!*changed) {
                fail(changed->error());
                return;
            }
            bitrate_ = bitrate;
            fps_ = fps;
            switch (**changed) {
                case RateChange::Applied:
                    return;
                case RateChange::NeedsReopen:
                    close();
                    state_ = State::Ready;
                    return;
            }
            LOG_ERROR() << "SetRates: no rate change " << static_cast<int>(**changed);
        }

        std::optional<webrtc::CodecSpecificInfo>
        HardwareEncoder::codec_info(webrtc::EncodedImage& image,
                                    bool key,
                                    std::optional<webrtc::ScalableVideoController::LayerFrameConfig>& layer) {
            switch (codec_type_) {
                case VideoCodec::Av1: {
                    if (key)
                        layer->Keyframe();
                    webrtc::CodecSpecificInfo info;
                    info.codecType = webrtc::kVideoCodecAV1;
                    info.scalability_mode = webrtc::ScalabilityMode::kL1T1;
                    info.generic_frame_info = controller_->OnEncodeDone(*layer);
                    if (key)
                        info.template_structure = controller_->DependencyStructure();
                    return info;
                }
                case VideoCodec::H264:
                    h264_set_qp(parser_, image);
                    return h264_codec_info(h264_mode_, key);
            }
            LOG_ERROR() << "codec_info: no codec " << static_cast<int>(codec_type_);
            return std::nullopt;
        }

        int32_t HardwareEncoder::Encode(const webrtc::VideoFrame& frame,
                                        const std::vector<webrtc::VideoFrameType>* frame_types) {
            if (state_ == State::Failed)
                return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
            if (state_ == State::Closed || !callback_)
                return WEBRTC_VIDEO_CODEC_UNINITIALIZED;
            if (state_ == State::Paused ||
                (frame_types && !frame_types->empty() && frame_types->front() == webrtc::VideoFrameType::kEmptyFrame))
                return WEBRTC_VIDEO_CODEC_NO_OUTPUT;
            if (!frame.video_frame_buffer() || frame.width() < 2 || frame.height() < 2 || frame.width() % 2 ||
                frame.height() % 2)
                return fail({"Invalid input dimensions", false});
            const EncoderColour colour = colour_of(frame.color_space());
            webrtc::scoped_refptr<webrtc::VideoFrameBuffer> buffer = frame.video_frame_buffer();
            const bool native = backend_->native_input(*buffer);
            if (state_ == State::Ready || frame.width() != width_ || frame.height() != height_ || colour != colour_ ||
                native != native_) {
                colour_ = colour;
                native_ = native;
                const int result = open(frame.width(), frame.height());
                if (result != WEBRTC_VIDEO_CODEC_OK)
                    return result;
            }
            if (!native) {
                buffer = buffer->ToI420();
                if (!buffer)
                    return fail({"I420 conversion failed", false});
            }
            const bool requested_key =
                frame_types &&
                std::ranges::find(*frame_types, webrtc::VideoFrameType::kVideoFrameKey) != frame_types->end();
            std::optional<webrtc::ScalableVideoController::LayerFrameConfig> layer;
            if (controller_)
                layer = controller_->NextFrameConfig(requested_key).front();
            const bool force_key = layer ? layer->IsKeyframe() : requested_key || sent_ == 0;
            if (async_) {
                if (auto fault = async_->take_fault())
                    return fail(*fault);
                async_->expect(frame,
                               force_key,
                               codec_.mode == webrtc::VideoCodecMode::kScreensharing
                                   ? webrtc::VideoContentType::SCREENSHARE
                                   : webrtc::VideoContentType::UNSPECIFIED);
                auto submitted = run(sent_ == 0 ? kHardwareInitDeadline : kHardwareFrameDeadline,
                                     [buffer, timestamp = frame.rtp_timestamp(), force_key](EncoderBackend& backend) {
                                         return backend.encode(*buffer, timestamp, force_key);
                                     });
                if (!submitted)
                    return timed_out("encode");
                if (!*submitted) {
                    async_->forget(frame.rtp_timestamp());
                    return fail(submitted->error());
                }
                ++sent_;
                return WEBRTC_VIDEO_CODEC_OK;
            }
            // A session's first frame also pays for the driver's deferred setup.
            auto result = run(sent_ == 0 ? kHardwareInitDeadline : kHardwareFrameDeadline,
                              [buffer, timestamp = frame.rtp_timestamp(), force_key](EncoderBackend& backend) {
                                  return backend.encode(*buffer, timestamp, force_key);
                              });
            if (!result)
                return timed_out("encode");
            if (!*result)
                return fail(result->error());
            if (!(*result)->data || !(*result)->data->size())
                return fail({"Encoder returned an empty frame", false});
            ++sent_;
            webrtc::EncodedImage encoded;
            encoded.SetEncodedData(std::move((*result)->data));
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
            const bool key = (*result)->key;
            encoded._frameType =
                key ? webrtc::VideoFrameType::kVideoFrameKey : webrtc::VideoFrameType::kVideoFrameDelta;
            encoded.qp_ = -1;
            encoded.timing_.flags = webrtc::VideoSendTiming::kInvalid;
            const auto info = codec_info(encoded, key, layer);
            if (!info)
                return fail({"Unknown codec", false});
            const auto delivered = callback_->OnEncodedImage(encoded, &*info);
            return delivered.error == webrtc::EncodedImageCallback::Result::OK ? WEBRTC_VIDEO_CODEC_OK
                                                                               : WEBRTC_VIDEO_CODEC_ERROR;
        }

        webrtc::VideoEncoder::EncoderInfo HardwareEncoder::GetEncoderInfo() const {
            EncoderInfo info;
            info.implementation_name = name_;
            info.is_hardware_accelerated = true;
            info.supports_simulcast = false;
            info.supports_native_handle = false;
            info.has_trusted_rate_controller = trusted_rate_control_;
            info.requested_resolution_alignment = 2;
            info.apply_alignment_to_all_simulcast_layers = true;
            info.scaling_settings = ScalingSettings::kOff;
            info.preferred_pixel_formats = {webrtc::VideoFrameBuffer::Type::kI420};
            return info;
        }
    } // namespace

    std::unique_ptr<webrtc::VideoEncoder> create_hardware_encoder(const webrtc::SdpVideoFormat& format,
                                                                  std::shared_ptr<HardwareEncoding> hardware,
                                                                  EncoderBackendFactory make) {
        return std::make_unique<HardwareEncoder>(format, std::move(hardware), std::move(make));
    }

} // namespace driscord::media::detail
