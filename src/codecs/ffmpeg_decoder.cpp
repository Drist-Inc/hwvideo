#include "media/video/codecs/ffmpeg_decoder.hpp"
#include "media/media_config.hpp"
#include "media/video/sinks.hpp"

#include "api/make_ref_counted.h"
#include "api/video/color_space.h"
#include "api/video/encoded_image.h"
#include "modules/video_coding/include/video_error_codes.h"
#include "utils/log.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <utility>

namespace driscord::media::detail {
    namespace {
        using Clock = std::chrono::steady_clock;

        const char* decoder_name(VideoCodec codec) {
            switch (codec) {
                case VideoCodec::Av1:
                    return "av1";
                case VideoCodec::H264:
                    return "h264";
            }
            LOG_ERROR() << "FFmpeg decoder: no codec " << static_cast<int>(codec);
            return "";
        }

        webrtc::VideoCodecType codec_type(VideoCodec codec) {
            switch (codec) {
                case VideoCodec::Av1:
                    return webrtc::kVideoCodecAV1;
                case VideoCodec::H264:
                    return webrtc::kVideoCodecH264;
            }
            LOG_ERROR() << "FFmpeg decoder: no codec " << static_cast<int>(codec);
            return webrtc::kVideoCodecGeneric;
        }

        webrtc::ColorSpace frame_colour(const AVFrame& frame) {
            webrtc::ColorSpace colour;
            colour.set_primaries_from_uint8(static_cast<uint8_t>(frame.color_primaries));
            colour.set_transfer_from_uint8(static_cast<uint8_t>(frame.color_trc));
            colour.set_matrix_from_uint8(static_cast<uint8_t>(frame.colorspace));
            colour.set_range_from_uint8(static_cast<uint8_t>(frame.color_range == AVCOL_RANGE_JPEG
                                                                 ? webrtc::ColorSpace::RangeID::kFull
                                                                 : webrtc::ColorSpace::RangeID::kLimited));
            return colour;
        }

        class FfmpegDecoder final : public webrtc::VideoDecoder {
        public:
            FfmpegDecoder(std::shared_ptr<const FfmpegApi> api, VideoCodec codec, std::unique_ptr<FfmpegFrames> frames);
            ~FfmpegDecoder() override;
            bool Configure(const Settings& settings) override;
            int32_t Decode(const webrtc::EncodedImage& image, int64_t render_time_ms) override;
            int32_t RegisterDecodeCompleteCallback(webrtc::DecodedImageCallback* callback) override;
            int32_t Release() override;
            DecoderInfo GetDecoderInfo() const override;
            const char* ImplementationName() const override;

        private:
            enum class State
            {
                Unconfigured,
                AwaitingKeyframe,
                Decoding,
                Failed
            };
            struct Metadata {
                uint32_t rtp_timestamp = 0;
                int64_t ntp_time_ms = 0;
                std::optional<webrtc::ColorSpace> colour;
            };
            struct Stats {
                std::optional<Clock::time_point> started;
                uint64_t calls = 0;
                uint64_t frames = 0;
                uint64_t drops = 0;
                Clock::duration decode_total{};
                Clock::duration decode_max{};
                Clock::duration send_total{};
                Clock::duration receive_total{};
                Clock::duration export_total{};
            };

            static AVPixelFormat select_format(AVCodecContext* context, const AVPixelFormat* formats);
            bool prepare_pool(AVCodecContext& context);
            int32_t output(Clock::time_point started);
            int32_t fail(const char* operation, int status);
            void record(Clock::time_point started);

            const std::shared_ptr<const FfmpegApi> api_;
            const VideoCodec codec_;
            const std::unique_ptr<FfmpegFrames> frames_;
            AVBufferRef* device_ = nullptr;
            AVCodecContext* context_ = nullptr;
            AVPacket* packet_ = nullptr;
            AVFrame* frame_ = nullptr;
            webrtc::DecodedImageCallback* callback_ = nullptr;
            State state_ = State::Unconfigured;
            int64_t next_pts_ = 0;
            std::map<int64_t, Metadata> pending_;
            int width_ = 0;
            int height_ = 0;
            Stats stats_;
        };

        FfmpegDecoder::FfmpegDecoder(std::shared_ptr<const FfmpegApi> api,
                                     VideoCodec codec,
                                     std::unique_ptr<FfmpegFrames> frames)
            : api_(std::move(api))
            , codec_(codec)
            , frames_(std::move(frames)) {}

        FfmpegDecoder::~FfmpegDecoder() { Release(); }

        bool FfmpegDecoder::Configure(const Settings& settings) {
            Release();
            if (settings.codec_type() != codec_type(codec_) && settings.codec_type() != webrtc::kVideoCodecGeneric)
                return false;
            const auto* codec = find_hardware_decoder(*api_, codec_, frames_->format());
            if (!codec) {
                LOG_WARNING() << frames_->name() << " " << decoder_name(codec_) << ": no FFmpeg hardware decoder";
                return false;
            }
            device_ = frames_->device(*api_);
            context_ = device_ ? api_->avcodec_alloc_context3(codec) : nullptr;
            packet_ = api_->av_packet_alloc();
            frame_ = api_->av_frame_alloc();
            if (context_)
                context_->hw_device_ctx = api_->av_buffer_ref(device_);
            if (!context_ || !packet_ || !frame_ || !context_->hw_device_ctx) {
                LOG_WARNING() << frames_->name() << " " << decoder_name(codec_) << ": device unavailable";
                Release();
                return false;
            }
            context_->opaque = this;
            context_->get_format = select_format;
            context_->thread_count = 1;
            context_->flags |= AV_CODEC_FLAG_LOW_DELAY;
            context_->hwaccel_flags |= AV_HWACCEL_FLAG_IGNORE_LEVEL;
            if (codec_ == VideoCodec::H264)
                context_->hwaccel_flags |= AV_HWACCEL_FLAG_ALLOW_PROFILE_MISMATCH;
            context_->extra_hw_frames = 0;
            if (const int opened = api_->avcodec_open2(context_, codec, nullptr); opened < 0) {
                LOG_WARNING() << frames_->name() << " " << decoder_name(codec_) << ": open failed: " << opened;
                Release();
                return false;
            }
            state_ = State::AwaitingKeyframe;
            return true;
        }

        int32_t FfmpegDecoder::RegisterDecodeCompleteCallback(webrtc::DecodedImageCallback* callback) {
            callback_ = callback;
            return WEBRTC_VIDEO_CODEC_OK;
        }

        int32_t FfmpegDecoder::Release() {
            api_->av_frame_free(&frame_);
            api_->av_packet_free(&packet_);
            api_->avcodec_free_context(&context_);
            api_->av_buffer_unref(&device_);
            pending_.clear();
            stats_ = {};
            state_ = State::Unconfigured;
            return WEBRTC_VIDEO_CODEC_OK;
        }

        webrtc::VideoDecoder::DecoderInfo FfmpegDecoder::GetDecoderInfo() const { return {frames_->name(), true}; }

        const char* FfmpegDecoder::ImplementationName() const { return frames_->name(); }

        AVPixelFormat FfmpegDecoder::select_format(AVCodecContext* context, const AVPixelFormat* formats) {
            auto& decoder = *static_cast<FfmpegDecoder*>(context->opaque);
            const auto wanted = decoder.frames_->format();
            for (const auto* format = formats; *format != AV_PIX_FMT_NONE; ++format) {
                if (*format == wanted)
                    return decoder.prepare_pool(*context) ? wanted : AV_PIX_FMT_NONE;
            }
            return AV_PIX_FMT_NONE;
        }

        bool FfmpegDecoder::prepare_pool(AVCodecContext& context) {
            switch (codec_) {
                case VideoCodec::Av1:
                    return true;
                case VideoCodec::H264: {
                    if (frames_->format() != AV_PIX_FMT_D3D11)
                        return true;
                    AVBufferRef* pool = nullptr;
                    if (api_->avcodec_get_hw_frames_parameters(&context,
                                                               context.hw_device_ctx,
                                                               frames_->format(),
                                                               &pool) < 0)
                        return false;
                    reinterpret_cast<AVHWFramesContext*>(pool->data)->initial_pool_size =
                        std::max(context.refs, 1) + kH264DecodeSurfaceMargin;
                    if (api_->av_hwframe_ctx_init(pool) < 0) {
                        api_->av_buffer_unref(&pool);
                        return false;
                    }
                    api_->av_buffer_unref(&context.hw_frames_ctx);
                    context.hw_frames_ctx = pool;
                    return true;
                }
            }
            LOG_ERROR() << "FFmpeg decoder: no codec " << static_cast<int>(codec_);
            return false;
        }

        int32_t FfmpegDecoder::fail(const char* operation, int status) {
            if (state_ != State::Failed)
                LOG_WARNING() << frames_->name() << " " << decoder_name(codec_) << " " << operation
                              << " failed: " << status << "; using software decoding";
            state_ = State::Failed;
            pending_.clear();
            if (frame_)
                api_->av_frame_unref(frame_);
            return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
        }

        int32_t FfmpegDecoder::Decode(const webrtc::EncodedImage& image, int64_t) {
            if (state_ == State::Unconfigured || !callback_)
                return WEBRTC_VIDEO_CODEC_UNINITIALIZED;
            if (state_ == State::Failed)
                return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
            if (!image.data() || !image.size() || image.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
                return WEBRTC_VIDEO_CODEC_ERR_PARAMETER;
            if (state_ == State::AwaitingKeyframe && !image.IsKey())
                return WEBRTC_VIDEO_CODEC_ERROR;
            state_ = State::Decoding;
            const auto started = Clock::now();
            const auto pts = ++next_pts_;
            pending_.emplace(pts,
                             Metadata{image.RtpTimestamp(),
                                      image.NtpTimeMs(),
                                      image.ColorSpace() ? std::optional(*image.ColorSpace()) : std::nullopt});
            packet_->data = const_cast<uint8_t*>(image.data());
            packet_->size = static_cast<int>(image.size());
            packet_->pts = pts;
            packet_->flags = image.IsKey() ? AV_PKT_FLAG_KEY : 0;
            const auto send_started = Clock::now();
            const int sent = api_->avcodec_send_packet(context_, packet_);
            stats_.send_total += Clock::now() - send_started;
            packet_->data = nullptr;
            packet_->size = 0;
            if (sent < 0)
                return fail("packet decoding", sent);
            bool delivered = false;
            while (true) {
                const auto receive_started = Clock::now();
                const int received = api_->avcodec_receive_frame(context_, frame_);
                stats_.receive_total += Clock::now() - receive_started;
                if (received == AVERROR(EAGAIN))
                    break;
                if (received < 0)
                    return fail("frame decoding", received);
                const auto status = output(started);
                if (status != WEBRTC_VIDEO_CODEC_OK && status != WEBRTC_VIDEO_CODEC_NO_OUTPUT) {
                    record(started);
                    return status;
                }
                delivered = delivered || status == WEBRTC_VIDEO_CODEC_OK;
            }
            pending_.erase(pending_.begin(), pending_.upper_bound(pts));
            record(started);
            return delivered ? WEBRTC_VIDEO_CODEC_OK : WEBRTC_VIDEO_CODEC_NO_OUTPUT;
        }

        int32_t FfmpegDecoder::output(Clock::time_point started) {
            const auto* pool = frame_->hw_frames_ctx
                                   ? reinterpret_cast<const AVHWFramesContext*>(frame_->hw_frames_ctx->data)
                                   : nullptr;
            if (frame_->format != frames_->format() || !pool)
                return fail("hardware frame", frame_->format);
            if (pool->sw_format != AV_PIX_FMT_NV12)
                return fail("NV12 output", pool->sw_format);
            if ((frame_->flags & AV_FRAME_FLAG_CORRUPT) || frame_->decode_error_flags) {
                LOG_WARNING() << frames_->name() << " " << decoder_name(codec_)
                              << " corrupt frame flags=" << frame_->flags << " errors=" << frame_->decode_error_flags
                              << "; waiting for a keyframe";
                api_->av_frame_unref(frame_);
                pending_.clear();
                state_ = State::AwaitingKeyframe;
                return WEBRTC_VIDEO_CODEC_ERROR;
            }
            const auto metadata = pending_.find(frame_->pts);
            if (metadata == pending_.end())
                return fail("frame timestamp", static_cast<int>(frame_->pts));
            const auto stamp = metadata->second;
            pending_.erase(pending_.begin(), std::next(metadata));
            const int width = frame_->width;
            const int height = frame_->height;
            const auto colour = stamp.colour.value_or(frame_colour(*frame_));
            const auto export_started = Clock::now();
            auto gpu = frames_->take(*frame_);
            stats_.export_total += Clock::now() - export_started;
            api_->av_frame_unref(frame_);
            if (!gpu) {
                ++stats_.drops;
                return WEBRTC_VIDEO_CODEC_NO_OUTPUT;
            }
            width_ = width;
            height_ = height;
            auto frame =
                webrtc::VideoFrame::Builder()
                    .set_video_frame_buffer(webrtc::make_ref_counted<GpuFrameBuffer>(std::move(gpu), width, height))
                    .set_rtp_timestamp(stamp.rtp_timestamp)
                    .set_ntp_time_ms(stamp.ntp_time_ms)
                    .set_color_space(colour)
                    .build();
            ++stats_.frames;
            const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - started).count();
            callback_->Decoded(frame,
                               static_cast<int32_t>(std::min<int64_t>(elapsed, std::numeric_limits<int32_t>::max())),
                               std::nullopt);
            return WEBRTC_VIDEO_CODEC_OK;
        }

        void FfmpegDecoder::record(Clock::time_point started) {
            const auto now = Clock::now();
            const auto elapsed = now - started;
            ++stats_.calls;
            stats_.decode_total += elapsed;
            stats_.decode_max = std::max(stats_.decode_max, elapsed);
            if (!stats_.started)
                stats_.started = started;
            if (now - *stats_.started < livekit_config::kStatsInterval)
                return;
            const auto seconds = std::chrono::duration<double>(now - *stats_.started).count();
            const auto milliseconds = [](Clock::duration duration) {
                return std::chrono::duration<double, std::milli>(duration).count();
            };
            LOG_INFO() << frames_->name() << " stats codec=" << decoder_name(codec_) << " size=" << width_ << "x"
                       << height_ << " interval_s=" << seconds << " frames=" << stats_.frames
                       << " fps=" << stats_.frames / seconds
                       << " decode_ms_avg=" << milliseconds(stats_.decode_total) / static_cast<double>(stats_.calls)
                       << " decode_ms_max=" << milliseconds(stats_.decode_max)
                       << " send_ms_avg=" << milliseconds(stats_.send_total) / static_cast<double>(stats_.calls)
                       << " receive_ms_avg=" << milliseconds(stats_.receive_total) / static_cast<double>(stats_.calls)
                       << " export_ms_avg=" << milliseconds(stats_.export_total) / static_cast<double>(stats_.calls)
                       << " drops=" << stats_.drops << " leased_peak=" << frames_->take_leased_peak();
            stats_ = {};
            stats_.started = now;
        }
    } // namespace

    void FrameLeases::acquire() {
        std::scoped_lock lock(mutex_);
        peak_ = std::max(peak_, ++live_);
    }

    void FrameLeases::release() {
        std::scoped_lock lock(mutex_);
        --live_;
    }

    size_t FrameLeases::take_peak() {
        std::scoped_lock lock(mutex_);
        return std::exchange(peak_, live_);
    }

    const AVCodec* find_hardware_decoder(const FfmpegApi& api, VideoCodec codec, AVPixelFormat format) {
        const auto* decoder = api.avcodec_find_decoder_by_name(decoder_name(codec));
        if (!decoder)
            return nullptr;
        for (int index = 0;; ++index) {
            const auto* config = api.avcodec_get_hw_config(decoder, index);
            if (!config)
                return nullptr;
            if (config->pix_fmt == format && (config->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX))
                return decoder;
        }
    }

    std::unique_ptr<webrtc::VideoDecoder> create_ffmpeg_decoder(std::shared_ptr<const FfmpegApi> api,
                                                                VideoCodec codec,
                                                                std::unique_ptr<FfmpegFrames> frames) {
        if (!api || !frames)
            return nullptr;
        return std::make_unique<FfmpegDecoder>(std::move(api), codec, std::move(frames));
    }

} // namespace driscord::media::detail
