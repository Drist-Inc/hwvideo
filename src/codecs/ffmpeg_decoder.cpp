#include "hwvideo/decoder.hpp"
#include "hwvideo/log.hpp"

#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>

namespace hwvideo {
    namespace {
        using Clock = std::chrono::steady_clock;
        constexpr size_t kMaxPendingMetadata = 64;
        constexpr int kMaxH264Refs = 16;

        const char* decoder_name(VideoCodec codec) {
            switch (codec) {
                case VideoCodec::Av1:
                    return "av1";
                case VideoCodec::H264:
                    return "h264";
            }
            HWVIDEO_LOG_ERROR() << "FFmpeg decoder: no codec " << static_cast<int>(codec);
            return "";
        }

        VideoColor frame_colour(const AVFrame& frame) {
            const bool full = frame.color_range == AVCOL_RANGE_JPEG;
            if (frame.colorspace == AVCOL_SPC_BT2020_NCL || frame.colorspace == AVCOL_SPC_BT2020_CL)
                return full ? VideoColor::Bt2020Full : VideoColor::Bt2020Limited;
            const bool bt601 = frame.colorspace == AVCOL_SPC_BT470BG || frame.colorspace == AVCOL_SPC_SMPTE170M;
            if (bt601)
                return full ? VideoColor::Bt601Full : VideoColor::Bt601Limited;
            return full ? VideoColor::Bt709Full : VideoColor::Bt709Limited;
        }

        bool is_ffmpeg_device_lost(int status) noexcept {
            return status == AVERROR(EIO) || status == AVERROR(ENODEV) || status == AVERROR(ENXIO);
        }

        int64_t safe_ms_to_us(int64_t ms) noexcept {
            constexpr int64_t kMaxMs = std::numeric_limits<int64_t>::max() / 1000;
            constexpr int64_t kMinMs = std::numeric_limits<int64_t>::min() / 1000;
            if (ms > kMaxMs)
                return std::numeric_limits<int64_t>::max();
            if (ms < kMinMs)
                return std::numeric_limits<int64_t>::min();
            return ms * 1000;
        }

        class FfmpegDecoder final : public VideoDecoder {
        public:
            FfmpegDecoder(std::shared_ptr<const FfmpegApi> api, VideoCodec codec, std::unique_ptr<FfmpegFrames> frames);
            ~FfmpegDecoder() override;
            bool configure() override;
            void set_callback(DecodedCallback callback) override;
            DecodeStatus decode(const EncodedInput& input) override;
            void release() override;
            const char* name() const override;
            std::optional<DecoderFault> last_fault() const override;

        private:
            enum class State
            {
                Unconfigured,
                AwaitingKeyframe,
                Decoding,
                Failed,
            };

            struct Metadata {
                uint32_t timestamp = 0;
                int64_t ntp_time_ms = 0;
                uint32_t encoded_width = 0;
                uint32_t encoded_height = 0;
                std::optional<VideoColor> color;
            };

            static AVPixelFormat select_format(AVCodecContext* context, const AVPixelFormat* formats);
            bool open_codec();
            bool prepare_pool(AVCodecContext& context);
            DecodeStatus output(Clock::time_point started);
            DecodeStatus fail(const char* operation, int status);

            const std::shared_ptr<const FfmpegApi> api_;
            const VideoCodec codec_;
            const std::unique_ptr<FfmpegFrames> frames_;
            AVBufferRef* device_ = nullptr;
            AVCodecContext* context_ = nullptr;
            AVPacket* packet_ = nullptr;
            AVFrame* frame_ = nullptr;
            DecodedCallback callback_;
            State state_ = State::Unconfigured;
            uint64_t generation_ = 0;
            int64_t next_pts_ = 0;
            std::map<int64_t, Metadata> pending_;
            std::optional<DecoderFault> last_fault_;
        };

        FfmpegDecoder::FfmpegDecoder(std::shared_ptr<const FfmpegApi> api,
                                     VideoCodec codec,
                                     std::unique_ptr<FfmpegFrames> frames)
            : api_(std::move(api))
            , codec_(codec)
            , frames_(std::move(frames)) {}

        FfmpegDecoder::~FfmpegDecoder() { release(); }

        bool FfmpegDecoder::configure() {
            release();
            return open_codec();
        }

        bool FfmpegDecoder::open_codec() {
            api_->av_frame_free(&frame_);
            api_->av_packet_free(&packet_);
            api_->avcodec_free_context(&context_);
            pending_.clear();
            state_ = State::Unconfigured;
            ++generation_;
            const auto* codec = find_hardware_decoder(*api_, codec_, frames_->format());
            if (!codec) {
                last_fault_ = DecoderFault::config("No FFmpeg hardware decoder available");
                HWVIDEO_LOG_WARNING() << frames_->name() << " " << decoder_name(codec_)
                                      << ": no FFmpeg hardware decoder";
                return false;
            }
            if (!device_)
                device_ = frames_->device(*api_);
            context_ = device_ ? api_->avcodec_alloc_context3(codec) : nullptr;
            packet_ = api_->av_packet_alloc();
            frame_ = api_->av_frame_alloc();
            if (context_)
                context_->hw_device_ctx = api_->av_buffer_ref(device_);
            if (!context_ || !packet_ || !frame_ || !context_->hw_device_ctx) {
                last_fault_ =
                    device_ ? DecoderFault::config("FFmpeg decoder context allocation failed")
                            : DecoderFault::device("Hardware decode device unavailable");
                HWVIDEO_LOG_WARNING() << frames_->name() << " " << decoder_name(codec_) << ": device unavailable";
                release();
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
                const auto open_fault = DecoderFault{
                    std::string("avcodec_open2 failed (") + std::to_string(opened) + ")",
                    is_ffmpeg_device_lost(opened),
                    is_ffmpeg_device_lost(opened) ? FaultKind::DeviceLost : FaultKind::Config};
                last_fault_ = open_fault;
                HWVIDEO_LOG_WARNING() << frames_->name() << " " << decoder_name(codec_) << ": open failed: " << opened;
                release();
                last_fault_ = open_fault;
                return false;
            }
            last_fault_.reset();
            state_ = State::AwaitingKeyframe;
            return true;
        }

        void FfmpegDecoder::set_callback(DecodedCallback callback) { callback_ = std::move(callback); }

        void FfmpegDecoder::release() {
            api_->av_frame_free(&frame_);
            api_->av_packet_free(&packet_);
            api_->avcodec_free_context(&context_);
            api_->av_buffer_unref(&device_);
            pending_.clear();
            state_ = State::Unconfigured;
            ++generation_;
        }

        const char* FfmpegDecoder::name() const { return frames_->name(); }

        std::optional<DecoderFault> FfmpegDecoder::last_fault() const { return last_fault_; }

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
                        std::clamp(context.refs, 1, kMaxH264Refs) + kH264DecodeSurfaceMargin;
                    if (api_->av_hwframe_ctx_init(pool) < 0) {
                        api_->av_buffer_unref(&pool);
                        return false;
                    }
                    api_->av_buffer_unref(&context.hw_frames_ctx);
                    context.hw_frames_ctx = pool;
                    return true;
                }
            }
            HWVIDEO_LOG_ERROR() << "FFmpeg decoder: no codec " << static_cast<int>(codec_);
            return false;
        }

        DecodeStatus FfmpegDecoder::fail(const char* operation, int status) {
            if (state_ != State::Failed)
                HWVIDEO_LOG_WARNING() << frames_->name() << " " << decoder_name(codec_) << " " << operation
                                      << " failed: " << status << "; using software decoding";
            last_fault_ = is_ffmpeg_device_lost(status)
                              ? DecoderFault::device(std::string(operation) + " failed (" + std::to_string(status) + ")")
                              : DecoderFault::config(std::string(operation) + " failed (" + std::to_string(status) + ")");
            state_ = State::Failed;
            pending_.clear();
            if (frame_)
                api_->av_frame_unref(frame_);
            return DecodeStatus::FallbackSoftware;
        }

        DecodeStatus FfmpegDecoder::decode(const EncodedInput& input) {
            if (state_ == State::Unconfigured || !callback_)
                return DecodeStatus::Uninitialized;
            if (state_ == State::Failed)
                return DecodeStatus::FallbackSoftware;
            if (input.data.empty() || input.data.size() > kMaxBitstreamBytes ||
                input.data.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
                return DecodeStatus::InvalidInput;
            if (state_ == State::AwaitingKeyframe && !input.keyframe)
                return DecodeStatus::NeedKeyframe;
            if (codec_ == VideoCodec::Av1 && input.keyframe && context_->width > 0 && input.encoded_width > 0 &&
                input.encoded_height > 0 &&
                (input.encoded_width != static_cast<uint32_t>(context_->width) ||
                 input.encoded_height != static_cast<uint32_t>(context_->height))) {
                // FFmpeg 7.1 keeps AV1 hardware surfaces at the previous sequence size.
                HWVIDEO_LOG_INFO() << frames_->name() << " av1 resolution changed: " << context_->width << "x"
                                   << context_->height << " -> " << input.encoded_width << "x" << input.encoded_height;
                if (!open_codec()) {
                    if (last_fault_) {
                        state_ = State::Failed;
                        pending_.clear();
                        return DecodeStatus::FallbackSoftware;
                    }
                    return fail("resolution change", AVERROR(EINVAL));
                }
            }
            state_ = State::Decoding;
            const auto decode_generation = generation_;
            const auto started = Clock::now();
            const auto pts = ++next_pts_;
            while (pending_.size() >= kMaxPendingMetadata) pending_.erase(pending_.begin());
            pending_.emplace(pts,
                             Metadata{
                                 .timestamp = input.timestamp,
                                 .ntp_time_ms = input.ntp_time_ms,
                                 .encoded_width = input.encoded_width,
                                 .encoded_height = input.encoded_height,
                                 .color = input.color,
                             });
            packet_->data = const_cast<uint8_t*>(input.data.data());
            packet_->size = static_cast<int>(input.data.size());
            packet_->pts = pts;
            packet_->flags = input.keyframe ? AV_PKT_FLAG_KEY : 0;
            const int sent = api_->avcodec_send_packet(context_, packet_);
            packet_->data = nullptr;
            packet_->size = 0;
            if (sent < 0)
                return fail("packet decoding", sent);
            bool delivered = false;
            bool dropped = false;
            while (generation_ == decode_generation && context_ && frame_) {
                const int received = api_->avcodec_receive_frame(context_, frame_);
                if (received == AVERROR(EAGAIN))
                    break;
                if (received < 0)
                    return fail("frame decoding", received);
                const auto status = output(started);
                if (status != DecodeStatus::Ok && status != DecodeStatus::NoOutput)
                    return status;
                delivered = delivered || status == DecodeStatus::Ok;
                dropped = dropped || status == DecodeStatus::NoOutput;
            }
            if (delivered)
                return DecodeStatus::Ok;
            return (dropped && !pending_.contains(pts)) ? DecodeStatus::NoOutput : DecodeStatus::Ok;
        }

        DecodeStatus FfmpegDecoder::output(Clock::time_point started) {
            const auto* pool = frame_->hw_frames_ctx
                                   ? reinterpret_cast<const AVHWFramesContext*>(frame_->hw_frames_ctx->data)
                                   : nullptr;
            if (frame_->format != frames_->format() || !pool)
                return fail("hardware frame", frame_->format);
            if (pool->sw_format != AV_PIX_FMT_NV12)
                return fail("NV12 output", pool->sw_format);
            if ((frame_->flags & AV_FRAME_FLAG_CORRUPT) || frame_->decode_error_flags) {
                HWVIDEO_LOG_WARNING() << frames_->name() << " " << decoder_name(codec_)
                                      << " corrupt frame flags=" << frame_->flags
                                      << " errors=" << frame_->decode_error_flags << "; waiting for a keyframe";
                api_->av_frame_unref(frame_);
                pending_.clear();
                state_ = State::AwaitingKeyframe;
                return DecodeStatus::NeedKeyframe;
            }
            if (frame_->width <= 0 || frame_->height <= 0 || frame_->width > kMaxFrameDimension ||
                frame_->height > kMaxFrameDimension)
                return fail("invalid frame dimensions", AVERROR_INVALIDDATA);
            const auto metadata = pending_.find(frame_->pts);
            if (metadata == pending_.end())
                return fail("frame timestamp", static_cast<int>(frame_->pts));
            const auto stamp = metadata->second;
            pending_.erase(metadata);
            const int width = frame_->width;
            const int height = frame_->height;
            const int encoded_width =
                stamp.encoded_width > 0 && stamp.encoded_width <= static_cast<uint32_t>(kMaxFrameDimension)
                    ? static_cast<int>(stamp.encoded_width)
                    : width;
            const int encoded_height =
                stamp.encoded_height > 0 && stamp.encoded_height <= static_cast<uint32_t>(kMaxFrameDimension)
                    ? static_cast<int>(stamp.encoded_height)
                    : height;
            const auto colour = stamp.color.value_or(frame_colour(*frame_));
            auto gpu = frames_->take(*frame_);
            api_->av_frame_unref(frame_);
            if (!gpu)
                return DecodeStatus::NoOutput;
            const GpuVideoFrameView view{
                .frame = std::move(gpu),
                .width = width,
                .height = height,
                .encoded_width = encoded_width,
                .encoded_height = encoded_height,
                .timestamp = stamp.timestamp,
                .timestamp_us = safe_ms_to_us(stamp.ntp_time_ms),
                .color = colour,
            };
            const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - started).count();
            auto cb = callback_;
            if (cb)
                cb(view, static_cast<int32_t>(std::min<int64_t>(elapsed, std::numeric_limits<int32_t>::max())));
            return DecodeStatus::Ok;
        }

    } // namespace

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

    std::unique_ptr<VideoDecoder> create_ffmpeg_decoder(std::shared_ptr<const FfmpegApi> api,
                                                        VideoCodec codec,
                                                        std::unique_ptr<FfmpegFrames> frames) {
        if (!api || !frames)
            return nullptr;
        return std::make_unique<FfmpegDecoder>(std::move(api), codec, std::move(frames));
    }

} // namespace hwvideo

#endif
