#include "hwvideo/backends.hpp"
#include "hwvideo/bitstream.hpp"
#include "hwvideo/ffmpeg_api.hpp"
#include "hwvideo/frame_geometry.hpp"
#include "gpu/linux/ffmpeg_frames.hpp"

#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <filesystem>
#include <span>
#include <string_view>
#include <utility>

namespace hwvideo {
    namespace {
        std::unexpected<EncoderFault> config_fault(std::string message) {
            return std::unexpected(EncoderFault{std::move(message), false});
        }

        std::unexpected<EncoderFault> device_fault(std::string message) {
            return std::unexpected(EncoderFault{std::move(message), true});
        }

        std::unexpected<EncoderFault> ffmpeg_fault(const char* operation, int status) {
            const bool lost = status == AVERROR(EIO) || status == AVERROR(ENODEV) || status == AVERROR(ENXIO);
            return std::unexpected(EncoderFault{std::string(operation) + " (" + std::to_string(status) + ")", lost});
        }

        class VaapiBackend final : public EncoderBackend {
        public:
            VaapiBackend(std::string id, std::shared_ptr<const FfmpegApi> api);
            ~VaapiBackend() override;
            void release_resources() override;
            bool native_input(const FrameInput& frame) const override;
            bool deliver_later(EncodedOutput output) override;
            std::expected<void, EncoderFault> open(const EncoderSettings& settings) override;
            std::expected<EncodedPacket, EncoderFault>
            encode(const FrameInput& frame, uint32_t rtp_timestamp, bool key) override;
            std::expected<RateChange, EncoderFault> set_rates(uint32_t bitrate, double fps) override;
            void close() override;
            std::string name() const override;
            bool trusted_rate_control() const override;

        private:
            const std::string id_;
            const std::string name_;
            std::shared_ptr<const FfmpegApi> api_;
            uint32_t bitrate_ = 0;
            int fps_ = 0;
            AVBufferRef* device_ = nullptr;
            AVBufferRef* pool_ = nullptr;
            AVCodecContext* context_ = nullptr;
            AVFrame* mapped_ = nullptr;
            AVFrame* hardware_ = nullptr;
            AVPacket* packet_ = nullptr;
            int64_t pts_ = 0;
        };

        constexpr std::string_view kNodePrefix = "vaapi:/dev/dri/renderD";

        VaapiBackend::VaapiBackend(std::string id, std::shared_ptr<const FfmpegApi> api)
            : id_(std::move(id))
            , name_(id_.starts_with(kNodePrefix)
                        ? "VA-API H.264 (" + std::filesystem::path(id_.substr(6)).filename().string() + ")"
                        : id_)
            , api_(std::move(api)) {}

        VaapiBackend::~VaapiBackend() { release_resources(); }

        void VaapiBackend::release_resources() {
            close();
            if (api_) {
                api_->av_buffer_unref(&pool_);
                api_->av_buffer_unref(&device_);
            }
        }

        bool VaapiBackend::deliver_later(EncodedOutput) { return false; }

        bool VaapiBackend::native_input(const FrameInput&) const { return false; }

        std::string VaapiBackend::name() const { return name_; }

        bool VaapiBackend::trusted_rate_control() const { return true; }

        std::expected<RateChange, EncoderFault> VaapiBackend::set_rates(uint32_t bitrate, double fps) {
            const double safe_fps = std::clamp(std::isfinite(fps) ? fps : kMinEncoderFps, kMinEncoderFps, kMaxEncoderFps);
            // libavcodec fixes VA-API rate control when the encoder opens.
            return bitrate == bitrate_ && static_cast<int>(std::lround(safe_fps)) == fps_ ? RateChange::Applied
                                                                                          : RateChange::NeedsReopen;
        }

        void VaapiBackend::close() {
            if (!api_)
                return;
            api_->av_packet_free(&packet_);
            api_->av_frame_free(&mapped_);
            api_->av_frame_free(&hardware_);
            api_->avcodec_free_context(&context_);
        }

        std::expected<void, EncoderFault> VaapiBackend::open(const EncoderSettings& settings) {
            close();
            if (!valid_encoder_settings(settings))
                return config_fault("Invalid VA-API encoder settings");
            if (settings.codec != VideoCodec::H264 || !id_.starts_with(kNodePrefix))
                return config_fault("Selected VA-API encoder is unavailable");
            if (!api_)
                api_ = load_ffmpeg_api();
            if (!api_)
                return config_fault("FFmpeg runtime libraries unavailable");
            const auto node = id_.substr(6);
            const int fps = static_cast<int>(std::lround(std::clamp(settings.fps, kMinEncoderFps, kMaxEncoderFps)));
            const auto* codec = api_->avcodec_find_encoder_by_name("h264_vaapi");
            if (!codec)
                return config_fault("FFmpeg has no VA-API H.264 encoder");
            // Keep the driver connection across rate changes to avoid repeated iHD initialization.
            if (!device_)
                device_ = detail::create_vaapi_device(*api_, node);
            if (!device_)
                return device_fault("Cannot open VA-API render device " + node);
            if (pool_) {
                const auto* frames = reinterpret_cast<const AVHWFramesContext*>(pool_->data);
                if (frames->width != settings.width || frames->height != settings.height)
                    api_->av_buffer_unref(&pool_);
            }
            if (!pool_) {
                pool_ = api_->av_hwframe_ctx_alloc(device_);
                if (!pool_)
                    return config_fault("Cannot allocate VA-API frame pool");
                auto* frames = reinterpret_cast<AVHWFramesContext*>(pool_->data);
                frames->format = AV_PIX_FMT_VAAPI;
                frames->sw_format = AV_PIX_FMT_NV12;
                frames->width = settings.width;
                frames->height = settings.height;
                frames->initial_pool_size = 4;
                if (api_->av_hwframe_ctx_init(pool_) < 0) {
                    api_->av_buffer_unref(&pool_);
                    return config_fault("VA-API NV12 surfaces are unavailable");
                }
            }
            context_ = api_->avcodec_alloc_context3(codec);
            if (!context_)
                return config_fault("Cannot allocate VA-API encoder");
            context_->width = settings.width;
            context_->height = settings.height;
            context_->time_base = {1, fps};
            context_->framerate = {fps, 1};
            context_->pix_fmt = AV_PIX_FMT_VAAPI;
            context_->bit_rate = settings.bitrate;
            context_->gop_size = fps * 10;
            context_->max_b_frames = 0;
#if defined(AV_PROFILE_H264_MAIN)
            context_->profile = settings.h264_main ? AV_PROFILE_H264_MAIN : AV_PROFILE_H264_CONSTRAINED_BASELINE;
#else
            context_->profile = settings.h264_main ? FF_PROFILE_H264_MAIN : FF_PROFILE_H264_CONSTRAINED_BASELINE;
#endif
            context_->color_primaries = static_cast<AVColorPrimaries>(settings.colour.primaries);
            context_->color_trc = static_cast<AVColorTransferCharacteristic>(settings.colour.transfer);
            context_->colorspace = static_cast<AVColorSpace>(settings.colour.matrix);
            context_->color_range = settings.colour.full_range ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
            context_->flags |= AV_CODEC_FLAG_LOW_DELAY;
            context_->hw_frames_ctx = api_->av_buffer_ref(pool_);
            api_->av_opt_set_int(context_->priv_data, "async_depth", 1, 0);
            if (api_->avcodec_open2(context_, codec, nullptr) < 0)
                return config_fault("VA-API does not support this H.264 configuration");
            mapped_ = api_->av_frame_alloc();
            hardware_ = api_->av_frame_alloc();
            packet_ = api_->av_packet_alloc();
            if (!mapped_ || !hardware_ || !packet_)
                return config_fault("Cannot allocate VA-API input/output");
            pts_ = 0;
            bitrate_ = settings.bitrate;
            fps_ = fps;
            return {};
        }

        std::expected<EncodedPacket, EncoderFault>
        VaapiBackend::encode(const FrameInput& input, uint32_t, bool key) {
            if (!input.i420 || !context_ || input.i420->width != context_->width ||
                input.i420->height != context_->height)
                return config_fault("VA-API input does not match the session");
            const auto& frame = *input.i420;
            api_->av_frame_unref(hardware_);
            api_->av_frame_unref(mapped_);
            if (const int status = api_->av_hwframe_get_buffer(pool_, hardware_, 0); status < 0)
                return ffmpeg_fault("VA-API frame upload failed", status);
            mapped_->format = AV_PIX_FMT_NV12;
            if (const int status = api_->av_hwframe_map(mapped_, hardware_, AV_HWFRAME_MAP_WRITE | AV_HWFRAME_MAP_OVERWRITE);
                status < 0)
                return ffmpeg_fault("VA-API frame mapping failed", status);
            if (!mapped_->data[0] || !mapped_->data[1]) {
                api_->av_frame_unref(mapped_);
                return config_fault("VA-API mapped surface has null planes");
            }
            const bool converted = i420_to_nv12(frame.y,
                                                frame.y_stride,
                                                frame.u,
                                                frame.u_stride,
                                                frame.v,
                                                frame.v_stride,
                                                mapped_->data[0],
                                                mapped_->linesize[0],
                                                mapped_->data[1],
                                                mapped_->linesize[1],
                                                frame.width,
                                                frame.height);
            api_->av_frame_unref(mapped_);
            if (!converted)
                return config_fault("NV12 conversion failed");
            hardware_->pts = pts_++;
            hardware_->pict_type = key ? AV_PICTURE_TYPE_I : AV_PICTURE_TYPE_NONE;
            if (const int status = api_->avcodec_send_frame(context_, hardware_); status < 0)
                return ffmpeg_fault("VA-API encoding failed", status);
            api_->av_packet_unref(packet_);
            if (const int status = api_->avcodec_receive_packet(context_, packet_); status < 0)
                return ffmpeg_fault("VA-API receive packet failed", status);
            if (packet_->size <= 0 || static_cast<size_t>(packet_->size) > kMaxBitstreamBytes || !packet_->data)
                return config_fault("VA-API did not produce a low-latency frame");
            const auto bytes = std::span(packet_->data, static_cast<size_t>(packet_->size));
            const bool idr = h264_has_idr(bytes);
            if (key && !idr)
                return config_fault("VA-API did not produce the requested IDR frame");
            return EncodedPacket{std::vector<uint8_t>(bytes.begin(), bytes.end()), idr};
        }
    } // namespace

    std::shared_ptr<EncoderBackend> create_platform_h264_backend(const std::string& id) {
        return create_vaapi_backend(id, nullptr);
    }

    std::shared_ptr<EncoderBackend> create_vaapi_backend(const std::string& id, std::shared_ptr<const FfmpegApi> api) {
        return std::make_shared<VaapiBackend>(id, std::move(api));
    }

    std::vector<VideoEncoderInfo> platform_h264_encoders() {
        std::vector<VideoEncoderInfo> result;
        auto api = load_ffmpeg_api();
        if (!api || !api->avcodec_find_encoder_by_name("h264_vaapi"))
            return result;
        std::error_code error;
        for (const auto& entry : std::filesystem::directory_iterator("/dev/dri", error)) {
            if (!entry.path().filename().string().starts_with("renderD"))
                continue;
            VaapiBackend backend("vaapi:" + entry.path().string(), api);
            if (backend.open({VideoCodec::H264, false, 128, 128, 1000000, 30, {}, false}))
                result.push_back({"vaapi:" + entry.path().string(), backend.name(), true, {}});
        }
        return result;
    }

} // namespace hwvideo

#else

namespace hwvideo {
    std::shared_ptr<EncoderBackend> create_platform_h264_backend(const std::string&) { return nullptr; }
    std::shared_ptr<EncoderBackend> create_vaapi_backend(const std::string&, std::shared_ptr<const FfmpegApi>) {
        return nullptr;
    }
    std::vector<VideoEncoderInfo> platform_h264_encoders() { return {}; }
} // namespace hwvideo

#endif
