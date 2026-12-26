#include "hwvideo/backends.hpp"
#include "hwvideo/bitstream.hpp"
#include "hwvideo/ffmpeg_api.hpp"
#include "hwvideo/frame_geometry.hpp"
#include "hwvideo/pixel_convert.hpp"
#include "hwvideo/platform/linux_gpu.hpp"

#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG

#include <poll.h>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <filesystem>
#include <span>
#include <string_view>
#include <utility>

namespace hwvideo {
    namespace {
        std::unexpected<EncoderFault> ffmpeg_fault(const char* operation, int status) {
            const bool lost = status == AVERROR(EIO) || status == AVERROR(ENODEV) || status == AVERROR(ENXIO);
            auto msg = std::string(operation) + " (" + std::to_string(status) + ")";
            return std::unexpected(lost ? EncoderFault::device(std::move(msg)) : EncoderFault::config(std::move(msg)));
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
        constexpr uint32_t kDrmFormatNv12 = 0x3231564Eu; // DRM_FORMAT_NV12 ('N','V','1','2')

        bool is_vaapi_dmabuf_nv12(const FrameInput& frame) noexcept {
            if (!frame.native.valid() || frame.native.kind != NativeFrameKind::DmaBuf)
                return false;
            const auto* desc = static_cast<const DmaBufFrameDesc*>(frame.native.handle);
            return desc && desc->drm_format == kDrmFormatNv12 && desc->plane_count >= 1 && desc->plane_count <= 2 &&
                   desc->width == frame.width && desc->height == frame.height;
        }

        bool wait_acquire_sync(int sync_fd) noexcept {
            if (sync_fd < 0)
                return true;
            pollfd pfd{};
            pfd.fd = sync_fd;
            pfd.events = POLLIN;
            for (;;) {
                const int rc = ::poll(&pfd, 1, 100);
                if (rc > 0)
                    return (pfd.revents & POLLIN) != 0;
                if (rc == 0)
                    return false;
                if (errno != EINTR)
                    return false;
            }
        }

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

        bool VaapiBackend::native_input(const FrameInput& frame) const { return is_vaapi_dmabuf_nv12(frame); }

        std::string VaapiBackend::name() const { return name_; }

        bool VaapiBackend::trusted_rate_control() const { return true; }

        std::expected<RateChange, EncoderFault> VaapiBackend::set_rates(uint32_t bitrate, double fps) {
            // libavcodec fixes VA-API rate control when the encoder opens.
            return bitrate == bitrate_ && static_cast<int>(std::lround(clamp_encoder_fps(fps))) == fps_
                       ? RateChange::Applied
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
                return std::unexpected(EncoderFault::config("Invalid VA-API encoder settings"));
            if (settings.codec != VideoCodec::H264 || !id_.starts_with(kNodePrefix))
                return std::unexpected(EncoderFault::config("Selected VA-API encoder is unavailable"));
            if (!api_)
                api_ = load_ffmpeg_api();
            if (!api_)
                return std::unexpected(EncoderFault::config("FFmpeg runtime libraries unavailable"));
            const auto node = id_.substr(6);
            const int fps = static_cast<int>(std::lround(clamp_encoder_fps(settings.fps)));
            const auto* codec = api_->avcodec_find_encoder_by_name("h264_vaapi");
            if (!codec)
                return std::unexpected(EncoderFault::config("FFmpeg has no VA-API H.264 encoder"));
            // Keep the driver connection across rate changes to avoid repeated iHD initialization.
            if (!device_)
                device_ = detail::create_vaapi_device(*api_, node);
            if (!device_)
                return std::unexpected(EncoderFault::device("Cannot open VA-API render device " + node));
            if (pool_) {
                const auto* frames = reinterpret_cast<const AVHWFramesContext*>(pool_->data);
                if (frames->width != settings.width || frames->height != settings.height)
                    api_->av_buffer_unref(&pool_);
            }
            if (!pool_) {
                pool_ = api_->av_hwframe_ctx_alloc(device_);
                if (!pool_)
                    return std::unexpected(EncoderFault::config("Cannot allocate VA-API frame pool"));
                auto* frames = reinterpret_cast<AVHWFramesContext*>(pool_->data);
                frames->format = AV_PIX_FMT_VAAPI;
                frames->sw_format = AV_PIX_FMT_NV12;
                frames->width = settings.width;
                frames->height = settings.height;
                frames->initial_pool_size = 4;
                if (api_->av_hwframe_ctx_init(pool_) < 0) {
                    api_->av_buffer_unref(&pool_);
                    return std::unexpected(EncoderFault::config("VA-API NV12 surfaces are unavailable"));
                }
            }
            context_ = api_->avcodec_alloc_context3(codec);
            if (!context_)
                return std::unexpected(EncoderFault::config("Cannot allocate VA-API encoder"));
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
                return std::unexpected(EncoderFault::config("VA-API does not support this H.264 configuration"));
            mapped_ = api_->av_frame_alloc();
            hardware_ = api_->av_frame_alloc();
            packet_ = api_->av_packet_alloc();
            if (!mapped_ || !hardware_ || !packet_)
                return std::unexpected(EncoderFault::config("Cannot allocate VA-API input/output"));
            pts_ = 0;
            bitrate_ = settings.bitrate;
            fps_ = fps;
            return {};
        }

        std::expected<EncodedPacket, EncoderFault>
        VaapiBackend::encode(const FrameInput& input, uint32_t, bool key) {
            if (!context_ || input.width != context_->width || input.height != context_->height)
                return std::unexpected(EncoderFault::config("VA-API input does not match the session"));
            api_->av_frame_unref(hardware_);
            api_->av_frame_unref(mapped_);

            if (is_vaapi_dmabuf_nv12(input)) {
                const auto* desc = static_cast<const DmaBufFrameDesc*>(input.native.handle);
                if (!wait_acquire_sync(desc->acquire_sync_fd))
                    return std::unexpected(EncoderFault::device("VA-API DMA-BUF acquire sync timed out"));
                AVDRMFrameDescriptor drm{};
                drm.nb_objects = desc->plane_count;
                for (uint8_t i = 0; i < desc->plane_count; ++i) {
                    drm.objects[i].fd = desc->planes[i].fd;
                    drm.objects[i].size = 0;
                    drm.objects[i].format_modifier = desc->modifier;
                }
                drm.nb_layers = 1;
                drm.layers[0].format = desc->drm_format;
                drm.layers[0].nb_planes = desc->plane_count;
                for (uint8_t i = 0; i < desc->plane_count; ++i) {
                    drm.layers[0].planes[i].object_index = i;
                    drm.layers[0].planes[i].offset = static_cast<ptrdiff_t>(desc->planes[i].offset);
                    drm.layers[0].planes[i].pitch = static_cast<ptrdiff_t>(desc->planes[i].stride);
                }
                mapped_->format = AV_PIX_FMT_DRM_PRIME;
                mapped_->width = desc->width;
                mapped_->height = desc->height;
                mapped_->data[0] = reinterpret_cast<uint8_t*>(&drm);
                hardware_->format = AV_PIX_FMT_VAAPI;
                hardware_->width = desc->width;
                hardware_->height = desc->height;
                hardware_->hw_frames_ctx = api_->av_buffer_ref(pool_);
                if (!hardware_->hw_frames_ctx)
                    return std::unexpected(EncoderFault::config("Cannot reference VA-API frame pool"));
                const int map_status = api_->av_hwframe_map(hardware_, mapped_, AV_HWFRAME_MAP_READ);
                mapped_->data[0] = nullptr;
                api_->av_frame_unref(mapped_);
                if (map_status < 0)
                    return ffmpeg_fault("VA-API zero-copy DMA-BUF map failed", map_status);
            } else {
                const bool has_nv12 = input.nv12 && input.nv12->width == context_->width &&
                                      input.nv12->height == context_->height;
                const bool has_bgra = input.bgra && input.bgra->width == context_->width &&
                                      input.bgra->height == context_->height;
                const bool has_i420 = input.i420 && input.i420->width == context_->width &&
                                      input.i420->height == context_->height;
                if (!has_nv12 && !has_bgra && !has_i420)
                    return std::unexpected(EncoderFault::config("VA-API input does not match the session"));
                if (const int status = api_->av_hwframe_get_buffer(pool_, hardware_, 0); status < 0)
                    return ffmpeg_fault("VA-API frame upload failed", status);
                mapped_->format = AV_PIX_FMT_NV12;
                if (const int status =
                        api_->av_hwframe_map(mapped_, hardware_, AV_HWFRAME_MAP_WRITE | AV_HWFRAME_MAP_OVERWRITE);
                    status < 0)
                    return ffmpeg_fault("VA-API frame mapping failed", status);
                if (!mapped_->data[0] || !mapped_->data[1]) {
                    api_->av_frame_unref(mapped_);
                    return std::unexpected(EncoderFault::config("VA-API mapped surface has null planes"));
                }
                bool converted = false;
                if (has_nv12) {
                    converted = nv12_copy(*input.nv12, mapped_->data[0], mapped_->linesize[0], mapped_->data[1],
                                          mapped_->linesize[1]);
                } else if (has_bgra) {
                    const auto& bgra = *input.bgra;
                    converted = rgb32_to_nv12(bgra.is_rgba ? PixelFormat::Rgba : PixelFormat::Bgra,
                                              color_matrix_from_encoder_colour(input.colour),
                                              bgra.data,
                                              bgra.stride,
                                              mapped_->data[0],
                                              mapped_->linesize[0],
                                              mapped_->data[1],
                                              mapped_->linesize[1],
                                              bgra.width,
                                              bgra.height);
                } else {
                    converted = i420_to_nv12(*input.i420, mapped_->data[0], mapped_->linesize[0], mapped_->data[1],
                                             mapped_->linesize[1]);
                }
                api_->av_frame_unref(mapped_);
                if (!converted)
                    return std::unexpected(EncoderFault::config("NV12 conversion failed"));
            }
            hardware_->pts = pts_++;
            hardware_->pict_type = key ? AV_PICTURE_TYPE_I : AV_PICTURE_TYPE_NONE;
            if (const int status = api_->avcodec_send_frame(context_, hardware_); status < 0)
                return ffmpeg_fault("VA-API encoding failed", status);
            api_->av_packet_unref(packet_);
            if (const int status = api_->avcodec_receive_packet(context_, packet_); status < 0)
                return ffmpeg_fault("VA-API receive packet failed", status);
            if (packet_->size <= 0 || static_cast<size_t>(packet_->size) > kMaxBitstreamBytes || !packet_->data)
                return std::unexpected(EncoderFault::config("VA-API did not produce a low-latency frame"));
            const auto bytes = std::span(packet_->data, static_cast<size_t>(packet_->size));
            const bool idr = h264_has_idr(bytes);
            if (key && !idr)
                return std::unexpected(EncoderFault::config("VA-API did not produce the requested IDR frame"));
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
