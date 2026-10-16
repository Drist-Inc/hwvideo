#include "media/video/codecs/ffmpeg_api.hpp"
#include "media/video/codecs/h264_bitstream.hpp"
#include "media/video/codecs/platform_h264.hpp"

#include "third_party/libyuv/include/libyuv/convert.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <utility>

namespace driscord::media::detail {
    namespace {
        std::string gpu_name(const std::string& node) {
            const auto base =
                std::filesystem::path("/sys/class/drm") / std::filesystem::path(node).filename() / "device";
            std::string vendor, device;
            std::ifstream(base / "vendor") >> vendor;
            std::ifstream(base / "device") >> device;
            std::string name = vendor == "0x8086"   ? "Intel GPU"
                               : vendor == "0x1002" ? "AMD GPU"
                               : vendor == "0x10de" ? "NVIDIA GPU"
                                                    : "GPU";
            for (const auto* path : {"/usr/share/hwdata/pci.ids", "/usr/share/misc/pci.ids"}) {
                std::ifstream ids(path);
                if (!ids || vendor.size() < 6 || device.size() < 6)
                    continue;
                bool in_vendor = false;
                for (std::string line; std::getline(ids, line);) {
                    if (line.empty() || line.front() == '#')
                        continue;
                    if (line.front() != '\t')
                        in_vendor = line.starts_with(vendor.substr(2) + " ");
                    else if (in_vendor && line.starts_with("\t" + device.substr(2) + "  ")) {
                        name = line.substr(7);
                        break;
                    }
                }
            }
            return name + " / VA-API H.264 (" + std::filesystem::path(node).filename().string() + ")";
        }
        std::unexpected<EncoderFault> fault(std::string message) {
            return std::unexpected(EncoderFault{std::move(message), true});
        }

        class VaapiBackend final : public EncoderBackend {
        public:
            explicit VaapiBackend(std::string id);
            ~VaapiBackend() override;
            bool native_input(const webrtc::VideoFrameBuffer& buffer) const override;
            bool deliver_later(EncodedOutput output) override;
            std::expected<void, EncoderFault> open(const EncoderSettings& settings) override;
            std::expected<EncodedFrame, EncoderFault>
            encode(const webrtc::VideoFrameBuffer& buffer, uint32_t rtp_timestamp, bool key) override;
            std::expected<RateChange, EncoderFault> set_rates(uint32_t bitrate, double fps) override;
            void close() override;
            std::string name() const override;
            bool trusted_rate_control() const override;

        private:
            const std::string id_;
            const std::string name_;
            std::shared_ptr<const FfmpegApi> api_;
            uint32_t bitrate_ = 0;
            long fps_ = 0;
            AVBufferRef* device_ = nullptr;
            AVBufferRef* pool_ = nullptr;
            AVCodecContext* context_ = nullptr;
            AVFrame* mapped_ = nullptr;
            AVFrame* hardware_ = nullptr;
            AVPacket* packet_ = nullptr;
            int64_t pts_ = 0;
        };
        constexpr std::string_view kNodePrefix = "vaapi:/dev/dri/renderD";

        VaapiBackend::VaapiBackend(std::string id)
            : id_(std::move(id))
            , name_(id_.starts_with(kNodePrefix) ? gpu_name(id_.substr(6)) : id_) {}
        VaapiBackend::~VaapiBackend() { close(); }
        bool VaapiBackend::deliver_later(EncodedOutput) { return false; }

        bool VaapiBackend::native_input(const webrtc::VideoFrameBuffer&) const { return false; }
        std::string VaapiBackend::name() const { return name_; }
        bool VaapiBackend::trusted_rate_control() const { return true; }
        std::expected<RateChange, EncoderFault> VaapiBackend::set_rates(uint32_t bitrate, double fps) {
            // libavcodec fixes the VA-API rate control when the encoder opens.
            return bitrate == bitrate_ && std::lround(fps) == fps_ ? RateChange::Applied : RateChange::NeedsReopen;
        }
        void VaapiBackend::close() {
            if (!api_)
                return;
            api_->av_packet_free(&packet_);
            api_->av_frame_free(&mapped_);
            api_->av_frame_free(&hardware_);
            api_->avcodec_free_context(&context_);
            api_->av_buffer_unref(&pool_);
            api_->av_buffer_unref(&device_);
        }
        std::expected<void, EncoderFault> VaapiBackend::open(const EncoderSettings& settings) {
            close();
            if (settings.codec != VideoCodec::H264 || !id_.starts_with(kNodePrefix))
                return fault("Selected encoder is unavailable");
            if (!api_)
                api_ = load_ffmpeg_api();
            if (!api_)
                return fault("Selected encoder is unavailable");
            const auto node = id_.substr(6);
            const auto fps = static_cast<int>(std::lround(settings.fps));
            const auto* codec = api_->avcodec_find_encoder_by_name("h264_vaapi");
            if (!codec)
                return fault("FFmpeg has no VA-API H.264 encoder");
            if (api_->av_hwdevice_ctx_create(&device_, AV_HWDEVICE_TYPE_VAAPI, node.c_str(), nullptr, 0) < 0)
                return fault("Cannot open VA-API render device " + node);
            pool_ = api_->av_hwframe_ctx_alloc(device_);
            if (!pool_)
                return fault("Cannot allocate VA-API frame pool");
            auto* frames = reinterpret_cast<AVHWFramesContext*>(pool_->data);
            frames->format = AV_PIX_FMT_VAAPI;
            frames->sw_format = AV_PIX_FMT_NV12;
            frames->width = settings.width;
            frames->height = settings.height;
            frames->initial_pool_size = 4;
            if (api_->av_hwframe_ctx_init(pool_) < 0)
                return fault("VA-API NV12 surfaces are unavailable");
            context_ = api_->avcodec_alloc_context3(codec);
            if (!context_)
                return fault("Cannot allocate VA-API encoder");
            context_->width = settings.width;
            context_->height = settings.height;
            context_->time_base = {1, fps};
            context_->framerate = {fps, 1};
            context_->pix_fmt = AV_PIX_FMT_VAAPI;
            context_->bit_rate = settings.bitrate;
            context_->gop_size = fps * 10;
            context_->max_b_frames = 0;
            context_->profile = settings.h264_main ? FF_PROFILE_H264_MAIN : FF_PROFILE_H264_CONSTRAINED_BASELINE;
            context_->flags |= AV_CODEC_FLAG_LOW_DELAY;
            context_->hw_frames_ctx = api_->av_buffer_ref(pool_);
            api_->av_opt_set_int(context_->priv_data, "async_depth", 1, 0);
            if (api_->avcodec_open2(context_, codec, nullptr) < 0)
                return fault("VA-API does not support this H.264 configuration");
            mapped_ = api_->av_frame_alloc();
            hardware_ = api_->av_frame_alloc();
            packet_ = api_->av_packet_alloc();
            if (!mapped_ || !hardware_ || !packet_)
                return fault("Cannot allocate VA-API input/output");
            pts_ = 0;
            bitrate_ = settings.bitrate;
            fps_ = fps;
            return {};
        }
        std::expected<EncodedFrame, EncoderFault>
        VaapiBackend::encode(const webrtc::VideoFrameBuffer& buffer, uint32_t, bool key) {
            const auto* frame = buffer.GetI420();
            if (!frame || !context_ || frame->width() != context_->width || frame->height() != context_->height)
                return fault("VA-API input does not match the session");
            api_->av_frame_unref(hardware_);
            api_->av_frame_unref(mapped_);
            if (api_->av_hwframe_get_buffer(pool_, hardware_, 0) < 0)
                return fault("VA-API frame upload failed");
            mapped_->format = AV_PIX_FMT_NV12;
            if (api_->av_hwframe_map(mapped_, hardware_, AV_HWFRAME_MAP_WRITE | AV_HWFRAME_MAP_OVERWRITE) < 0)
                return fault("VA-API frame mapping failed");
            const int converted = libyuv::I420ToNV12(frame->DataY(),
                                                     frame->StrideY(),
                                                     frame->DataU(),
                                                     frame->StrideU(),
                                                     frame->DataV(),
                                                     frame->StrideV(),
                                                     mapped_->data[0],
                                                     mapped_->linesize[0],
                                                     mapped_->data[1],
                                                     mapped_->linesize[1],
                                                     frame->width(),
                                                     frame->height());
            api_->av_frame_unref(mapped_);
            if (converted)
                return fault("NV12 conversion failed");
            hardware_->pts = pts_++;
            hardware_->pict_type = key ? AV_PICTURE_TYPE_I : AV_PICTURE_TYPE_NONE;
            if (api_->avcodec_send_frame(context_, hardware_) < 0)
                return fault("VA-API encoding failed");
            api_->av_packet_unref(packet_);
            if (api_->avcodec_receive_packet(context_, packet_) < 0 || !packet_->size)
                return fault("VA-API did not produce a low-latency frame");
            const auto bytes = std::span(packet_->data, static_cast<size_t>(packet_->size));
            const bool idr = h264_has_idr(bytes);
            if (key && !idr)
                return fault("VA-API did not produce the requested IDR frame");
            return EncodedFrame{webrtc::EncodedImageBuffer::Create(bytes.data(), bytes.size()), idr};
        }
    } // namespace
    std::shared_ptr<EncoderBackend> create_platform_h264_backend(const std::string& id) {
        return std::make_shared<VaapiBackend>(id);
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
            VaapiBackend backend("vaapi:" + entry.path().string());
            if (backend.open({VideoCodec::H264, false, 128, 128, 1000000, 30, {}, false}))
                result.push_back({"vaapi:" + entry.path().string(), backend.name()});
        }
        return result;
    }
} // namespace driscord::media::detail
