#include "media/video/codecs/h264_bitstream.hpp"
#include "media/video/codecs/platform_h264.hpp"
#include "media/video/codecs/platform_h264_session.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/hwcontext.h>
#include <libavutil/opt.h>
}
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <utility>

namespace driscord::media::detail {
    namespace {
#define CODEC_FUNCTIONS(X)                                                                                             \
    X(avcodec_version)                                                                                                 \
    X(avcodec_find_encoder_by_name)                                                                                    \
    X(avcodec_alloc_context3)                                                                                          \
    X(avcodec_free_context)                                                                                            \
    X(avcodec_open2)                                                                                                   \
    X(avcodec_send_frame) X(avcodec_receive_packet) X(av_packet_alloc) X(av_packet_free) X(av_packet_unref)
#define UTIL_FUNCTIONS(X)                                                                                              \
    X(avutil_version)                                                                                                  \
    X(av_frame_alloc)                                                                                                  \
    X(av_frame_free)                                                                                                   \
    X(av_frame_unref)                                                                                                  \
    X(av_frame_get_buffer)                                                                                             \
    X(av_frame_make_writable)                                                                                          \
    X(av_buffer_ref)                                                                                                   \
    X(av_buffer_unref)                                                                                                 \
    X(av_hwdevice_ctx_create)                                                                                          \
    X(av_hwframe_ctx_alloc)                                                                                            \
    X(av_hwframe_ctx_init) X(av_hwframe_get_buffer) X(av_hwframe_transfer_data) X(av_opt_set_int) X(av_opt_set)
        struct Api {
            ~Api();
            void* codec = nullptr;
            void* util = nullptr;
#define DECLARE_FUNCTION(name) decltype(&::name) name = nullptr;
            CODEC_FUNCTIONS(DECLARE_FUNCTION)
            UTIL_FUNCTIONS(DECLARE_FUNCTION)
#undef DECLARE_FUNCTION
        };
        Api::~Api() {
            if (codec)
                dlclose(codec);
            if (util)
                dlclose(util);
        }
        std::shared_ptr<Api> load_api() {
            static std::mutex mutex;
            static std::weak_ptr<Api> cached;
            std::scoped_lock lock(mutex);
            if (auto api = cached.lock())
                return api;
            auto api = std::make_shared<Api>();
            // Qt's FFmpeg distribution resolves optional VAAPI/OpenSSL stubs
            // during library initialization, so eager relocation fails to load it.
            api->util = dlopen("libavutil.so.59", RTLD_LAZY | RTLD_LOCAL);
            api->codec = dlopen("libavcodec.so.61", RTLD_LAZY | RTLD_LOCAL);
            if (!api->codec || !api->util)
                return nullptr;
#define LOAD_CODEC(name)                                                                                               \
    api->name = reinterpret_cast<decltype(api->name)>(dlsym(api->codec, #name));                                       \
    if (!api->name)                                                                                                    \
        return nullptr;
#define LOAD_UTIL(name)                                                                                                \
    api->name = reinterpret_cast<decltype(api->name)>(dlsym(api->util, #name));                                        \
    if (!api->name)                                                                                                    \
        return nullptr;
            CODEC_FUNCTIONS(LOAD_CODEC)
            UTIL_FUNCTIONS(LOAD_UTIL)
#undef LOAD_CODEC
#undef LOAD_UTIL
            if ((api->avcodec_version() >> 16) != LIBAVCODEC_VERSION_MAJOR ||
                (api->avutil_version() >> 16) != LIBAVUTIL_VERSION_MAJOR)
                return nullptr;
            cached = api;
            return api;
        }
#undef CODEC_FUNCTIONS
#undef UTIL_FUNCTIONS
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
        class VaapiSession final : public PlatformH264Session {
        public:
            VaapiSession(std::shared_ptr<Api> api, std::string node);
            ~VaapiSession() override;
            std::expected<void, std::string> open(const H264Settings& settings) override;
            std::expected<H264Output, std::string> encode(const webrtc::I420BufferInterface& frame, bool key) override;
            void close() override;
            std::string name() const override;

        private:
            const std::shared_ptr<Api> api_;
            const std::string node_;
            AVBufferRef* device_ = nullptr;
            AVBufferRef* pool_ = nullptr;
            AVCodecContext* context_ = nullptr;
            AVFrame* input_ = nullptr;
            AVFrame* hardware_ = nullptr;
            AVPacket* packet_ = nullptr;
            int64_t pts_ = 0;
        };
        VaapiSession::VaapiSession(std::shared_ptr<Api> api, std::string node)
            : api_(std::move(api))
            , node_(std::move(node)) {}
        VaapiSession::~VaapiSession() { close(); }
        std::string VaapiSession::name() const { return gpu_name(node_); }
        void VaapiSession::close() {
            api_->av_packet_free(&packet_);
            api_->av_frame_free(&input_);
            api_->av_frame_free(&hardware_);
            api_->avcodec_free_context(&context_);
            api_->av_buffer_unref(&pool_);
            api_->av_buffer_unref(&device_);
        }
        std::expected<void, std::string> VaapiSession::open(const H264Settings& settings) {
            close();
            const auto* codec = api_->avcodec_find_encoder_by_name("h264_vaapi");
            if (!codec)
                return std::unexpected("FFmpeg has no VA-API H.264 encoder");
            if (api_->av_hwdevice_ctx_create(&device_, AV_HWDEVICE_TYPE_VAAPI, node_.c_str(), nullptr, 0) < 0)
                return std::unexpected("Cannot open VA-API render device " + node_);
            pool_ = api_->av_hwframe_ctx_alloc(device_);
            if (!pool_)
                return std::unexpected("Cannot allocate VA-API frame pool");
            auto* frames = reinterpret_cast<AVHWFramesContext*>(pool_->data);
            frames->format = AV_PIX_FMT_VAAPI;
            frames->sw_format = AV_PIX_FMT_NV12;
            frames->width = settings.width;
            frames->height = settings.height;
            frames->initial_pool_size = 4;
            if (api_->av_hwframe_ctx_init(pool_) < 0)
                return std::unexpected("VA-API NV12 surfaces are unavailable");
            context_ = api_->avcodec_alloc_context3(codec);
            if (!context_)
                return std::unexpected("Cannot allocate VA-API encoder");
            context_->width = settings.width;
            context_->height = settings.height;
            context_->time_base = {1, static_cast<int>(settings.fps)};
            context_->framerate = {static_cast<int>(settings.fps), 1};
            context_->pix_fmt = AV_PIX_FMT_VAAPI;
            context_->bit_rate = settings.bitrate;
            context_->gop_size = static_cast<int>(settings.fps * 10);
            context_->max_b_frames = 0;
            context_->profile = settings.main_profile ? FF_PROFILE_H264_MAIN : FF_PROFILE_H264_CONSTRAINED_BASELINE;
            context_->flags |= AV_CODEC_FLAG_LOW_DELAY;
            context_->hw_frames_ctx = api_->av_buffer_ref(pool_);
            api_->av_opt_set_int(context_->priv_data, "async_depth", 1, 0);
            if (api_->avcodec_open2(context_, codec, nullptr) < 0)
                return std::unexpected("VA-API does not support this H.264 configuration");
            input_ = api_->av_frame_alloc();
            hardware_ = api_->av_frame_alloc();
            packet_ = api_->av_packet_alloc();
            if (!input_ || !hardware_ || !packet_)
                return std::unexpected("Cannot allocate VA-API input/output");
            input_->format = AV_PIX_FMT_NV12;
            input_->width = settings.width;
            input_->height = settings.height;
            if (api_->av_frame_get_buffer(input_, 32) < 0)
                return std::unexpected("Cannot allocate NV12 input");
            pts_ = 0;
            return {};
        }
        std::expected<H264Output, std::string> VaapiSession::encode(const webrtc::I420BufferInterface& frame,
                                                                    bool key) {
            if (api_->av_frame_make_writable(input_) < 0)
                return std::unexpected("NV12 input is unavailable");
            for (int y = 0; y < frame.height(); ++y)
                std::memcpy(input_->data[0] + y * input_->linesize[0],
                            frame.DataY() + y * frame.StrideY(),
                            frame.width());
            for (int y = 0; y < frame.ChromaHeight(); ++y) {
                auto* uv = input_->data[1] + y * input_->linesize[1];
                const auto* u = frame.DataU() + y * frame.StrideU();
                const auto* v = frame.DataV() + y * frame.StrideV();
                for (int x = 0; x < frame.ChromaWidth(); ++x) {
                    uv[x * 2] = u[x];
                    uv[x * 2 + 1] = v[x];
                }
            }
            api_->av_frame_unref(hardware_);
            if (api_->av_hwframe_get_buffer(pool_, hardware_, 0) < 0 ||
                api_->av_hwframe_transfer_data(hardware_, input_, 0) < 0)
                return std::unexpected("VA-API frame upload failed");
            hardware_->pts = pts_++;
            hardware_->pict_type = key ? AV_PICTURE_TYPE_I : AV_PICTURE_TYPE_NONE;
            if (api_->avcodec_send_frame(context_, hardware_) < 0)
                return std::unexpected("VA-API encoding failed");
            api_->av_packet_unref(packet_);
            if (api_->avcodec_receive_packet(context_, packet_) < 0 || !packet_->size)
                return std::unexpected("VA-API did not produce a low-latency frame");
            const auto bytes = std::span(packet_->data, static_cast<size_t>(packet_->size));
            const bool idr = h264_has_idr(bytes);
            if (key && !idr)
                return std::unexpected("VA-API did not produce the requested IDR frame");
            return H264Output{webrtc::EncodedImageBuffer::Create(bytes.data(), bytes.size()), idr};
        }
    } // namespace
    std::shared_ptr<PlatformH264Session> create_platform_h264_session(const std::string& id) {
        if (!id.starts_with("vaapi:/dev/dri/renderD"))
            return nullptr;
        auto api = load_api();
        return api ? std::make_shared<VaapiSession>(std::move(api), id.substr(6)) : nullptr;
    }
    std::vector<VideoEncoderInfo> platform_h264_encoders() {
        std::vector<VideoEncoderInfo> result;
        auto api = load_api();
        if (!api || !api->avcodec_find_encoder_by_name("h264_vaapi"))
            return result;
        std::error_code error;
        for (const auto& entry : std::filesystem::directory_iterator("/dev/dri", error)) {
            if (!entry.path().filename().string().starts_with("renderD"))
                continue;
            auto session = std::make_shared<VaapiSession>(api, entry.path().string());
            if (session->open({128, 128, 1000000, 30, false}))
                result.push_back({"vaapi:" + entry.path().string(), session->name()});
        }
        return result;
    }
} // namespace driscord::media::detail
