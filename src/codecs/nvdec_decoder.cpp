#include "media/video/codecs/nvdec_decoder.hpp"
#include "media/video/codecs/hardware_encoding.hpp"

#include "absl/strings/match.h"
#include "api/video/i420_buffer.h"
#include "libyuv/convert.h"
#include "modules/video_coding/include/video_error_codes.h"
#include "third_party/dav1d/libdav1d/include/dav1d/dav1d.h"
#include "utils/log.hpp"

#include <ffnvcodec/dynlink_cuda.h>
#include <ffnvcodec/dynlink_cuviddec.h>
#include <ffnvcodec/dynlink_nvcuvid.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include "media/video/gpu/d3d11_device_win.hpp"
#include <windows.h>
#elif defined(__linux__)
#include <dlfcn.h>
#endif

namespace driscord::media::detail {
    namespace {
        std::shared_ptr<void> open_library(const char* name) {
#if defined(_WIN32)
            return {LoadLibraryExA(name, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32), [](void* handle) {
                        if (handle)
                            FreeLibrary(static_cast<HMODULE>(handle));
                    }};
#elif defined(__linux__)
            return {dlopen(name, RTLD_NOW | RTLD_LOCAL), [](void* handle) {
                        if (handle)
                            dlclose(handle);
                    }};
#else
            (void) name;
            return {};
#endif
        }

        template<class T>
        T symbol(const std::shared_ptr<void>& library, const char* name) {
            if (!library)
                return nullptr;
#if defined(_WIN32)
            return std::bit_cast<T>(GetProcAddress(static_cast<HMODULE>(library.get()), name));
#elif defined(__linux__)
            return reinterpret_cast<T>(dlsym(library.get(), name));
#else
            (void) name;
            return nullptr;
#endif
        }

        struct NvdecApi {
            std::shared_ptr<void> cuda;
            std::shared_ptr<void> cuvid;
            tcuInit* init{};
            tcuDeviceGetCount* device_count{};
            tcuDeviceGet* device_get{};
            tcuDeviceGetLuid* device_luid{};
            tcuCtxCreate_v2* context_create{};
            tcuCtxPushCurrent_v2* context_push{};
            tcuCtxPopCurrent_v2* context_pop{};
            tcuCtxDestroy_v2* context_destroy{};
            tcuMemcpy2D_v2* copy{};
            tcuvidGetDecoderCaps* caps{};
            tcuvidCreateVideoParser* parser_create{};
            tcuvidParseVideoData* parse{};
            tcuvidDestroyVideoParser* parser_destroy{};
            tcuvidCreateDecoder* decoder_create{};
            tcuvidDestroyDecoder* decoder_destroy{};
            tcuvidDecodePicture* decode{};
            tcuvidMapVideoFrame64* map{};
            tcuvidUnmapVideoFrame64* unmap{};
        };

        std::shared_ptr<NvdecApi> load_api() {
            auto api = std::make_shared<NvdecApi>();
#if defined(_WIN32)
            api->cuda = open_library("nvcuda.dll");
            api->cuvid = open_library("nvcuvid.dll");
#else
            api->cuda = open_library("libcuda.so.1");
            api->cuvid = open_library("libnvcuvid.so.1");
#endif
            api->init = symbol<tcuInit*>(api->cuda, "cuInit");
            api->device_count = symbol<tcuDeviceGetCount*>(api->cuda, "cuDeviceGetCount");
            api->device_get = symbol<tcuDeviceGet*>(api->cuda, "cuDeviceGet");
            api->device_luid = symbol<tcuDeviceGetLuid*>(api->cuda, "cuDeviceGetLuid");
            api->context_create = symbol<tcuCtxCreate_v2*>(api->cuda, "cuCtxCreate_v2");
            api->context_push = symbol<tcuCtxPushCurrent_v2*>(api->cuda, "cuCtxPushCurrent_v2");
            api->context_pop = symbol<tcuCtxPopCurrent_v2*>(api->cuda, "cuCtxPopCurrent_v2");
            api->context_destroy = symbol<tcuCtxDestroy_v2*>(api->cuda, "cuCtxDestroy_v2");
            api->copy = symbol<tcuMemcpy2D_v2*>(api->cuda, "cuMemcpy2D_v2");
            api->caps = symbol<tcuvidGetDecoderCaps*>(api->cuvid, "cuvidGetDecoderCaps");
            api->parser_create = symbol<tcuvidCreateVideoParser*>(api->cuvid, "cuvidCreateVideoParser");
            api->parse = symbol<tcuvidParseVideoData*>(api->cuvid, "cuvidParseVideoData");
            api->parser_destroy = symbol<tcuvidDestroyVideoParser*>(api->cuvid, "cuvidDestroyVideoParser");
            api->decoder_create = symbol<tcuvidCreateDecoder*>(api->cuvid, "cuvidCreateDecoder");
            api->decoder_destroy = symbol<tcuvidDestroyDecoder*>(api->cuvid, "cuvidDestroyDecoder");
            api->decode = symbol<tcuvidDecodePicture*>(api->cuvid, "cuvidDecodePicture");
            api->map = symbol<tcuvidMapVideoFrame64*>(api->cuvid, "cuvidMapVideoFrame64");
            api->unmap = symbol<tcuvidUnmapVideoFrame64*>(api->cuvid, "cuvidUnmapVideoFrame64");
            if (!api->init || !api->device_count || !api->device_get || !api->context_create || !api->context_push ||
                !api->context_pop || !api->context_destroy || !api->copy || !api->caps || !api->parser_create ||
                !api->parse || !api->parser_destroy || !api->decoder_create || !api->decoder_destroy || !api->decode ||
                !api->map || !api->unmap || api->init(0) != CUDA_SUCCESS)
                return nullptr;
            return api;
        }

        std::optional<cudaVideoCodec> codec_for(const webrtc::SdpVideoFormat& format) {
            if (absl::EqualsIgnoreCase(format.name, "H264"))
                return cudaVideoCodec_H264;
            if (absl::EqualsIgnoreCase(format.name, "AV1")) {
                const auto profile = format.parameters.find("profile");
                if (profile == format.parameters.end() || profile->second == "0")
                    return cudaVideoCodec_AV1;
            }
            return std::nullopt;
        }

        std::optional<CUdevice> selected_device(const NvdecApi& api, const HardwareDevice& hardware) {
            if (hardware.backend != HardwareBackend::Nvenc)
                return std::nullopt;
#if defined(_WIN32)
            if (!hardware.d3d || hardware.d3d->vendor != kNvidiaVendor || !api.device_luid)
                return std::nullopt;
            int count{};
            if (api.device_count(&count) != CUDA_SUCCESS)
                return std::nullopt;
            for (int ordinal = 0; ordinal < count; ++ordinal) {
                CUdevice device{};
                char luid[sizeof(LUID)]{};
                unsigned int node_mask{};
                if (api.device_get(&device, ordinal) == CUDA_SUCCESS &&
                    api.device_luid(luid, &node_mask, device) == CUDA_SUCCESS &&
                    std::memcmp(luid, &hardware.d3d->luid, sizeof(LUID)) == 0)
                    return device;
            }
            return std::nullopt;
#else
            CUdevice device{};
            return api.device_get(&device, hardware.device.ordinal) == CUDA_SUCCESS ? std::optional(device)
                                                                                    : std::nullopt;
#endif
        }

        class CurrentContext final {
        public:
            CurrentContext(const NvdecApi& api, CUcontext context)
                : api_(api)
                , current_(api.context_push(context) == CUDA_SUCCESS) {}
            ~CurrentContext() {
                if (current_) {
                    CUcontext previous{};
                    api_.context_pop(&previous);
                }
            }
            explicit operator bool() const { return current_; }

        private:
            const NvdecApi& api_;
            bool current_;
        };

        CUVIDDECODECAPS decoder_caps(const NvdecApi& api, cudaVideoCodec codec) {
            CUVIDDECODECAPS caps{};
            caps.eCodecType = codec;
            caps.eChromaFormat = cudaVideoChromaFormat_420;
            if (api.caps(&caps) != CUDA_SUCCESS)
                return {};
            return caps;
        }

        bool supports(const CUVIDDECODECAPS& caps, int width = 0, int height = 0) {
            if (!caps.bIsSupported || !(caps.nOutputFormatMask & (1u << cudaVideoSurfaceFormat_NV12)))
                return false;
            if (width == 0 && height == 0)
                return true;
            return width >= caps.nMinWidth && height >= caps.nMinHeight &&
                   static_cast<unsigned>(width) <= caps.nMaxWidth && static_cast<unsigned>(height) <= caps.nMaxHeight &&
                   static_cast<uint64_t>((width + 15) / 16) * ((height + 15) / 16) <= caps.nMaxMBCount;
        }

        webrtc::ColorSpace colour_from_codes(uint8_t primaries, uint8_t transfer, uint8_t matrix, bool full_range) {
            webrtc::ColorSpace colour;
            colour.set_primaries_from_uint8(primaries);
            colour.set_transfer_from_uint8(transfer);
            colour.set_matrix_from_uint8(matrix);
            colour.set_range_from_uint8(static_cast<uint8_t>(full_range ? webrtc::ColorSpace::RangeID::kFull
                                                                        : webrtc::ColorSpace::RangeID::kLimited));
            return colour;
        }

        std::optional<webrtc::ColorSpace> av1_sequence_colour(const webrtc::EncodedImage& image) {
            Dav1dSequenceHeader header{};
            if (dav1d_parse_sequence_header(&header, image.data(), image.size()) != 0)
                return std::nullopt;
            return colour_from_codes(static_cast<uint8_t>(header.pri),
                                     static_cast<uint8_t>(header.trc),
                                     static_cast<uint8_t>(header.mtrx),
                                     header.color_range != 0);
        }

        class NvdecDecoder final : public webrtc::VideoDecoder {
        public:
            NvdecDecoder(std::shared_ptr<NvdecApi> api, CUdevice device, cudaVideoCodec codec)
                : api_(std::move(api))
                , device_(device)
                , codec_(codec) {}
            ~NvdecDecoder() override { Release(); }
            bool Configure(const Settings& settings) override;
            int32_t Decode(const webrtc::EncodedImage& image, int64_t render_time_ms) override;
            int32_t RegisterDecodeCompleteCallback(webrtc::DecodedImageCallback* callback) override {
                callback_ = callback;
                return WEBRTC_VIDEO_CODEC_OK;
            }
            int32_t Release() override;
            DecoderInfo GetDecoderInfo() const override { return {"NVDEC", true}; }
            const char* ImplementationName() const override { return "NVDEC"; }

        private:
            struct Metadata {
                uint32_t rtp_timestamp;
                int64_t ntp_time_ms;
                std::optional<webrtc::ColorSpace> colour;
            };
            enum class State
            {
                Unconfigured,
                AwaitingKeyframe,
                Decoding,
                Failed
            };
            static int CUDAAPI on_sequence(void* self, CUVIDEOFORMAT* format) {
                auto& decoder = *static_cast<NvdecDecoder*>(self);
                return decoder.guarded([&] { return decoder.sequence(*format); });
            }
            static int CUDAAPI on_picture(void* self, CUVIDPICPARAMS* picture) {
                auto& decoder = *static_cast<NvdecDecoder*>(self);
                return decoder.guarded([&] { return decoder.picture(*picture); });
            }
            static int CUDAAPI on_display(void* self, CUVIDPARSERDISPINFO* display) {
                auto& decoder = *static_cast<NvdecDecoder*>(self);
                return decoder.guarded([&] { return decoder.display(display); });
            }
            int sequence(CUVIDEOFORMAT& format);
            int picture(CUVIDPICPARAMS& picture);
            int display(const CUVIDPARSERDISPINFO* display);
            int failed(const char* operation, std::optional<CUresult> status = std::nullopt) {
                if (state_ != State::Failed) {
                    if (status)
                        LOG_WARNING() << "NVDEC " << operation << " failed: " << static_cast<int>(*status)
                                      << "; using software decoding";
                    else
                        LOG_WARNING() << "NVDEC " << operation << " failed; using software decoding";
                }
                state_ = State::Failed;
                return 0;
            }
            template<class Callback>
            int guarded(Callback&& callback) {
                try {
                    return callback();
                } catch (...) {
                    return failed("frame allocation");
                }
            }
            std::shared_ptr<NvdecApi> api_;
            const CUdevice device_;
            const cudaVideoCodec codec_;
            CUcontext context_{};
            CUvideoparser parser_{};
            CUvideodecoder decoder_{};
            webrtc::DecodedImageCallback* callback_{};
            webrtc::ColorSpace colour_;
            std::optional<webrtc::ColorSpace> av1_colour_;
            CUVIDEOFORMAT format_{};
            int width_{};
            int height_{};
            unsigned int surfaces_ = 1;
            int64_t next_timestamp_{};
            State state_ = State::Unconfigured;
            std::map<CUvideotimestamp, Metadata> pending_;
            std::vector<webrtc::VideoFrame> ready_;
            std::vector<uint8_t> nv12_;
        };

        bool NvdecDecoder::Configure(const Settings& settings) {
            Release();
            const auto expected = codec_ == cudaVideoCodec_AV1 ? webrtc::kVideoCodecAV1 : webrtc::kVideoCodecH264;
            if (settings.codec_type() != expected && settings.codec_type() != webrtc::kVideoCodecGeneric)
                return false;
            if (api_->context_create(&context_, CU_CTX_SCHED_BLOCKING_SYNC, device_) != CUDA_SUCCESS)
                return false;
            CUcontext detached{};
            if (api_->context_pop(&detached) != CUDA_SUCCESS) {
                Release();
                return false;
            }
            bool configured = false;
            {
                CurrentContext current(*api_, context_);
                if (current && supports(decoder_caps(*api_, codec_))) {
                    CUVIDPARSERPARAMS parser{};
                    parser.CodecType = codec_;
                    parser.ulMaxNumDecodeSurfaces = 1;
                    parser.ulClockRate = 1'000'000;
                    parser.pUserData = this;
                    parser.pfnSequenceCallback = on_sequence;
                    parser.pfnDecodePicture = on_picture;
                    parser.pfnDisplayPicture = on_display;
                    configured = api_->parser_create(&parser_, &parser) == CUDA_SUCCESS;
                }
            }
            if (!configured)
                Release();
            else
                state_ = State::AwaitingKeyframe;
            return configured;
        }

        int32_t NvdecDecoder::Release() {
            if (context_) {
                {
                    CurrentContext current(*api_, context_);
                    if (current) {
                        if (parser_)
                            api_->parser_destroy(std::exchange(parser_, nullptr));
                        if (decoder_)
                            api_->decoder_destroy(std::exchange(decoder_, nullptr));
                    } else {
                        LOG_WARNING() << "NVDEC could not activate CUDA context during release";
                    }
                }
                api_->context_destroy(std::exchange(context_, nullptr));
            }
            parser_ = nullptr;
            decoder_ = nullptr;
            pending_.clear();
            ready_.clear();
            nv12_.clear();
            av1_colour_.reset();
            format_ = {};
            width_ = 0;
            height_ = 0;
            surfaces_ = 1;
            state_ = State::Unconfigured;
            return WEBRTC_VIDEO_CODEC_OK;
        }

        int NvdecDecoder::sequence(CUVIDEOFORMAT& format) {
            if (format.codec != codec_ || format.chroma_format != cudaVideoChromaFormat_420 ||
                format.bit_depth_luma_minus8 || format.bit_depth_chroma_minus8 || !format.progressive_sequence ||
                !supports(decoder_caps(*api_, codec_),
                          static_cast<int>(format.coded_width),
                          static_cast<int>(format.coded_height)))
                return failed("unsupported sequence");
            width_ = format.display_area.right - format.display_area.left;
            height_ = format.display_area.bottom - format.display_area.top;
            if (width_ <= 0 || height_ <= 0 || width_ % 2 || height_ % 2 || format.display_area.left < 0 ||
                format.display_area.top < 0 || static_cast<unsigned>(format.display_area.right) > format.coded_width ||
                static_cast<unsigned>(format.display_area.bottom) > format.coded_height)
                return failed("unsupported display area");
            const auto& signal = format.video_signal_description;
            colour_ = colour_from_codes(signal.color_primaries,
                                        signal.transfer_characteristics,
                                        signal.matrix_coefficients,
                                        signal.video_full_range_flag != 0);
            const auto surfaces = std::max(2u, static_cast<unsigned>(format.min_num_decode_surfaces));
            if (decoder_ && format_.coded_width == format.coded_width && format_.coded_height == format.coded_height &&
                format_.display_area.left == format.display_area.left &&
                format_.display_area.top == format.display_area.top &&
                format_.display_area.right == format.display_area.right &&
                format_.display_area.bottom == format.display_area.bottom && surfaces_ == surfaces)
                return static_cast<int>(surfaces_);
            if (decoder_)
                api_->decoder_destroy(std::exchange(decoder_, nullptr));
            surfaces_ = surfaces;
            CUVIDDECODECREATEINFO decoder{};
            decoder.CodecType = codec_;
            decoder.ChromaFormat = cudaVideoChromaFormat_420;
            decoder.ulWidth = format.coded_width;
            decoder.ulHeight = format.coded_height;
            decoder.ulMaxWidth = format.coded_width;
            decoder.ulMaxHeight = format.coded_height;
            decoder.ulNumDecodeSurfaces = surfaces_;
            decoder.ulCreationFlags = cudaVideoCreate_PreferCUVID;
            decoder.OutputFormat = cudaVideoSurfaceFormat_NV12;
            decoder.DeinterlaceMode = cudaVideoDeinterlaceMode_Weave;
            decoder.ulTargetWidth = width_;
            decoder.ulTargetHeight = height_;
            decoder.ulNumOutputSurfaces = 1;
            decoder.display_area.left = static_cast<short>(format.display_area.left);
            decoder.display_area.top = static_cast<short>(format.display_area.top);
            decoder.display_area.right = static_cast<short>(format.display_area.right);
            decoder.display_area.bottom = static_cast<short>(format.display_area.bottom);
            const auto status = api_->decoder_create(&decoder_, &decoder);
            if (status != CUDA_SUCCESS)
                return failed("decoder creation", status);
            format_ = format;
            nv12_.resize(static_cast<size_t>(width_) * height_ * 3 / 2);
            return static_cast<int>(surfaces_);
        }

        int NvdecDecoder::picture(CUVIDPICPARAMS& picture) {
            if (!decoder_)
                return failed("missing sequence");
            const auto status = api_->decode(decoder_, &picture);
            return status == CUDA_SUCCESS ? 1 : failed("picture decoding", status);
        }

        int NvdecDecoder::display(const CUVIDPARSERDISPINFO* display) {
            if (!display)
                return 1;
            const auto metadata = pending_.find(display->timestamp);
            if (!decoder_ || metadata == pending_.end())
                return failed("missing frame timestamp");
            CUVIDPROCPARAMS process{};
            process.progressive_frame = display->progressive_frame;
            process.top_field_first = display->top_field_first;
            process.unpaired_field = display->repeat_first_field < 0;
            unsigned long long device_pixels{};
            unsigned int pitch{};
            auto status = api_->map(decoder_, display->picture_index, &device_pixels, &pitch, &process);
            if (status != CUDA_SUCCESS)
                return failed("frame mapping", status);
            CUDA_MEMCPY2D copy{};
            copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
            copy.srcDevice = static_cast<CUdeviceptr>(device_pixels);
            copy.srcPitch = pitch;
            copy.dstMemoryType = CU_MEMORYTYPE_HOST;
            copy.dstHost = nv12_.data();
            copy.dstPitch = width_;
            copy.WidthInBytes = width_;
            copy.Height = height_ * 3 / 2;
            status = api_->copy(&copy);
            const auto unmapped = api_->unmap(decoder_, device_pixels);
            if (status != CUDA_SUCCESS || unmapped != CUDA_SUCCESS)
                return failed("frame readback", status != CUDA_SUCCESS ? status : unmapped);
            auto i420 = webrtc::I420Buffer::Create(width_, height_);
            if (libyuv::NV12ToI420(nv12_.data(),
                                   width_,
                                   nv12_.data() + static_cast<size_t>(width_) * height_,
                                   width_,
                                   i420->MutableDataY(),
                                   i420->StrideY(),
                                   i420->MutableDataU(),
                                   i420->StrideU(),
                                   i420->MutableDataV(),
                                   i420->StrideV(),
                                   width_,
                                   height_) != 0)
                return failed("NV12 conversion");
            const auto& stamp = metadata->second;
            auto frame = webrtc::VideoFrame::Builder()
                             .set_video_frame_buffer(i420)
                             .set_rtp_timestamp(stamp.rtp_timestamp)
                             .set_ntp_time_ms(stamp.ntp_time_ms)
                             .set_color_space(stamp.colour.value_or(colour_))
                             .build();
            ready_.emplace_back(std::move(frame));
            pending_.erase(metadata);
            return 1;
        }

        int32_t NvdecDecoder::Decode(const webrtc::EncodedImage& image, int64_t) {
            if (state_ == State::Unconfigured || !callback_)
                return WEBRTC_VIDEO_CODEC_UNINITIALIZED;
            if (state_ == State::Failed)
                return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
            if (!image.data() || !image.size() || image.size() > std::numeric_limits<tcu_ulong>::max())
                return WEBRTC_VIDEO_CODEC_ERR_PARAMETER;
            if (state_ == State::AwaitingKeyframe && !image.IsKey())
                return WEBRTC_VIDEO_CODEC_ERROR;
            state_ = State::Decoding;
            if (pending_.size() > surfaces_) {
                failed("parser output queue");
                return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
            }
            const auto started = std::chrono::steady_clock::now();
            if (codec_ == cudaVideoCodec_AV1 && image.IsKey()) {
                if (const auto colour = av1_sequence_colour(image))
                    av1_colour_ = colour;
            }
            const auto timestamp = ++next_timestamp_;
            pending_.emplace(timestamp,
                             Metadata{image.RtpTimestamp(),
                                      image.NtpTimeMs(),
                                      image.ColorSpace() ? std::optional(*image.ColorSpace()) : av1_colour_});
            CUVIDSOURCEDATAPACKET packet{};
            packet.flags = CUVID_PKT_TIMESTAMP | CUVID_PKT_ENDOFPICTURE;
            packet.payload_size = static_cast<tcu_ulong>(image.size());
            packet.payload = image.data();
            packet.timestamp = timestamp;
            {
                CurrentContext current(*api_, context_);
                if (!current)
                    failed("CUDA context");
                else if (const auto status = api_->parse(parser_, &packet); status != CUDA_SUCCESS)
                    failed("bitstream parsing", status);
            }
            if (state_ == State::Failed) {
                ready_.clear();
                return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
            }
            auto ready = std::exchange(ready_, {});
            const auto elapsed =
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - started)
                    .count();
            const auto per_frame =
                static_cast<int32_t>(std::min<int64_t>(elapsed / std::max<size_t>(1, ready.size()), INT32_MAX));
            for (auto& frame : ready) callback_->Decoded(frame, std::optional<int32_t>(per_frame), std::nullopt);
            return ready.empty() ? WEBRTC_VIDEO_CODEC_NO_OUTPUT : WEBRTC_VIDEO_CODEC_OK;
        }
    } // namespace

    bool nvdec_decodes(const HardwareDevice& hardware,
                       const webrtc::SdpVideoFormat& format,
                       std::optional<webrtc::Resolution> resolution) {
        const auto codec = codec_for(format);
        if (!codec || hardware.backend != HardwareBackend::Nvenc)
            return false;
        const auto api = load_api();
        const auto device = api ? selected_device(*api, hardware) : std::nullopt;
        if (!device)
            return false;
        CUcontext context{};
        if (api->context_create(&context, CU_CTX_SCHED_BLOCKING_SYNC, *device) != CUDA_SUCCESS)
            return false;
        const auto caps = decoder_caps(*api, *codec);
        CUcontext previous{};
        api->context_pop(&previous);
        api->context_destroy(context);
        return resolution ? supports(caps, resolution->width, resolution->height) : supports(caps);
    }

    std::unique_ptr<webrtc::VideoDecoder> create_nvdec_decoder(const HardwareDevice& hardware,
                                                               const webrtc::SdpVideoFormat& format) {
        const auto codec = codec_for(format);
        if (!codec || hardware.backend != HardwareBackend::Nvenc)
            return nullptr;
        auto api = load_api();
        const auto device = api ? selected_device(*api, hardware) : std::nullopt;
        if (!device)
            return nullptr;
        return std::make_unique<NvdecDecoder>(std::move(api), *device, *codec);
    }
} // namespace driscord::media::detail
