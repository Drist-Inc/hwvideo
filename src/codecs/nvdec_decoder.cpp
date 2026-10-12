#include "media/video/codecs/nvdec_decoder.hpp"
#include "media/media_config.hpp"
#include "media/video/codecs/hardware_encoding.hpp"

#include "absl/strings/match.h"
#include "api/make_ref_counted.h"
#include "api/video/nv12_buffer.h"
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
        using Clock = std::chrono::steady_clock;
        using AllocateHost = NvdecApi::AllocateHost;
        using FreeHost = NvdecApi::FreeHost;

        constexpr char kNvdecFrameStorage[] = "Driscord NVDEC";

        class NvdecFrameBuffer : public webrtc::NV12BufferInterface {
        public:
            NvdecFrameBuffer(webrtc::scoped_refptr<webrtc::NV12Buffer> pixels, webrtc::Resolution source)
                : pixels_(std::move(pixels))
                , source_(source) {}
            int width() const override { return pixels_->width(); }
            int height() const override { return pixels_->height(); }
            int StrideY() const override { return pixels_->StrideY(); }
            int StrideUV() const override { return pixels_->StrideUV(); }
            const uint8_t* DataY() const override { return pixels_->DataY(); }
            const uint8_t* DataUV() const override { return pixels_->DataUV(); }
            webrtc::scoped_refptr<webrtc::I420BufferInterface> ToI420() override { return pixels_->ToI420(); }
            std::string storage_representation() const override { return kNvdecFrameStorage; }
            webrtc::Resolution source_resolution() const { return source_; }

        private:
            const webrtc::scoped_refptr<webrtc::NV12Buffer> pixels_;
            const webrtc::Resolution source_;
        };

        webrtc::Resolution output_resolution(const CUVIDEOFORMAT& format,
                                             const std::shared_ptr<const DecodeResolutionLimit>& control) {
            const int width = format.display_area.right - format.display_area.left;
            const int height = format.display_area.bottom - format.display_area.top;
            const auto limit = control ? control->get() : webrtc::Resolution{0, 0};
            if (limit.width < 2 || limit.height < 2 || (width <= limit.width && height <= limit.height))
                return {width, height};
            const int max_width = limit.width & ~1;
            const int max_height = limit.height & ~1;
            if (static_cast<int64_t>(width) * max_height > static_cast<int64_t>(height) * max_width)
                return {max_width,
                        std::max(2, static_cast<int>(static_cast<int64_t>(height) * max_width / width) & ~1)};
            return {std::max(2, static_cast<int>(static_cast<int64_t>(width) * max_height / height) & ~1), max_height};
        }

        struct StageTiming {
            Clock::duration total{};
            Clock::duration maximum{};
            uint64_t samples{};

            void add(Clock::duration elapsed) {
                total += elapsed;
                maximum = std::max(maximum, elapsed);
                ++samples;
            }
            double average_ms(uint64_t count) const {
                return count ? std::chrono::duration<double, std::milli>(total).count() / count : 0;
            }
            double average_ms() const { return average_ms(samples); }
            double maximum_ms() const { return std::chrono::duration<double, std::milli>(maximum).count(); }
        };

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
            api->host_allocate = symbol<AllocateHost>(api->cuda, "cuMemAllocHost_v2");
            api->host_free = symbol<FreeHost>(api->cuda, "cuMemFreeHost");
            api->caps = symbol<tcuvidGetDecoderCaps*>(api->cuvid, "cuvidGetDecoderCaps");
            api->parser_create = symbol<tcuvidCreateVideoParser*>(api->cuvid, "cuvidCreateVideoParser");
            api->parse = symbol<tcuvidParseVideoData*>(api->cuvid, "cuvidParseVideoData");
            api->parser_destroy = symbol<tcuvidDestroyVideoParser*>(api->cuvid, "cuvidDestroyVideoParser");
            api->decoder_create = symbol<tcuvidCreateDecoder*>(api->cuvid, "cuvidCreateDecoder");
            api->decoder_destroy = symbol<tcuvidDestroyDecoder*>(api->cuvid, "cuvidDestroyDecoder");
            api->decoder_reconfigure = symbol<tcuvidReconfigureDecoder*>(api->cuvid, "cuvidReconfigureDecoder");
            api->decode = symbol<tcuvidDecodePicture*>(api->cuvid, "cuvidDecodePicture");
            api->decode_status = symbol<tcuvidGetDecodeStatus*>(api->cuvid, "cuvidGetDecodeStatus");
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

        bool nvdec_adapter(const HardwareDevice& hardware) {
#if defined(_WIN32)
            return (hardware.backend == HardwareBackend::Nvenc ||
                    hardware.backend == HardwareBackend::MediaFoundation) &&
                   hardware.d3d && hardware.d3d->vendor == kNvidiaVendor;
#else
            return hardware.backend == HardwareBackend::Nvenc;
#endif
        }

        std::optional<CUdevice> selected_device(const NvdecApi& api, const HardwareDevice& hardware) {
            if (!nvdec_adapter(hardware))
                return std::nullopt;
#if defined(_WIN32)
            if (!api.device_luid)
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

        const char* capability_rejection(const CUVIDDECODECAPS& caps, int width = 0, int height = 0) {
            if (!caps.bIsSupported)
                return "hardware_support";
            if (!(caps.nOutputFormatMask & (1u << cudaVideoSurfaceFormat_NV12)))
                return "output_format";
            if (width == 0 && height == 0)
                return nullptr;
            if (width < caps.nMinWidth || height < caps.nMinHeight)
                return "min_dimensions";
            if (static_cast<unsigned>(width) > caps.nMaxWidth || static_cast<unsigned>(height) > caps.nMaxHeight)
                return "max_dimensions";
            if (((static_cast<uint64_t>(width) + 15) / 16) * ((static_cast<uint64_t>(height) + 15) / 16) >
                caps.nMaxMBCount)
                return "macroblocks";
            return nullptr;
        }

        bool supports(const CUVIDDECODECAPS& caps, int width = 0, int height = 0) {
            return !capability_rejection(caps, width, height);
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
            NvdecDecoder(std::shared_ptr<NvdecApi> api,
                         CUdevice device,
                         cudaVideoCodec codec,
                         std::shared_ptr<const DecodeResolutionLimit> limit)
                : api_(std::move(api))
                , device_(device)
                , codec_(codec)
                , output_limit_(std::move(limit)) {}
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
            enum class HostState
            {
                Unprepared,
                Ready,
                Unavailable,
                Failed
            };
            struct SequenceRejection {
                const char* reason;
                CUVIDEOFORMAT format;
                CUVIDDECODECAPS caps;
            };
            struct Timings {
                StageTiming picture;
                StageTiming map;
                StageTiming readback;
                StageTiming output_allocation;
                StageTiming output_copy;
                StageTiming parse;
                StageTiming callback;
                StageTiming decode;
                StageTiming total;
                uint64_t output_frames{};
                uint64_t sequence_changes{};
                uint64_t output_size_changes{};
                uint64_t pinned_frames{};
                uint64_t pageable_frames{};
            };
            static int CUDAAPI on_sequence(void* self, CUVIDEOFORMAT* format) {
                auto& decoder = *static_cast<NvdecDecoder*>(self);
                return decoder.parser_callback([&] { return decoder.sequence(*format); });
            }
            static int CUDAAPI on_picture(void* self, CUVIDPICPARAMS* picture) {
                auto& decoder = *static_cast<NvdecDecoder*>(self);
                return decoder.parser_callback([&] { return decoder.picture(*picture); });
            }
            static int CUDAAPI on_display(void* self, CUVIDPARSERDISPINFO* display) {
                auto& decoder = *static_cast<NvdecDecoder*>(self);
                return decoder.parser_callback([&] { return decoder.display(display); });
            }
            int sequence(CUVIDEOFORMAT& format);
            int picture(CUVIDPICPARAMS& picture);
            int display(const CUVIDPARSERDISPINFO* display);
            bool frame_decoded(const CUVIDPARSERDISPINFO& display, uint32_t rtp_timestamp);
            void update_output_resolution();
            bool free_host_readback();
            void prepare_host_readback();
            void report_readback_warning();
            void report_sequence_rejection();
            int reject_sequence(const char* reason, const CUVIDEOFORMAT& format, const CUVIDDECODECAPS& caps);
            void record_timings(Clock::time_point started, Clock::time_point decoded, uint64_t output_frames);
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
            int parser_callback(Callback&& callback) {
                const auto started = Clock::now();
                int result;
                try {
                    result = callback();
                } catch (...) {
                    result = failed("frame allocation");
                }
                parser_callback_time_ += Clock::now() - started;
                return result;
            }
            std::shared_ptr<NvdecApi> api_;
            const CUdevice device_;
            const cudaVideoCodec codec_;
            const std::shared_ptr<const DecodeResolutionLimit> output_limit_;
            CUcontext context_{};
            CUvideoparser parser_{};
            CUvideodecoder decoder_{};
            webrtc::DecodedImageCallback* callback_{};
            webrtc::ColorSpace colour_;
            std::optional<webrtc::ColorSpace> av1_colour_;
            CUVIDEOFORMAT format_{};
            int width_{};
            int height_{};
            std::optional<webrtc::Resolution> rejected_output_;
            unsigned int surfaces_ = 1;
            int64_t next_timestamp_{};
            int64_t first_valid_timestamp_{};
            State state_ = State::Unconfigured;
            bool decode_status_enabled_ = true;
            HostState host_state_ = HostState::Unprepared;
            void* host_pixels_{};
            size_t host_bytes_{};
            std::optional<CUresult> host_error_;
            bool host_warning_reported_ = false;
            std::optional<SequenceRejection> rejected_sequence_;
            std::map<CUvideotimestamp, Metadata> pending_;
            std::vector<webrtc::VideoFrame> ready_;
            Timings timings_;
            std::optional<Clock::time_point> timings_started_;
            Clock::duration parser_callback_time_{};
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
                        free_host_readback();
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
            report_readback_warning();
            parser_ = nullptr;
            decoder_ = nullptr;
            pending_.clear();
            ready_.clear();
            av1_colour_.reset();
            format_ = {};
            width_ = 0;
            height_ = 0;
            rejected_output_.reset();
            surfaces_ = 1;
            first_valid_timestamp_ = 0;
            state_ = State::Unconfigured;
            decode_status_enabled_ = true;
            if (!host_pixels_) {
                host_state_ = HostState::Unprepared;
                host_error_.reset();
            }
            rejected_sequence_.reset();
            timings_ = {};
            timings_started_.reset();
            parser_callback_time_ = {};
            return WEBRTC_VIDEO_CODEC_OK;
        }

        bool NvdecDecoder::free_host_readback() {
            if (host_pixels_) {
                const auto status = api_->host_free(host_pixels_);
                if (status != CUDA_SUCCESS) {
                    host_state_ = HostState::Unavailable;
                    host_error_ = status;
                    return false;
                }
                host_pixels_ = nullptr;
                host_bytes_ = 0;
            }
            if (host_state_ != HostState::Unavailable)
                host_state_ = HostState::Unprepared;
            return true;
        }

        void NvdecDecoder::prepare_host_readback() {
            if (host_state_ != HostState::Unprepared)
                return;
            if (!api_->host_allocate || !api_->host_free) {
                host_state_ = HostState::Unavailable;
                return;
            }
            const size_t rows = static_cast<size_t>(height_) + height_ / 2;
            if (static_cast<size_t>(width_) > std::numeric_limits<size_t>::max() / rows) {
                host_state_ = HostState::Failed;
                host_error_ = CUDA_ERROR_UNKNOWN;
                return;
            }
            const size_t bytes = static_cast<size_t>(width_) * rows;
            void* pixels{};
            const auto status = api_->host_allocate(&pixels, bytes);
            if (status != CUDA_SUCCESS || !pixels) {
                host_state_ = HostState::Failed;
                host_error_ = status == CUDA_SUCCESS ? CUDA_ERROR_UNKNOWN : status;
                return;
            }
            host_pixels_ = pixels;
            host_bytes_ = bytes;
            host_state_ = HostState::Ready;
        }

        void NvdecDecoder::report_readback_warning() {
            if (host_warning_reported_ || (!host_error_ && host_state_ != HostState::Unavailable))
                return;
            if (host_error_)
                LOG_WARNING() << "NVDEC pinned readback unavailable: " << static_cast<int>(*host_error_)
                              << "; continuing hardware decoding with pageable memory";
            else
                LOG_WARNING() << "NVDEC pinned readback functions unavailable; continuing hardware decoding with "
                                 "pageable memory";
            host_warning_reported_ = true;
        }

        int
        NvdecDecoder::reject_sequence(const char* reason, const CUVIDEOFORMAT& format, const CUVIDDECODECAPS& caps) {
            if (!rejected_sequence_)
                rejected_sequence_ = SequenceRejection{reason, format, caps};
            return failed("unsupported sequence");
        }

        void NvdecDecoder::report_sequence_rejection() {
            if (!rejected_sequence_)
                return;
            const auto rejected = std::exchange(rejected_sequence_, std::nullopt);
            const auto& format = rejected->format;
            const auto& caps = rejected->caps;
            LOG_WARNING() << "NVDEC sequence rejected reason=" << rejected->reason
                          << " selected_codec=" << static_cast<int>(codec_)
                          << " codec=" << static_cast<int>(format.codec)
                          << " chroma=" << static_cast<int>(format.chroma_format)
                          << " luma_depth=" << static_cast<int>(format.bit_depth_luma_minus8) + 8
                          << " chroma_depth=" << static_cast<int>(format.bit_depth_chroma_minus8) + 8
                          << " progressive=" << static_cast<int>(format.progressive_sequence)
                          << " coded=" << format.coded_width << "x" << format.coded_height
                          << " display=" << format.display_area.left << "," << format.display_area.top << ","
                          << format.display_area.right << "," << format.display_area.bottom
                          << " caps_supported=" << static_cast<int>(caps.bIsSupported)
                          << " caps_output_mask=" << caps.nOutputFormatMask << " caps_min=" << caps.nMinWidth << "x"
                          << caps.nMinHeight << " caps_max=" << caps.nMaxWidth << "x" << caps.nMaxHeight
                          << " caps_max_macroblocks=" << caps.nMaxMBCount;
        }

        int NvdecDecoder::sequence(CUVIDEOFORMAT& format) {
            const auto caps = decoder_caps(*api_, codec_);
            if (format.codec != codec_)
                return reject_sequence("codec", format, caps);
            if (format.chroma_format != cudaVideoChromaFormat_420)
                return reject_sequence("chroma", format, caps);
            if (format.bit_depth_luma_minus8 || format.bit_depth_chroma_minus8)
                return reject_sequence("bit_depth", format, caps);
            if (!format.progressive_sequence)
                return reject_sequence("progressive", format, caps);
            if (const auto reason = capability_rejection(caps,
                                                         static_cast<int>(format.coded_width),
                                                         static_cast<int>(format.coded_height)))
                return reject_sequence(reason, format, caps);
            const int display_width = format.display_area.right - format.display_area.left;
            const int display_height = format.display_area.bottom - format.display_area.top;
            if (display_width <= 0 || display_height <= 0 || display_width % 2 || display_height % 2 ||
                format.display_area.left < 0 || format.display_area.top < 0 ||
                static_cast<unsigned>(format.display_area.right) > format.coded_width ||
                static_cast<unsigned>(format.display_area.bottom) > format.coded_height)
                return reject_sequence("display_area", format, caps);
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
            free_host_readback();
            if (decoder_)
                api_->decoder_destroy(std::exchange(decoder_, nullptr));
            surfaces_ = surfaces;
            const auto output = output_resolution(format, output_limit_);
            width_ = output.width;
            height_ = output.height;
            rejected_output_.reset();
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
            prepare_host_readback();
            ++timings_.sequence_changes;
            return static_cast<int>(surfaces_);
        }

        void NvdecDecoder::update_output_resolution() {
            const auto output = output_resolution(format_, output_limit_);
            if ((output.width == width_ && output.height == height_) ||
                (rejected_output_ && rejected_output_->width == output.width &&
                 rejected_output_->height == output.height))
                return;
            CUresult status = CUDA_ERROR_UNKNOWN;
            if (api_->decoder_reconfigure) {
                CUVIDRECONFIGUREDECODERINFO reconfigure{};
                reconfigure.ulWidth = format_.coded_width;
                reconfigure.ulHeight = format_.coded_height;
                reconfigure.ulTargetWidth = output.width;
                reconfigure.ulTargetHeight = output.height;
                reconfigure.ulNumDecodeSurfaces = surfaces_;
                reconfigure.display_area.left = static_cast<short>(format_.display_area.left);
                reconfigure.display_area.top = static_cast<short>(format_.display_area.top);
                reconfigure.display_area.right = static_cast<short>(format_.display_area.right);
                reconfigure.display_area.bottom = static_cast<short>(format_.display_area.bottom);
                status = api_->decoder_reconfigure(decoder_, &reconfigure);
            }
            if (status != CUDA_SUCCESS) {
                rejected_output_ = output;
                LOG_WARNING() << "NVDEC output resize unavailable: " << static_cast<int>(status)
                              << " reconfigure_api=" << (api_->decoder_reconfigure != nullptr)
                              << " requested=" << output.width << "x" << output.height << " output=" << width_ << "x"
                              << height_ << "; preserving hardware decoder";
                return;
            }
            // No output surface is mapped here. Keep the decoder and its reference
            // pictures; only replace the host staging buffer for the new target.
            free_host_readback();
            width_ = output.width;
            height_ = output.height;
            rejected_output_.reset();
            prepare_host_readback();
            ++timings_.output_size_changes;
        }

        int NvdecDecoder::picture(CUVIDPICPARAMS& picture) {
            if (state_ == State::AwaitingKeyframe)
                return 1;
            if (!decoder_)
                return failed("missing sequence");
            // Reconfigure before decoding: H.264 may invalidate the current
            // output surface if its target changes between decode and display.
            update_output_resolution();
            const auto started = Clock::now();
            const auto status = api_->decode(decoder_, &picture);
            timings_.picture.add(Clock::now() - started);
            return status == CUDA_SUCCESS ? 1 : failed("picture decoding", status);
        }

        bool NvdecDecoder::frame_decoded(const CUVIDPARSERDISPINFO& display, uint32_t rtp_timestamp) {
            // The status API supports H.264, HEVC and JPEG, but not AV1.
            if (codec_ != cudaVideoCodec_H264 || !decode_status_enabled_)
                return true;
            if (!api_->decode_status) {
                decode_status_enabled_ = false;
                LOG_WARNING() << "NVDEC decode status API unavailable; continuing hardware decoding without frame "
                                 "status checks";
                return true;
            }
            CUVIDGETDECODESTATUS decoded{};
            const auto status = api_->decode_status(decoder_, display.picture_index, &decoded);
            if (status == kCudaErrorNotSupported) {
                decode_status_enabled_ = false;
                LOG_WARNING() << "NVDEC decode status unsupported; continuing hardware decoding without frame "
                                 "status checks";
                return true;
            }
            if (status != CUDA_SUCCESS) {
                failed("decode status query", status);
                return false;
            }
            if (decoded.decodeStatus == cuvidDecodeStatus_Success)
                return true;
            const bool corrupted = decoded.decodeStatus == cuvidDecodeStatus_Error ||
                                   decoded.decodeStatus == cuvidDecodeStatus_Error_Concealed;
            LOG_WARNING() << "NVDEC frame rejected codec=H264 status=" << static_cast<int>(decoded.decodeStatus)
                          << " picture_index=" << display.picture_index << " rtp_timestamp=" << rtp_timestamp;
            if (corrupted) {
                first_valid_timestamp_ = next_timestamp_ + 1;
                state_ = State::AwaitingKeyframe;
            } else
                failed("incomplete decode status");
            return false;
        }

        int NvdecDecoder::display(const CUVIDPARSERDISPINFO* display) {
            if (!display)
                return 1;
            // A recovery keyframe can flush older pictures from the parser's DPB.
            // They belong to the rejected sequence and must not reach the renderer.
            if (display->timestamp < first_valid_timestamp_) {
                pending_.erase(display->timestamp);
                return 1;
            }
            if (state_ == State::AwaitingKeyframe)
                return 1;
            const auto metadata = pending_.find(display->timestamp);
            if (!decoder_ || metadata == pending_.end())
                return failed("missing frame timestamp");
            CUVIDPROCPARAMS process{};
            process.progressive_frame = display->progressive_frame;
            process.top_field_first = display->top_field_first;
            process.unpaired_field = display->repeat_first_field < 0;
            const auto allocation_started = Clock::now();
            auto nv12 = webrtc::NV12Buffer::Create(width_, height_);
            timings_.output_allocation.add(Clock::now() - allocation_started);
            unsigned long long device_pixels{};
            unsigned int pitch{};
            const auto map_started = Clock::now();
            auto status = api_->map(decoder_, display->picture_index, &device_pixels, &pitch, &process);
            timings_.map.add(Clock::now() - map_started);
            if (status != CUDA_SUCCESS)
                return failed("frame mapping", status);
            // Mapping waits for decode completion. Query the picture's final status
            // before copying any pixels or publishing an apparently successful frame.
            if (!frame_decoded(*display, metadata->second.rtp_timestamp)) {
                status = api_->unmap(decoder_, device_pixels);
                if (status != CUDA_SUCCESS)
                    return failed("frame unmapping", status);
                return state_ == State::Failed ? 0 : 1;
            }
            CUDA_MEMCPY2D copy{};
            copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
            copy.srcDevice = static_cast<CUdeviceptr>(device_pixels);
            copy.srcPitch = pitch;
            copy.dstMemoryType = CU_MEMORYTYPE_HOST;
            copy.dstHost = nv12->MutableDataY();
            copy.dstPitch = nv12->StrideY();
            copy.WidthInBytes = width_;
            const bool contiguous =
                nv12->StrideUV() == nv12->StrideY() &&
                nv12->MutableDataUV() == nv12->MutableDataY() + static_cast<size_t>(nv12->StrideY()) * height_;
            const bool pinned = host_state_ == HostState::Ready;
            if (pinned) {
                copy.dstHost = host_pixels_;
                copy.dstPitch = width_;
            }
            copy.Height = pinned || contiguous ? height_ * 3 / 2 : height_;
            const auto copy_started = Clock::now();
            status = api_->copy(&copy);
            if (status == CUDA_SUCCESS && !pinned && !contiguous) {
                copy.srcDevice += static_cast<size_t>(pitch) * height_;
                copy.dstHost = nv12->MutableDataUV();
                copy.dstPitch = nv12->StrideUV();
                copy.Height = height_ / 2;
                status = api_->copy(&copy);
            }
            const auto unmapped = api_->unmap(decoder_, device_pixels);
            timings_.readback.add(Clock::now() - copy_started);
            if (status != CUDA_SUCCESS || unmapped != CUDA_SUCCESS)
                return failed("frame readback", status != CUDA_SUCCESS ? status : unmapped);
            if (pinned) {
                const auto output_copy_started = Clock::now();
                const auto* host = static_cast<const uint8_t*>(host_pixels_);
                if (contiguous && nv12->StrideY() == width_)
                    std::memcpy(nv12->MutableDataY(), host, host_bytes_);
                else {
                    for (int y = 0; y < height_; ++y)
                        std::memcpy(nv12->MutableDataY() + static_cast<size_t>(y) * nv12->StrideY(),
                                    host + static_cast<size_t>(y) * width_,
                                    width_);
                    host += static_cast<size_t>(width_) * height_;
                    for (int y = 0; y < height_ / 2; ++y)
                        std::memcpy(nv12->MutableDataUV() + static_cast<size_t>(y) * nv12->StrideUV(),
                                    host + static_cast<size_t>(y) * width_,
                                    width_);
                }
                timings_.output_copy.add(Clock::now() - output_copy_started);
                ++timings_.pinned_frames;
            } else {
                ++timings_.pageable_frames;
            }
            const auto& stamp = metadata->second;
            const webrtc::Resolution source{format_.display_area.right - format_.display_area.left,
                                            format_.display_area.bottom - format_.display_area.top};
            auto frame = webrtc::VideoFrame::Builder()
                             .set_video_frame_buffer(webrtc::make_ref_counted<NvdecFrameBuffer>(nv12, source))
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
            const auto started = Clock::now();
            if (!timings_started_)
                timings_started_ = started;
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
                else {
                    parser_callback_time_ = {};
                    const auto parse_started = Clock::now();
                    const auto status = api_->parse(parser_, &packet);
                    timings_.parse.add(
                        std::max(Clock::duration{}, Clock::now() - parse_started - parser_callback_time_));
                    if (status != CUDA_SUCCESS)
                        failed("bitstream parsing", status);
                }
            }
            report_readback_warning();
            report_sequence_rejection();
            if (state_ == State::Failed) {
                ready_.clear();
                record_timings(started, Clock::now(), 0);
                return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
            }
            if (state_ == State::AwaitingKeyframe) {
                // Keep corruption out of the callback, including other pictures
                // produced by this packet. A decoder error asks WebRTC for a keyframe.
                ready_.clear();
                pending_.clear();
                record_timings(started, Clock::now(), 0);
                return WEBRTC_VIDEO_CODEC_ERROR;
            }
            auto ready = std::exchange(ready_, {});
            const auto decoded = Clock::now();
            const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(decoded - started).count();
            const auto per_frame =
                static_cast<int32_t>(std::min<int64_t>(elapsed / std::max<size_t>(1, ready.size()), INT32_MAX));
            for (auto& frame : ready) {
                const auto callback_started = Clock::now();
                callback_->Decoded(frame, std::optional<int32_t>(per_frame), std::nullopt);
                timings_.callback.add(Clock::now() - callback_started);
            }
            record_timings(started, decoded, ready.size());
            return ready.empty() ? WEBRTC_VIDEO_CODEC_NO_OUTPUT : WEBRTC_VIDEO_CODEC_OK;
        }

        void
        NvdecDecoder::record_timings(Clock::time_point started, Clock::time_point decoded, uint64_t output_frames) {
            const auto now = Clock::now();
            timings_.decode.add(decoded - started);
            timings_.total.add(now - started);
            timings_.output_frames += output_frames;
            if (!timings_started_ || now - *timings_started_ < livekit_config::kStatsInterval)
                return;
            const auto seconds = std::chrono::duration<double>(now - *timings_started_).count();
            LOG_INFO() << "NVDEC stages codec=" << (codec_ == cudaVideoCodec_AV1 ? "AV1" : "H264")
                       << " input=" << format_.coded_width << "x" << format_.coded_height << " output=" << width_ << "x"
                       << height_ << " interval_s=" << seconds << " calls=" << timings_.total.samples
                       << " output_frames=" << timings_.output_frames
                       << " output_fps=" << timings_.output_frames / seconds
                       << " sequence_changes=" << timings_.sequence_changes
                       << " output_size_changes=" << timings_.output_size_changes
                       << " decode_ms_per_frame=" << timings_.decode.average_ms(timings_.output_frames)
                       << " decode_ms_max=" << timings_.decode.maximum_ms()
                       << " total_ms_per_frame=" << timings_.total.average_ms(timings_.output_frames)
                       << " total_ms_max=" << timings_.total.maximum_ms()
                       << " picture_ms_avg=" << timings_.picture.average_ms()
                       << " picture_ms_max=" << timings_.picture.maximum_ms()
                       << " map_ms_avg=" << timings_.map.average_ms() << " map_ms_max=" << timings_.map.maximum_ms()
                       << " readback_ms_avg=" << timings_.readback.average_ms()
                       << " readback_ms_max=" << timings_.readback.maximum_ms()
                       << " pinned_readback=" << (host_state_ == HostState::Ready)
                       << " pinned_frames=" << timings_.pinned_frames << " pageable_frames=" << timings_.pageable_frames
                       << " output_allocation_ms_avg=" << timings_.output_allocation.average_ms()
                       << " output_allocation_ms_max=" << timings_.output_allocation.maximum_ms()
                       << " output_copy_ms_avg=" << timings_.output_copy.average_ms()
                       << " output_copy_ms_max=" << timings_.output_copy.maximum_ms()
                       << " parse_ms_avg=" << timings_.parse.average_ms()
                       << " parse_ms_max=" << timings_.parse.maximum_ms()
                       << " callback_ms_avg=" << timings_.callback.average_ms()
                       << " callback_ms_max=" << timings_.callback.maximum_ms();
            timings_ = {};
            timings_started_ = now;
        }
    } // namespace

    std::optional<webrtc::Resolution> nvdec_source_resolution(const webrtc::VideoFrameBuffer& buffer) {
        if (buffer.type() != webrtc::VideoFrameBuffer::Type::kNV12 ||
            buffer.storage_representation() != kNvdecFrameStorage)
            return std::nullopt;
        return static_cast<const NvdecFrameBuffer&>(buffer).source_resolution();
    }

    bool nvdec_decodes(const HardwareDevice& hardware,
                       const webrtc::SdpVideoFormat& format,
                       std::optional<webrtc::Resolution> resolution) {
        const auto codec = codec_for(format);
        if (!codec || !nvdec_adapter(hardware))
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
                                                               const webrtc::SdpVideoFormat& format,
                                                               std::shared_ptr<const DecodeResolutionLimit> limit) {
        const auto codec = codec_for(format);
        if (!codec || !nvdec_adapter(hardware))
            return nullptr;
        auto api = load_api();
        const auto device = api ? selected_device(*api, hardware) : std::nullopt;
        if (!device)
            return nullptr;
        return std::make_unique<NvdecDecoder>(std::move(api), *device, *codec, std::move(limit));
    }

    std::unique_ptr<webrtc::VideoDecoder> create_nvdec_decoder(std::shared_ptr<NvdecApi> api,
                                                               int device,
                                                               const webrtc::SdpVideoFormat& format,
                                                               std::shared_ptr<const DecodeResolutionLimit> limit) {
        const auto codec = codec_for(format);
        if (!api || !codec)
            return nullptr;
        return std::make_unique<NvdecDecoder>(std::move(api), device, *codec, std::move(limit));
    }
} // namespace driscord::media::detail
