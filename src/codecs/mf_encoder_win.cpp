#include "media/video/codecs/mf_encoder_win.hpp"
#include "media/media_config.hpp"
#include "media/video/codecs/h264_bitstream.hpp"
#include "media/video/codecs/hardware_encoding.hpp"
#include "media/video/codecs/nvenc_api.hpp"
#include "media/video/gpu/d3d11_device_win.hpp"
#include "media/video/gpu/d3d11_frame_buffer_win.hpp"

#include "api/video/i420_buffer.h"
#include "api/video_codecs/h264_profile_level_id.h"
#include "common_video/h264/h264_bitstream_parser.h"
#include "common_video/h264/h264_common.h"
#include "modules/video_coding/include/video_codec_interface.h"
#include "modules/video_coding/include/video_error_codes.h"
#include "rtc_base/logging.h"
#include "third_party/libyuv/include/libyuv/convert.h"

#include <codecapi.h>
#include <d3d11.h>
#include <dxgi.h>
#include <mfapi.h>
#include <mferror.h>
#include <mfidl.h>
#include <mftransform.h>
#include <strmif.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace driscord::media::detail {
    using Microsoft::WRL::ComPtr;

    namespace {
        constexpr int64_t kHundredNanosecondsPerSecond = 10'000'000;
        constexpr UINT32 kUnboundedGop = 0x7FFFFFFF;
        constexpr DWORD kMinimumOutputBuffer = 1 << 20;

        struct MfError {
            std::string operation;
            HRESULT status;
        };

        struct Encoded {
            webrtc::scoped_refptr<webrtc::EncodedImageBuffer> data;
            bool key;
        };

        struct OpenParams {
            bool main_profile;
            int width;
            int height;
            uint32_t bitrate;
            double fps;
            bool textures;
        };

        std::unexpected<MfError> failure(const char* operation, HRESULT status) {
            return std::unexpected(MfError{operation, status});
        }

        bool device_fault(HRESULT status) {
            return status != E_OUTOFMEMORY && status != E_INVALIDARG && status != MF_E_INVALIDMEDIATYPE &&
                   status != MF_E_UNSUPPORTED_FORMAT && status != MF_E_UNSUPPORTED_RATE &&
                   status != MF_E_UNSUPPORTED_D3D_TYPE;
        }

        HRESULT set_uint32(ICodecAPI& api, const GUID& key, UINT32 value) {
            VARIANT variant;
            VariantInit(&variant);
            variant.vt = VT_UI4;
            variant.ulVal = value;
            return api.SetValue(&key, &variant);
        }

        HRESULT set_boolean(ICodecAPI& api, const GUID& key, bool value) {
            VARIANT variant;
            VariantInit(&variant);
            variant.vt = VT_BOOL;
            variant.boolVal = value ? VARIANT_TRUE : VARIANT_FALSE;
            return api.SetValue(&key, &variant);
        }

        void set_optional(const char* name, HRESULT status) {
            if (FAILED(status)) {
                std::ostringstream message;
                message << "Media Foundation H.264: " << name << " not applied (0x" << std::hex
                        << static_cast<uint32_t>(status) << ")";
                RTC_LOG(LS_INFO) << message.str();
            }
        }

        bool has_parameter_sets(std::span<const uint8_t> annex_b) {
            const auto nalus = webrtc::H264::FindNaluIndices(annex_b);
            return std::ranges::any_of(nalus, [annex_b](const webrtc::H264::NaluIndex& nalu) {
                return nalu.payload_size > 0 &&
                       webrtc::H264::ParseNaluType(annex_b[nalu.payload_start_offset]) == webrtc::H264::kSps;
            });
        }

        bool main_profile(const webrtc::SdpVideoFormat& format) {
            const auto id = webrtc::ParseSdpForH264ProfileLevelId(format.parameters);
            return id && id->profile == webrtc::H264Profile::kProfileMain;
        }

        HRESULT describe_video(IMFMediaType& type, const GUID& subtype, const OpenParams& params) {
            type.SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
            type.SetGUID(MF_MT_SUBTYPE, subtype);
            MFSetAttributeSize(&type, MF_MT_FRAME_SIZE, params.width, params.height);
            MFSetAttributeRatio(&type, MF_MT_FRAME_RATE, static_cast<UINT32>(std::llround(params.fps * 1000)), 1000);
            MFSetAttributeRatio(&type, MF_MT_PIXEL_ASPECT_RATIO, 1, 1);
            type.SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
            type.SetUINT32(MF_MT_VIDEO_PRIMARIES, MFVideoPrimaries_BT709);
            type.SetUINT32(MF_MT_TRANSFER_FUNCTION, MFVideoTransFunc_709);
            type.SetUINT32(MF_MT_YUV_MATRIX, MFVideoTransferMatrix_BT709);
            return type.SetUINT32(MF_MT_VIDEO_NOMINAL_RANGE, MFNominalRange_16_235);
        }

        class Core final {
        public:
            explicit Core(std::shared_ptr<D3dDevice> d3d);
            ~Core();
            Core(const Core&) = delete;
            Core& operator=(const Core&) = delete;
            std::expected<void, MfError> open(const OpenParams& params);
            std::expected<void, MfError> set_bitrate(uint32_t bitrate);
            std::expected<Encoded, MfError> encode(const webrtc::I420BufferInterface& i420, bool force_key);
            std::expected<Encoded, MfError> encode_texture(const D3d11FrameBuffer& frame, bool force_key);
            void shutdown();

        private:
            std::expected<Encoded, MfError> encode_sample(IMFSample& sample, bool force_key);
            std::expected<ComPtr<IMFSample>, MfError> make_sample(ID3D11Texture2D& texture);
            std::expected<void, MfError> create_textures(int width, int height);
            std::expected<void, MfError> negotiate(const OpenParams& params);
            std::expected<ComPtr<IMFSample>, MfError> upload(const webrtc::I420BufferInterface& i420);
            std::expected<std::optional<Encoded>, MfError> take_output();

            std::shared_ptr<D3dDevice> d3d_;
            ComPtr<IMFActivate> activate_;
            ComPtr<IMFTransform> transform_;
            ComPtr<IMFMediaEventGenerator> events_;
            ComPtr<ICodecAPI> codec_api_;
            ComPtr<IMFDXGIDeviceManager> manager_;
            ComPtr<ID3D11DeviceContext> context_;
            ComPtr<ID3D11Texture2D> staging_;
            std::array<ComPtr<ID3D11Texture2D>, 4> ring_;
            std::unique_ptr<D3d11EncoderInput> textures_;
            ComPtr<IMFSample> output_sample_;
            std::vector<uint8_t> sequence_header_;
            bool provides_samples_{};
            int width_{};
            int height_{};
            int credits_{};
            int64_t frame_duration_{};
            int64_t frame_index_{};
        };

        Core::Core(std::shared_ptr<D3dDevice> d3d)
            : d3d_(std::move(d3d)) {}
        Core::~Core() { shutdown(); }

        void Core::shutdown() {
            ensure_com_mta();
            output_sample_.Reset();
            for (auto& texture : ring_) texture.Reset();
            textures_.reset();
            staging_.Reset();
            context_.Reset();
            codec_api_.Reset();
            events_.Reset();
            if (transform_) {
                transform_->ProcessMessage(MFT_MESSAGE_COMMAND_FLUSH, 0);
                transform_->ProcessMessage(MFT_MESSAGE_NOTIFY_END_STREAMING, 0);
                transform_->ProcessMessage(MFT_MESSAGE_SET_D3D_MANAGER, 0);
            }
            transform_.Reset();
            manager_.Reset();
            if (activate_)
                activate_->ShutdownObject();
            activate_.Reset();
            credits_ = 0;
        }

        std::expected<void, MfError> Core::create_textures(int width, int height) {
            d3d_->device->GetImmediateContext(&context_);
            D3D11_TEXTURE2D_DESC desc{};
            desc.Width = static_cast<UINT>(width);
            desc.Height = static_cast<UINT>(height);
            desc.MipLevels = 1;
            desc.ArraySize = 1;
            desc.Format = DXGI_FORMAT_NV12;
            desc.SampleDesc.Count = 1;
            desc.Usage = D3D11_USAGE_STAGING;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            HRESULT status = d3d_->device->CreateTexture2D(&desc, nullptr, &staging_);
            if (FAILED(status))
                return failure("CreateTexture2D(staging)", status);
            desc.Usage = D3D11_USAGE_DEFAULT;
            desc.CPUAccessFlags = 0;
            constexpr std::array<UINT, 3> binds{D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET,
                                                D3D11_BIND_SHADER_RESOURCE,
                                                0};
            for (auto& texture : ring_) {
                status = E_FAIL;
                for (const UINT bind : binds) {
                    desc.BindFlags = bind;
                    status = d3d_->device->CreateTexture2D(&desc, nullptr, &texture);
                    if (SUCCEEDED(status))
                        break;
                }
                if (FAILED(status))
                    return failure("CreateTexture2D(input)", status);
            }
            return {};
        }

        std::expected<void, MfError> Core::negotiate(const OpenParams& params) {
            ComPtr<IMFMediaType> output;
            HRESULT status = MFCreateMediaType(&output);
            if (FAILED(status))
                return failure("MFCreateMediaType", status);
            describe_video(*output.Get(), MFVideoFormat_H264, params);
            output->SetUINT32(MF_MT_AVG_BITRATE, params.bitrate);
            output->SetUINT32(MF_MT_MPEG2_PROFILE,
                              params.main_profile ? eAVEncH264VProfile_Main : eAVEncH264VProfile_Base);
            status = transform_->SetOutputType(0, output.Get(), 0);
            if (FAILED(status))
                return failure("SetOutputType", status);
            ComPtr<IMFMediaType> input;
            status = MFCreateMediaType(&input);
            if (FAILED(status))
                return failure("MFCreateMediaType", status);
            describe_video(*input.Get(), MFVideoFormat_NV12, params);
            status = transform_->SetInputType(0, input.Get(), 0);
            if (FAILED(status))
                return failure("SetInputType", status);
            return {};
        }

        std::expected<void, MfError> Core::open(const OpenParams& params) {
            ensure_com_mta();
            shutdown();
            width_ = params.width;
            height_ = params.height;
            frame_duration_ = static_cast<int64_t>(std::llround(kHundredNanosecondsPerSecond / params.fps));
            frame_index_ = 0;
            auto candidates = hardware_h264_activates(d3d_->luid);
            if (candidates.empty())
                return failure("hardware H.264 MFT", MF_E_TOPO_CODEC_NOT_FOUND);
            HRESULT status = MF_E_TOPO_CODEC_NOT_FOUND;
            for (auto& candidate : candidates) {
                status = candidate->ActivateObject(IID_PPV_ARGS(&transform_));
                if (SUCCEEDED(status)) {
                    activate_ = std::move(candidate);
                    break;
                }
                candidate->ShutdownObject();
                transform_.Reset();
            }
            if (FAILED(status))
                return failure("ActivateObject", status);
            ComPtr<IMFAttributes> attributes;
            if (SUCCEEDED(transform_->GetAttributes(&attributes))) {
                attributes->SetUINT32(MF_TRANSFORM_ASYNC_UNLOCK, TRUE);
                attributes->SetUINT32(MF_LOW_LATENCY, TRUE);
            }
            status = transform_.As(&events_);
            if (FAILED(status))
                return failure("IMFMediaEventGenerator", status);
            UINT reset_token = 0;
            status = MFCreateDXGIDeviceManager(&reset_token, &manager_);
            if (FAILED(status))
                return failure("MFCreateDXGIDeviceManager", status);
            status = manager_->ResetDevice(d3d_->device.Get(), reset_token);
            if (FAILED(status))
                return failure("ResetDevice", status);
            status =
                transform_->ProcessMessage(MFT_MESSAGE_SET_D3D_MANAGER, reinterpret_cast<ULONG_PTR>(manager_.Get()));
            if (FAILED(status))
                return failure("MFT_MESSAGE_SET_D3D_MANAGER", status);
            if (SUCCEEDED(transform_.As(&codec_api_))) {
                set_optional("low latency", set_boolean(*codec_api_.Get(), CODECAPI_AVLowLatencyMode, true));
                set_optional("CBR",
                             set_uint32(*codec_api_.Get(),
                                        CODECAPI_AVEncCommonRateControlMode,
                                        eAVEncCommonRateControlMode_CBR));
                set_optional("bitrate", set_uint32(*codec_api_.Get(), CODECAPI_AVEncCommonMeanBitRate, params.bitrate));
                set_optional("B pictures", set_uint32(*codec_api_.Get(), CODECAPI_AVEncMPVDefaultBPictureCount, 0));
                set_optional("GOP size", set_uint32(*codec_api_.Get(), CODECAPI_AVEncMPVGOPSize, kUnboundedGop));
                set_optional("CABAC",
                             set_boolean(*codec_api_.Get(), CODECAPI_AVEncH264CABACEnable, params.main_profile));
            }
            if (auto negotiated = negotiate(params); !negotiated)
                return negotiated;
            MFT_OUTPUT_STREAM_INFO stream{};
            status = transform_->GetOutputStreamInfo(0, &stream);
            if (FAILED(status))
                return failure("GetOutputStreamInfo", status);
            provides_samples_ =
                stream.dwFlags & (MFT_OUTPUT_STREAM_PROVIDES_SAMPLES | MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES);
            if (!provides_samples_) {
                ComPtr<IMFMediaBuffer> buffer;
                status = MFCreateSample(&output_sample_);
                if (SUCCEEDED(status))
                    status = MFCreateMemoryBuffer(std::max(stream.cbSize, kMinimumOutputBuffer), &buffer);
                if (SUCCEEDED(status))
                    status = output_sample_->AddBuffer(buffer.Get());
                if (FAILED(status))
                    return failure("output sample", status);
            }
            sequence_header_.clear();
            ComPtr<IMFMediaType> current;
            if (SUCCEEDED(transform_->GetOutputCurrentType(0, &current))) {
                UINT32 size = 0;
                if (SUCCEEDED(current->GetBlobSize(MF_MT_MPEG_SEQUENCE_HEADER, &size)) && size > 0) {
                    sequence_header_.resize(size);
                    if (FAILED(current->GetBlob(MF_MT_MPEG_SEQUENCE_HEADER, sequence_header_.data(), size, nullptr)))
                        sequence_header_.clear();
                }
            }
            if (params.textures) {
                d3d_->device->GetImmediateContext(&context_);
                textures_ = std::make_unique<D3d11EncoderInput>(d3d_, params.width, params.height);
                if (auto created = textures_->create(); !created)
                    return failure("NV12 texture ring", created.error());
            } else if (auto textures = create_textures(params.width, params.height); !textures) {
                return textures;
            }
            status = transform_->ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0);
            if (FAILED(status))
                return failure("NOTIFY_BEGIN_STREAMING", status);
            status = transform_->ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0);
            if (FAILED(status))
                return failure("NOTIFY_START_OF_STREAM", status);
            return {};
        }

        std::expected<void, MfError> Core::set_bitrate(uint32_t bitrate) {
            ensure_com_mta();
            if (!codec_api_)
                return {};
            const HRESULT status = set_uint32(*codec_api_.Get(), CODECAPI_AVEncCommonMeanBitRate, bitrate);
            if (FAILED(status))
                return failure("SetValue(MeanBitRate)", status);
            return {};
        }

        std::expected<ComPtr<IMFSample>, MfError> Core::upload(const webrtc::I420BufferInterface& i420) {
            D3D11_MAPPED_SUBRESOURCE mapped{};
            HRESULT status = context_->Map(staging_.Get(), 0, D3D11_MAP_WRITE, 0, &mapped);
            if (FAILED(status))
                return failure("Map", status);
            auto* y = static_cast<uint8_t*>(mapped.pData);
            const int converted = libyuv::I420ToNV12(i420.DataY(),
                                                     i420.StrideY(),
                                                     i420.DataU(),
                                                     i420.StrideU(),
                                                     i420.DataV(),
                                                     i420.StrideV(),
                                                     y,
                                                     static_cast<int>(mapped.RowPitch),
                                                     y + static_cast<size_t>(mapped.RowPitch) * height_,
                                                     static_cast<int>(mapped.RowPitch),
                                                     width_,
                                                     height_);
            context_->Unmap(staging_.Get(), 0);
            if (converted)
                return failure("I420ToNV12", E_INVALIDARG);
            auto& texture = ring_[static_cast<size_t>(frame_index_) % ring_.size()];
            context_->CopyResource(texture.Get(), staging_.Get());
            return make_sample(*texture.Get());
        }

        std::expected<ComPtr<IMFSample>, MfError> Core::make_sample(ID3D11Texture2D& texture) {
            ComPtr<IMFMediaBuffer> buffer;
            HRESULT status = MFCreateDXGISurfaceBuffer(__uuidof(ID3D11Texture2D), &texture, 0, FALSE, &buffer);
            if (FAILED(status))
                return failure("MFCreateDXGISurfaceBuffer", status);
            ComPtr<IMF2DBuffer> flat;
            DWORD length = 0;
            if (SUCCEEDED(buffer.As(&flat)) && SUCCEEDED(flat->GetContiguousLength(&length)))
                buffer->SetCurrentLength(length);
            ComPtr<IMFSample> sample;
            status = MFCreateSample(&sample);
            if (SUCCEEDED(status))
                status = sample->AddBuffer(buffer.Get());
            if (SUCCEEDED(status))
                status = sample->SetSampleTime(frame_index_ * frame_duration_);
            if (SUCCEEDED(status))
                status = sample->SetSampleDuration(frame_duration_);
            if (FAILED(status))
                return failure("IMFSample", status);
            return sample;
        }

        std::expected<std::optional<Encoded>, MfError> Core::take_output() {
            MFT_OUTPUT_DATA_BUFFER output{};
            DWORD state = 0;
            if (!provides_samples_) {
                ComPtr<IMFMediaBuffer> buffer;
                output_sample_->GetBufferByIndex(0, &buffer);
                buffer->SetCurrentLength(0);
                output.pSample = output_sample_.Get();
            }
            const HRESULT status = transform_->ProcessOutput(0, 1, &output, &state);
            ComPtr<IMFSample> produced;
            if (provides_samples_)
                produced.Attach(output.pSample);
            else
                produced = output_sample_;
            if (output.pEvents)
                output.pEvents->Release();
            if (status == MF_E_TRANSFORM_NEED_MORE_INPUT)
                return std::optional<Encoded>{};
            if (FAILED(status))
                return failure("ProcessOutput", status);
            if (!produced)
                return std::optional<Encoded>{};
            ComPtr<IMFMediaBuffer> contiguous;
            HRESULT read = produced->ConvertToContiguousBuffer(&contiguous);
            if (FAILED(read))
                return failure("ConvertToContiguousBuffer", read);
            BYTE* bytes = nullptr;
            DWORD length = 0;
            read = contiguous->Lock(&bytes, nullptr, &length);
            if (FAILED(read))
                return failure("IMFMediaBuffer::Lock", read);
            std::vector<uint8_t> copy(bytes, bytes + length);
            contiguous->Unlock();
            if (copy.empty())
                return failure("Unexpected encoder output", MF_E_UNEXPECTED);
            const bool key = h264_has_idr(copy);
            if (key && !sequence_header_.empty() && !has_parameter_sets(copy))
                copy.insert(copy.begin(), sequence_header_.begin(), sequence_header_.end());
            return Encoded{webrtc::EncodedImageBuffer::Create(copy.data(), copy.size()), key};
        }

        std::expected<Encoded, MfError> Core::encode(const webrtc::I420BufferInterface& i420, bool force_key) {
            ensure_com_mta();
            if (!transform_)
                return failure("encoder closed", MF_E_SHUTDOWN);
            auto sample = upload(i420);
            if (!sample)
                return std::unexpected(sample.error());
            return encode_sample(*sample->Get(), force_key);
        }

        std::expected<Encoded, MfError> Core::encode_texture(const D3d11FrameBuffer& frame, bool force_key) {
            ensure_com_mta();
            if (!transform_ || !textures_)
                return failure("encoder closed", MF_E_SHUTDOWN);
            auto nv12 = textures_->convert(frame);
            if (!nv12)
                return failure("BGRA to NV12 video processor", nv12.error());
            auto sample = make_sample(*nv12->texture);
            if (!sample)
                return std::unexpected(sample.error());
            return encode_sample(*sample->Get(), force_key);
        }

        std::expected<Encoded, MfError> Core::encode_sample(IMFSample& sample, bool force_key) {
            if (force_key)
                set_optional("key frame", set_uint32(*codec_api_.Get(), CODECAPI_AVEncVideoForceKeyFrame, 1));
            bool fed = false;
            for (;;) {
                if (!fed && credits_ > 0) {
                    const HRESULT status = transform_->ProcessInput(0, &sample, 0);
                    if (FAILED(status))
                        return failure("ProcessInput", status);
                    fed = true;
                    --credits_;
                    ++frame_index_;
                }
                ComPtr<IMFMediaEvent> event;
                HRESULT status = events_->GetEvent(0, &event);
                if (FAILED(status))
                    return failure("GetEvent", status);
                MediaEventType type = MEUnknown;
                event->GetType(&type);
                HRESULT event_status = S_OK;
                event->GetStatus(&event_status);
                if (FAILED(event_status))
                    return failure("media event", event_status);
                if (type == METransformNeedInput) {
                    ++credits_;
                } else if (type == METransformHaveOutput) {
                    auto output = take_output();
                    if (!output)
                        return std::unexpected(output.error());
                    if (fed && *output)
                        return std::move(**output);
                } else if (type == MEError) {
                    return failure("MEError", E_FAIL);
                }
            }
        }

        class MfEncoder final : public webrtc::VideoEncoder {
        public:
            MfEncoder(std::shared_ptr<D3dDevice> d3d,
                      std::string name,
                      const webrtc::SdpVideoFormat& format,
                      std::shared_ptr<HardwareEncoding> hardware);
            ~MfEncoder() override;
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
                Encoding,
                Paused,
                Failed
            };
            int initialize(int width, int height);
            int fail(const std::string& operation, HRESULT status);
            int timed_out(const char* operation);
            void close();

            std::shared_ptr<D3dDevice> d3d_;
            const std::string name_;
            const bool main_profile_;
            const webrtc::H264PacketizationMode h264_mode_;
            std::shared_ptr<HardwareEncoding> hardware_;
            utils::DeadlineWorker worker_;
            std::shared_ptr<Core> core_;
            State state_{State::Closed};
            webrtc::VideoCodec codec_{};
            webrtc::EncodedImageCallback* callback_{};
            int width_{};
            int height_{};
            bool textures_{};
            uint32_t sent_{};
            uint32_t bitrate_{};
            double fps_{};
            webrtc::H264BitstreamParser parser_;
        };

        MfEncoder::MfEncoder(std::shared_ptr<D3dDevice> d3d,
                             std::string name,
                             const webrtc::SdpVideoFormat& format,
                             std::shared_ptr<HardwareEncoding> hardware)
            : d3d_(std::move(d3d))
            , name_(std::move(name))
            , main_profile_(main_profile(format))
            , h264_mode_(h264_packetization_mode(format).value_or(webrtc::H264PacketizationMode::SingleNalUnit))
            , hardware_(std::move(hardware)) {}
        MfEncoder::~MfEncoder() { close(); }

        void MfEncoder::close() {
            if (core_) {
                auto closed = worker_.run(kHardwareInitDeadline, [core = core_] {
                    core->shutdown();
                    return true;
                });
                if (!closed) {
                    hardware_->mark_broken("close timed out");
                    abandon_nvenc(std::move(core_));
                }
                core_.reset();
            }
        }

        int32_t MfEncoder::Release() {
            close();
            state_ = State::Closed;
            return WEBRTC_VIDEO_CODEC_OK;
        }

        int MfEncoder::fail(const std::string& operation, HRESULT status) {
            if (state_ != State::Failed) {
                std::ostringstream message;
                message << "Media Foundation H.264: " << operation << " (0x" << std::hex
                        << static_cast<uint32_t>(status) << "); falling back to software";
                RTC_LOG(LS_WARNING) << message.str();
            }
            if (device_fault(status))
                hardware_->mark_broken(operation.c_str());
            close();
            state_ = State::Failed;
            return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
        }

        int MfEncoder::timed_out(const char* operation) {
            RTC_LOG(LS_WARNING) << "Media Foundation H.264: " << operation << " timed out; falling back to software";
            hardware_->mark_broken(operation);
            abandon_nvenc(std::move(core_));
            core_.reset();
            state_ = State::Failed;
            return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
        }

        int MfEncoder::initialize(int width, int height) {
            close();
            core_ = std::make_shared<Core>(d3d_);
            const OpenParams params{main_profile_, width, height, std::max(1U, bitrate_), fps_, textures_};
            auto opened = worker_.run(kHardwareInitDeadline, [core = core_, params] { return core->open(params); });
            if (!opened)
                return timed_out("open");
            if (!*opened)
                return fail(opened->error().operation, opened->error().status);
            width_ = width;
            height_ = height;
            sent_ = 0;
            if (textures_)
                RTC_LOG(LS_INFO) << "Media Foundation H.264: encoding Direct3D 11 textures (zero-copy) at " << width
                                 << "x" << height;
            state_ = bitrate_ ? State::Encoding : State::Paused;
            return WEBRTC_VIDEO_CODEC_OK;
        }

        int MfEncoder::InitEncode(const webrtc::VideoCodec* codec, const Settings&) {
            Release();
            if (!codec || codec->codecType != webrtc::kVideoCodecH264 || codec->width < 2 || codec->height < 2 ||
                codec->width % 2 || codec->height % 2 || codec->maxFramerate == 0 ||
                codec->maxFramerate > std::numeric_limits<uint32_t>::max() / 1000 ||
                codec->startBitrate > std::numeric_limits<uint32_t>::max() / 1000 ||
                codec->maxBitrate > std::numeric_limits<uint32_t>::max() / 1000)
                return WEBRTC_VIDEO_CODEC_ERR_PARAMETER;
            if (codec->numberOfSimulcastStreams > 1)
                return WEBRTC_VIDEO_CODEC_ERR_SIMULCAST_PARAMETERS_NOT_SUPPORTED;
            if (hardware_->broken() || h264_mode_ != webrtc::H264PacketizationMode::NonInterleaved) {
                state_ = State::Failed;
                return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
            }
            codec_ = *codec;
            bitrate_ = codec_.startBitrate * 1000;
            if (codec_.maxBitrate)
                bitrate_ = std::min(bitrate_, codec_.maxBitrate * 1000);
            fps_ = codec_.maxFramerate;
            textures_ = false;
            return initialize(codec_.width, codec_.height);
        }

        int32_t MfEncoder::RegisterEncodeCompleteCallback(webrtc::EncodedImageCallback* callback) {
            callback_ = callback;
            return WEBRTC_VIDEO_CODEC_OK;
        }

        void MfEncoder::SetRates(const RateControlParameters& rates) {
            if (state_ == State::Closed || state_ == State::Failed)
                return;
            uint32_t bitrate = rates.bitrate.get_sum_bps();
            if (!bitrate) {
                bitrate_ = 0;
                state_ = State::Paused;
                return;
            }
            if (!std::isfinite(rates.framerate_fps) || rates.framerate_fps < 1 ||
                rates.framerate_fps > std::numeric_limits<uint32_t>::max() / 1000)
                return;
            if (codec_.maxBitrate)
                bitrate = std::min(bitrate, codec_.maxBitrate * 1000);
            if (state_ == State::Encoding && bitrate_ == bitrate)
                return;
            const bool resume = state_ == State::Paused;
            auto applied =
                worker_.run(kHardwareFrameDeadline, [core = core_, bitrate] { return core->set_bitrate(bitrate); });
            if (!applied) {
                timed_out("SetValue(MeanBitRate)");
                return;
            }
            if (!*applied) {
                fail(applied->error().operation, applied->error().status);
                return;
            }
            bitrate_ = bitrate;
            fps_ = rates.framerate_fps;
            if (resume)
                sent_ = 0;
            state_ = State::Encoding;
        }

        int32_t MfEncoder::Encode(const webrtc::VideoFrame& frame,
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
                return fail("Invalid input dimensions", E_INVALIDARG);
            const auto buffer = frame.video_frame_buffer();
            const auto* native = D3d11FrameBuffer::from(*buffer);
            const bool textures = native && native->device() == d3d_->device.Get();
            if (frame.width() != width_ || frame.height() != height_ || textures != textures_) {
                textures_ = textures;
                const int result = initialize(frame.width(), frame.height());
                if (result != WEBRTC_VIDEO_CODEC_OK)
                    return result;
            }
            webrtc::scoped_refptr<webrtc::I420BufferInterface> i420;
            if (!textures) {
                i420 = buffer->ToI420();
                if (!i420)
                    return fail("I420 conversion failed", E_INVALIDARG);
            }
            const bool requested_key =
                frame_types &&
                std::ranges::find(*frame_types, webrtc::VideoFrameType::kVideoFrameKey) != frame_types->end();
            const bool force_key = requested_key || sent_ == 0;
            const bool first = sent_ == 0;
            auto result =
                worker_.run(first ? kHardwareInitDeadline : kHardwareFrameDeadline,
                            [core = core_, i420, buffer, force_key] {
                                return i420 ? core->encode(*i420, force_key)
                                            : core->encode_texture(*D3d11FrameBuffer::from(*buffer), force_key);
                            });
            if (!result)
                return timed_out("encode");
            if (!*result)
                return fail(result->error().operation, result->error().status);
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
            h264_set_qp(parser_, encoded);
            const auto info = h264_codec_info(h264_mode_, key);
            const auto delivered = callback_->OnEncodedImage(encoded, &info);
            return delivered.error == webrtc::EncodedImageCallback::Result::OK ? WEBRTC_VIDEO_CODEC_OK
                                                                               : WEBRTC_VIDEO_CODEC_ERROR;
        }

        webrtc::VideoEncoder::EncoderInfo MfEncoder::GetEncoderInfo() const {
            EncoderInfo info;
            info.implementation_name = "MediaFoundation (" + name_ + ")";
            info.is_hardware_accelerated = true;
            info.supports_simulcast = false;
            info.supports_native_handle = false;
            info.requested_resolution_alignment = 2;
            info.apply_alignment_to_all_simulcast_layers = true;
            info.scaling_settings = ScalingSettings::kOff;
            info.preferred_pixel_formats = {webrtc::VideoFrameBuffer::Type::kI420};
            return info;
        }
    } // namespace

    std::unique_ptr<webrtc::VideoEncoder> create_mf_encoder(std::shared_ptr<D3dDevice> d3d,
                                                            std::string name,
                                                            const webrtc::SdpVideoFormat& format,
                                                            std::shared_ptr<HardwareEncoding> hardware) {
        return std::make_unique<MfEncoder>(std::move(d3d), std::move(name), format, std::move(hardware));
    }
} // namespace driscord::media::detail
