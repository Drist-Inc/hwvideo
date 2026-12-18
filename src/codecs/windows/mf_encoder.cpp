#include "media/video/codecs/windows/mf_encoder.hpp"
#include "media/media_config.hpp"
#include "media/video/codecs/h264_bitstream.hpp"
#include "media/video/codecs/hardware_encoder.hpp"
#include "media/video/codecs/windows/hardware_adapter.hpp"
#include "media/video/gpu/windows/d3d11_device.hpp"
#include "media/video/gpu/windows/d3d11_frame_buffer.hpp"

#include "api/video/i420_buffer.h"
#include "common_video/h264/h264_common.h"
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

        UINT32 mf_max_bitrate(uint32_t bitrate) {
            return static_cast<UINT32>(
                std::min<uint64_t>(static_cast<uint64_t>(bitrate) * 5 / 4, std::numeric_limits<UINT32>::max()));
        }

        UINT32 mf_buffer_size(uint32_t bitrate) {
            // CODECAPI_AVEncCommonBufferSize is in bytes; bitrate / 16 is ~500 ms.
            return std::max<UINT32>(1U, bitrate / 16);
        }

        int64_t mf_frame_duration(double fps) {
            return static_cast<int64_t>(std::llround(kHundredNanosecondsPerSecond / std::max(1.0, fps)));
        }

        bool device_fault(HRESULT status) {
            return status != E_OUTOFMEMORY && status != E_INVALIDARG && status != MF_E_INVALIDMEDIATYPE &&
                   status != MF_E_UNSUPPORTED_FORMAT && status != MF_E_UNSUPPORTED_RATE &&
                   status != MF_E_UNSUPPORTED_D3D_TYPE;
        }

        std::unexpected<EncoderFault> failure(const char* operation, HRESULT status) {
            std::ostringstream message;
            message << operation << " (0x" << std::hex << static_cast<uint32_t>(status) << ")";
            return std::unexpected(EncoderFault{message.str(), device_fault(status)});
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

        HRESULT describe_video(IMFMediaType& type, const GUID& subtype, const EncoderSettings& params) {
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

        class MfBackend final : public EncoderBackend {
        public:
            MfBackend(std::shared_ptr<D3dDevice> d3d, std::string mft_name);
            ~MfBackend() override;
            MfBackend(const MfBackend&) = delete;
            MfBackend& operator=(const MfBackend&) = delete;
            bool native_input(const webrtc::VideoFrameBuffer& buffer) const override;
            bool deliver_later(EncodedOutput output) override;
            std::expected<void, EncoderFault> open(const EncoderSettings& params) override;
            std::expected<EncodedFrame, EncoderFault>
            encode(const webrtc::VideoFrameBuffer& buffer, uint32_t rtp_timestamp, bool key) override;
            std::expected<RateChange, EncoderFault> set_rates(uint32_t bitrate, double fps) override;
            void close() override;
            std::string name() const override;
            bool trusted_rate_control() const override;

        private:
            std::expected<EncodedFrame, EncoderFault> encode_i420(const webrtc::I420BufferInterface& i420,
                                                                  bool force_key);
            std::expected<EncodedFrame, EncoderFault> encode_texture(const D3d11FrameBuffer& frame, bool force_key);
            std::expected<EncodedFrame, EncoderFault> encode_sample(IMFSample& sample, bool force_key);
            std::expected<ComPtr<IMFSample>, EncoderFault> make_sample(ID3D11Texture2D& texture);
            std::expected<void, EncoderFault> create_textures(int width, int height);
            std::expected<void, EncoderFault> negotiate(const EncoderSettings& params);
            std::expected<ComPtr<IMFSample>, EncoderFault> upload(const webrtc::I420BufferInterface& i420);
            std::expected<std::optional<EncodedFrame>, EncoderFault> take_output();

            std::shared_ptr<D3dDevice> d3d_;
            const std::string mft_name_;
            bool native_{};
            uint32_t bitrate_{};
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
            int64_t next_sample_time_{};
            int64_t frame_index_{};
        };

        MfBackend::MfBackend(std::shared_ptr<D3dDevice> d3d, std::string mft_name)
            : d3d_(std::move(d3d))
            , mft_name_(std::move(mft_name)) {}
        MfBackend::~MfBackend() { close(); }

        bool MfBackend::deliver_later(EncodedOutput) { return false; }

        bool MfBackend::native_input(const webrtc::VideoFrameBuffer& buffer) const {
            const auto* native = D3d11FrameBuffer::from(buffer);
            return native && native->device() == d3d_->device.Get();
        }

        std::string MfBackend::name() const { return "MediaFoundation (" + mft_name_ + ")"; }

        bool MfBackend::trusted_rate_control() const { return false; }

        void MfBackend::close() {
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

        std::expected<void, EncoderFault> MfBackend::create_textures(int width, int height) {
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

        std::expected<void, EncoderFault> MfBackend::negotiate(const EncoderSettings& params) {
            ComPtr<IMFMediaType> output;
            HRESULT status = MFCreateMediaType(&output);
            if (FAILED(status))
                return failure("MFCreateMediaType", status);
            describe_video(*output.Get(), MFVideoFormat_H264, params);
            output->SetUINT32(MF_MT_AVG_BITRATE, params.bitrate);
            output->SetUINT32(MF_MT_MPEG2_PROFILE,
                              params.h264_main ? eAVEncH264VProfile_Main : eAVEncH264VProfile_Base);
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

        std::expected<void, EncoderFault> MfBackend::open(const EncoderSettings& params) {
            ensure_com_mta();
            close();
            if (params.codec != VideoCodec::H264)
                return failure("hardware H.264 MFT", MF_E_INVALIDMEDIATYPE);
            native_ = params.native;
            bitrate_ = params.bitrate;
            width_ = params.width;
            height_ = params.height;
            frame_duration_ = mf_frame_duration(params.fps);
            next_sample_time_ = 0;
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
                set_optional(
                    "max bitrate",
                    set_uint32(*codec_api_.Get(), CODECAPI_AVEncCommonMaxBitRate, mf_max_bitrate(params.bitrate)));
                set_optional(
                    "buffer size",
                    set_uint32(*codec_api_.Get(), CODECAPI_AVEncCommonBufferSize, mf_buffer_size(params.bitrate)));
                set_optional("B pictures", set_uint32(*codec_api_.Get(), CODECAPI_AVEncMPVDefaultBPictureCount, 0));
                set_optional("GOP size", set_uint32(*codec_api_.Get(), CODECAPI_AVEncMPVGOPSize, kUnboundedGop));
                set_optional("CABAC", set_boolean(*codec_api_.Get(), CODECAPI_AVEncH264CABACEnable, params.h264_main));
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
            if (params.native) {
                d3d_->device->GetImmediateContext(&context_);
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

        std::expected<RateChange, EncoderFault> MfBackend::set_rates(uint32_t bitrate, double fps) {
            ensure_com_mta();
            frame_duration_ = mf_frame_duration(fps);
            if (!codec_api_ || bitrate == bitrate_)
                return RateChange::Applied;
            const HRESULT status = set_uint32(*codec_api_.Get(), CODECAPI_AVEncCommonMeanBitRate, bitrate);
            if (FAILED(status))
                return failure("SetValue(MeanBitRate)", status);
            set_optional("max bitrate",
                         set_uint32(*codec_api_.Get(), CODECAPI_AVEncCommonMaxBitRate, mf_max_bitrate(bitrate)));
            set_optional("buffer size",
                         set_uint32(*codec_api_.Get(), CODECAPI_AVEncCommonBufferSize, mf_buffer_size(bitrate)));
            bitrate_ = bitrate;
            return RateChange::Applied;
        }

        std::expected<ComPtr<IMFSample>, EncoderFault> MfBackend::upload(const webrtc::I420BufferInterface& i420) {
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

        std::expected<ComPtr<IMFSample>, EncoderFault> MfBackend::make_sample(ID3D11Texture2D& texture) {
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
                status = sample->SetSampleTime(next_sample_time_);
            if (SUCCEEDED(status))
                status = sample->SetSampleDuration(frame_duration_);
            if (FAILED(status))
                return failure("IMFSample", status);
            return sample;
        }

        std::expected<std::optional<EncodedFrame>, EncoderFault> MfBackend::take_output() {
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
                return std::optional<EncodedFrame>{};
            if (FAILED(status))
                return failure("ProcessOutput", status);
            if (!produced)
                return std::optional<EncodedFrame>{};
            ComPtr<IMFMediaBuffer> contiguous;
            HRESULT read = produced->ConvertToContiguousBuffer(&contiguous);
            if (FAILED(read))
                return failure("ConvertToContiguousBuffer", read);
            BYTE* bytes = nullptr;
            DWORD length = 0;
            read = contiguous->Lock(&bytes, nullptr, &length);
            if (FAILED(read))
                return failure("IMFMediaBuffer::Lock", read);
            const std::span<const uint8_t> payload(bytes, length);
            if (payload.empty()) {
                contiguous->Unlock();
                return failure("Unexpected encoder output", MF_E_UNEXPECTED);
            }
            const bool key = h264_has_idr(payload);
            const size_t header =
                key && !sequence_header_.empty() && !has_parameter_sets(payload) ? sequence_header_.size() : 0;
            auto image = webrtc::EncodedImageBuffer::Create(header + payload.size());
            if (header)
                std::memcpy(image->data(), sequence_header_.data(), header);
            std::memcpy(image->data() + header, payload.data(), payload.size());
            contiguous->Unlock();
            return EncodedFrame{std::move(image), key};
        }

        std::expected<EncodedFrame, EncoderFault>
        MfBackend::encode(const webrtc::VideoFrameBuffer& buffer, uint32_t, bool key) {
            if (native_) {
                const auto* frame = D3d11FrameBuffer::from(buffer);
                if (!frame)
                    return failure("Not a Direct3D 11 frame", E_INVALIDARG);
                return encode_texture(*frame, key);
            }
            const auto* i420 = buffer.GetI420();
            if (!i420)
                return failure("Not an I420 frame", E_INVALIDARG);
            return encode_i420(*i420, key);
        }

        std::expected<EncodedFrame, EncoderFault> MfBackend::encode_i420(const webrtc::I420BufferInterface& i420,
                                                                         bool force_key) {
            ensure_com_mta();
            if (!transform_)
                return failure("encoder closed", MF_E_SHUTDOWN);
            auto sample = upload(i420);
            if (!sample)
                return std::unexpected(sample.error());
            return encode_sample(*sample->Get(), force_key);
        }

        std::expected<EncodedFrame, EncoderFault> MfBackend::encode_texture(const D3d11FrameBuffer& frame,
                                                                            bool force_key) {
            ensure_com_mta();
            if (!transform_)
                return failure("encoder closed", MF_E_SHUTDOWN);
            auto shared = frame.shared_nv12();
            if (!shared)
                return failure("Shared BGRA to NV12 video processor", shared.error());
            if (*shared) {
                auto sample = make_sample(*(*shared)->texture.Get());
                if (!sample)
                    return std::unexpected(sample.error());
                return encode_sample(*sample->Get(), force_key);
            }
            if (!textures_) {
                textures_ = std::make_unique<D3d11EncoderInput>(d3d_, width_, height_);
                if (auto created = textures_->create(); !created) {
                    textures_.reset();
                    return failure("NV12 texture ring", created.error());
                }
            }
            auto nv12 = textures_->convert(frame);
            if (!nv12)
                return failure("BGRA to NV12 video processor", nv12.error());
            auto sample = make_sample(*nv12->texture);
            if (!sample)
                return std::unexpected(sample.error());
            return encode_sample(*sample->Get(), force_key);
        }

        std::expected<EncodedFrame, EncoderFault> MfBackend::encode_sample(IMFSample& sample, bool force_key) {
            if (force_key && codec_api_)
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
                    next_sample_time_ += frame_duration_;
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
    } // namespace

    std::unique_ptr<webrtc::VideoEncoder> create_mf_encoder(std::shared_ptr<D3dDevice> d3d,
                                                            std::string name,
                                                            const webrtc::SdpVideoFormat& format,
                                                            std::shared_ptr<HardwareEncoding> hardware) {
        return create_hardware_encoder(format, std::move(hardware), [d3d, name] {
            return std::make_shared<MfBackend>(d3d, name);
        });
    }
} // namespace driscord::media::detail
