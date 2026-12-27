#include "hwvideo/backends.hpp"
#include "hwvideo/bitstream.hpp"
#include "hwvideo/frame_geometry.hpp"
#include "hwvideo/log.hpp"
#include "hwvideo/pixel_convert.hpp"
#include "hwvideo/platform/windows_d3d11.hpp"
#include "hwvideo/platform/windows_mf.hpp"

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
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace hwvideo {
    using Microsoft::WRL::ComPtr;

    namespace {
        constexpr int64_t kHundredNanosecondsPerSecond = 10'000'000;
        constexpr UINT32 kUnboundedGop = 0x7FFFFFFF;
        constexpr DWORD kMinimumOutputBuffer = 1 << 20;
        constexpr int kMaxEventsPerFrame = 256;

        UINT32 mf_max_bitrate(uint32_t bitrate) {
            return static_cast<UINT32>(
                std::min<uint64_t>(static_cast<uint64_t>(bitrate) * 5 / 4, std::numeric_limits<UINT32>::max()));
        }

        UINT32 mf_buffer_size(uint32_t bitrate) { return std::max<UINT32>(1U, bitrate / 16); }

        int64_t mf_frame_duration(double fps) {
            return static_cast<int64_t>(std::llround(kHundredNanosecondsPerSecond / clamp_encoder_fps(fps)));
        }

        // Strict whitelist for true GPU/device loss (consistent with NVENC and VA-API).
        bool is_mf_device_lost(HRESULT status, ID3D11Device* device = nullptr) {
            if (device && FAILED(device->GetDeviceRemovedReason()))
                return true;
            switch (status) {
                case DXGI_ERROR_DEVICE_REMOVED:
                case DXGI_ERROR_DEVICE_RESET:
                case DXGI_ERROR_DEVICE_HUNG:
                case DXGI_ERROR_DRIVER_INTERNAL_ERROR:
                case MF_E_DXGI_DEVICE_NOT_INITIALIZED:
                case MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED:
                    return true;
                default:
                    return false;
            }
        }

        std::unexpected<EncoderFault> failure(const char* operation, HRESULT status, ID3D11Device* device = nullptr) {
            std::ostringstream message;
            message << operation << " (0x" << std::hex << static_cast<uint32_t>(status) << ")";
            return std::unexpected(is_mf_device_lost(status, device) ? EncoderFault::device(message.str())
                                                                     : EncoderFault::config(message.str()));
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
                HWVIDEO_LOG_INFO() << message.str();
            }
        }

        UINT32 mf_primaries(int primaries) {
            switch (primaries) {
                case 1:
                    return MFVideoPrimaries_BT709;
                case 5:
                    return MFVideoPrimaries_BT470_2_SysBG;
                case 6:
                    return MFVideoPrimaries_SMPTE170M;
                case 9:
                    return MFVideoPrimaries_BT2020;
                default:
                    return MFVideoPrimaries_Unknown;
            }
        }

        UINT32 mf_transfer(int transfer) {
            switch (transfer) {
                case 1:
                case 6:
                    return MFVideoTransFunc_709;
                case 4:
                    return MFVideoTransFunc_22;
                case 13:
                    return MFVideoTransFunc_sRGB;
                default:
                    return MFVideoTransFunc_Unknown;
            }
        }

        UINT32 mf_matrix(int matrix) {
            switch (matrix) {
                case 1:
                    return MFVideoTransferMatrix_BT709;
                case 5:
                case 6:
                    return MFVideoTransferMatrix_BT601;
                case 9:
                    return MFVideoTransferMatrix_BT2020_10;
                default:
                    return MFVideoTransferMatrix_Unknown;
            }
        }

        HRESULT describe_video(IMFMediaType& type, const GUID& subtype, const EncoderSettings& params) {
            HRESULT hr = type.SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
            if (SUCCEEDED(hr))
                hr = type.SetGUID(MF_MT_SUBTYPE, subtype);
            if (SUCCEEDED(hr))
                hr = MFSetAttributeSize(&type, MF_MT_FRAME_SIZE, params.width, params.height);
            if (SUCCEEDED(hr))
                hr = MFSetAttributeRatio(&type, MF_MT_FRAME_RATE, fps_to_millihz(params.fps), 1000);
            if (SUCCEEDED(hr))
                hr = MFSetAttributeRatio(&type, MF_MT_PIXEL_ASPECT_RATIO, 1, 1);
            if (SUCCEEDED(hr))
                hr = type.SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
            if (SUCCEEDED(hr))
                hr = type.SetUINT32(MF_MT_VIDEO_PRIMARIES, mf_primaries(params.colour.primaries));
            if (SUCCEEDED(hr))
                hr = type.SetUINT32(MF_MT_TRANSFER_FUNCTION, mf_transfer(params.colour.transfer));
            if (SUCCEEDED(hr))
                hr = type.SetUINT32(MF_MT_YUV_MATRIX, mf_matrix(params.colour.matrix));
            if (SUCCEEDED(hr))
                hr = type.SetUINT32(MF_MT_VIDEO_NOMINAL_RANGE,
                                    params.colour.full_range ? MFNominalRange_0_255 : MFNominalRange_16_235);
            return hr;
        }

        class MfBackend final : public EncoderBackend {
        public:
            MfBackend(std::shared_ptr<D3dDevice> d3d, std::string mft_name);
            ~MfBackend() override;
            MfBackend(const MfBackend&) = delete;
            MfBackend& operator=(const MfBackend&) = delete;
            bool native_input(const FrameInput& frame) const override;
            bool deliver_later(EncodedOutput output) override;
            std::expected<void, EncoderFault> open(const EncoderSettings& params) override;
            std::expected<EncodedPacket, EncoderFault>
            encode(const FrameInput& frame, uint32_t rtp_timestamp, bool key) override;
            std::expected<RateChange, EncoderFault> set_rates(uint32_t bitrate, double fps) override;
            void close() override;
            std::string name() const override;
            bool trusted_rate_control() const override;

        private:
            std::expected<EncodedPacket, EncoderFault> encode_i420(const I420FrameView& i420, bool force_key);
            std::expected<EncodedPacket, EncoderFault> encode_native(ID3D11Texture2D& texture, bool force_key);
            std::expected<EncodedPacket, EncoderFault> encode_sample(IMFSample& sample, bool force_key);
            std::expected<ComPtr<IMFSample>, EncoderFault> make_sample(ID3D11Texture2D& texture);
            std::expected<void, EncoderFault> create_textures(int width, int height);
            std::expected<void, EncoderFault> negotiate(const EncoderSettings& params);
            std::expected<ComPtr<IMFSample>, EncoderFault> upload(const I420FrameView& i420);
            std::expected<std::optional<EncodedPacket>, EncoderFault> take_output();

            std::shared_ptr<D3dDevice> d3d_;
            std::string mft_name_;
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
            ComPtr<IMFSample> output_sample_;
            std::vector<uint8_t> sequence_header_;
            bool provides_samples_{};
            int width_{};
            int height_{};
            uint32_t negotiated_fps_millihz_{};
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

        bool MfBackend::native_input(const FrameInput& frame) const {
            return frame.native.kind == NativeFrameKind::D3d11Texture && frame.native.handle != nullptr && d3d_ != nullptr;
        }

        std::string MfBackend::name() const { return "MediaFoundation (" + mft_name_ + ")"; }

        bool MfBackend::trusted_rate_control() const { return false; }

        void MfBackend::close() {
            detail::ensure_com_mta();
            output_sample_.Reset();
            for (auto& texture : ring_) texture.Reset();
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
            auto staging = detail::create_nv12_texture(
                *d3d_->device.Get(), width, height, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_WRITE);
            if (!staging)
                return failure("CreateTexture2D(staging)", staging.error(), d3d_->device.Get());
            staging_ = std::move(*staging);
            constexpr std::array<UINT, 3> binds{D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET,
                                                D3D11_BIND_SHADER_RESOURCE,
                                                0};
            for (auto& texture : ring_) {
                HRESULT status = E_FAIL;
                for (const UINT bind : binds) {
                    auto created =
                        detail::create_nv12_texture(*d3d_->device.Get(), width, height, D3D11_USAGE_DEFAULT, bind, 0);
                    if (created) {
                        texture = std::move(*created);
                        status = S_OK;
                        break;
                    }
                    status = created.error();
                }
                if (FAILED(status))
                    return failure("CreateTexture2D(input)", status, d3d_->device.Get());
            }
            return {};
        }

        std::expected<void, EncoderFault> MfBackend::negotiate(const EncoderSettings& params) {
            ComPtr<IMFMediaType> output;
            HRESULT status = MFCreateMediaType(&output);
            if (FAILED(status))
                return failure("MFCreateMediaType", status);
            status = describe_video(*output.Get(), MFVideoFormat_H264, params);
            if (FAILED(status))
                return failure("describe_video(output)", status);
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
            status = describe_video(*input.Get(), MFVideoFormat_NV12, params);
            if (FAILED(status))
                return failure("describe_video(input)", status);
            status = transform_->SetInputType(0, input.Get(), 0);
            if (FAILED(status))
                return failure("SetInputType", status);
            return {};
        }

        std::expected<void, EncoderFault> MfBackend::open(const EncoderSettings& params) {
            detail::ensure_com_mta();
            close();
            if (!valid_encoder_settings(params))
                return std::unexpected(EncoderFault::config("Invalid Media Foundation encoder settings"));
            if (params.codec != VideoCodec::H264)
                return failure("hardware H.264 MFT", MF_E_INVALIDMEDIATYPE);
            native_ = params.native;
            bitrate_ = params.bitrate;
            width_ = params.width;
            height_ = params.height;
            negotiated_fps_millihz_ = fps_to_millihz(params.fps);
            frame_duration_ = mf_frame_duration(params.fps);
            next_sample_time_ = 0;
            frame_index_ = 0;
            auto candidates = detail::hardware_h264_activates(d3d_->luid);
            if (candidates.empty())
                return failure("hardware H.264 MFT", MF_E_TOPO_CODEC_NOT_FOUND);
            HRESULT status = MF_E_TOPO_CODEC_NOT_FOUND;
            for (auto& candidate : candidates) {
                status = candidate->ActivateObject(IID_PPV_ARGS(&transform_));
                if (SUCCEEDED(status)) {
                    mft_name_ = detail::activate_friendly_name(candidate.Get(), mft_name_);
                    activate_ = std::move(candidate);
                    break;
                }
                candidate->ShutdownObject();
                transform_.Reset();
            }
            if (FAILED(status))
                return failure("ActivateObject", status, d3d_->device.Get());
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
                    if (size > kMaxBitstreamBytes)
                        return failure("Oversized sequence header", MF_E_UNEXPECTED);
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
            detail::ensure_com_mta();
            if (fps_to_millihz(fps) != negotiated_fps_millihz_)
                return RateChange::NeedsReopen;
            frame_duration_ = mf_frame_duration(fps);
            if (bitrate == bitrate_)
                return RateChange::Applied;
            if (!codec_api_)
                return RateChange::NeedsReopen;
            const HRESULT status = set_uint32(*codec_api_.Get(), CODECAPI_AVEncCommonMeanBitRate, bitrate);
            if (FAILED(status))
                return failure("SetValue(MeanBitRate)", status, d3d_->device.Get());
            set_optional("max bitrate",
                         set_uint32(*codec_api_.Get(), CODECAPI_AVEncCommonMaxBitRate, mf_max_bitrate(bitrate)));
            set_optional("buffer size",
                         set_uint32(*codec_api_.Get(), CODECAPI_AVEncCommonBufferSize, mf_buffer_size(bitrate)));
            bitrate_ = bitrate;
            return RateChange::Applied;
        }

        std::expected<ComPtr<IMFSample>, EncoderFault> MfBackend::upload(const I420FrameView& i420) {
            if (i420.width != width_ || i420.height != height_)
                return failure("I420 dimensions mismatch", E_INVALIDARG);
            D3D11_MAPPED_SUBRESOURCE mapped{};
            HRESULT status = context_->Map(staging_.Get(), 0, D3D11_MAP_WRITE, 0, &mapped);
            if (FAILED(status))
                return failure("Map", status);
            if (!mapped.pData || mapped.RowPitch < static_cast<UINT>(width_) ||
                mapped.RowPitch > static_cast<UINT>(std::numeric_limits<int>::max())) {
                context_->Unmap(staging_.Get(), 0);
                return failure("Invalid staging pitch", E_INVALIDARG);
            }
            auto* y = static_cast<uint8_t*>(mapped.pData);
            const bool converted = i420_to_nv12(
                i420,
                y,
                static_cast<int>(mapped.RowPitch),
                y + static_cast<size_t>(mapped.RowPitch) * static_cast<size_t>(height_),
                static_cast<int>(mapped.RowPitch));
            context_->Unmap(staging_.Get(), 0);
            if (!converted)
                return failure("i420_to_nv12", E_INVALIDARG);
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

        std::expected<std::optional<EncodedPacket>, EncoderFault> MfBackend::take_output() {
            MFT_OUTPUT_DATA_BUFFER output{};
            DWORD state = 0;
            if (!provides_samples_) {
                ComPtr<IMFMediaBuffer> buffer;
                HRESULT reset = output_sample_->GetBufferByIndex(0, &buffer);
                if (SUCCEEDED(reset))
                    reset = buffer->SetCurrentLength(0);
                if (FAILED(reset))
                    return failure("Reset output buffer", reset);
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
                return std::optional<EncodedPacket>{};
            if (FAILED(status))
                return failure("ProcessOutput", status, d3d_->device.Get());
            if (!produced)
                return std::optional<EncodedPacket>{};
            ComPtr<IMFMediaBuffer> contiguous;
            HRESULT read = produced->ConvertToContiguousBuffer(&contiguous);
            if (FAILED(read))
                return failure("ConvertToContiguousBuffer", read);
            BYTE* bytes = nullptr;
            DWORD length = 0;
            read = contiguous->Lock(&bytes, nullptr, &length);
            if (FAILED(read))
                return failure("IMFMediaBuffer::Lock", read);
            struct Unlock {
                IMFMediaBuffer* buffer;
                ~Unlock() { buffer->Unlock(); }
            } unlock{contiguous.Get()};
            if (!bytes || !length || length > kMaxBitstreamBytes)
                return failure("Unexpected encoder output", MF_E_UNEXPECTED);
            const std::span<const uint8_t> payload(bytes, length);
            const bool key = h264_has_idr(payload);
            const size_t header =
                key && !sequence_header_.empty() && !h264_has_sps(payload) ? sequence_header_.size() : 0;
            if (header > kMaxBitstreamBytes - payload.size())
                return failure("Oversized encoder output", MF_E_UNEXPECTED);
            std::vector<uint8_t> packet_bytes;
            packet_bytes.reserve(header + payload.size());
            if (header)
                packet_bytes.insert(packet_bytes.end(), sequence_header_.begin(), sequence_header_.end());
            packet_bytes.insert(packet_bytes.end(), payload.begin(), payload.end());
            return EncodedPacket{std::move(packet_bytes), key};
        }

        std::expected<EncodedPacket, EncoderFault> MfBackend::encode(const FrameInput& frame, uint32_t, bool key) {
            if (native_) {
                if (!frame.native.valid() || frame.native.kind != NativeFrameKind::D3d11Texture)
                    return failure("Not a Direct3D 11 frame", E_INVALIDARG);
                return encode_native(*static_cast<ID3D11Texture2D*>(const_cast<void*>(frame.native.handle)), key);
            }
            const auto host_kind = select_host_frame(frame);
            if (host_kind == HostFrameKind::None || host_kind == HostFrameKind::Ambiguous || frame.width != width_ ||
                frame.height != height_)
                return failure("Invalid or ambiguous host frame", E_INVALIDARG);
            if (host_kind == HostFrameKind::I420)
                return encode_i420(*frame.i420, key);

            std::optional<ColorMatrix> bgra_matrix;
            if (host_kind == HostFrameKind::Bgra) {
                bgra_matrix = color_matrix_from_encoder_colour(frame.colour);
                if (!bgra_matrix)
                    return failure("Unsupported color matrix for BGRA->NV12", E_INVALIDARG);
            }
            detail::ensure_com_mta();
            if (!transform_)
                return failure("encoder closed", MF_E_SHUTDOWN);
            D3D11_MAPPED_SUBRESOURCE mapped{};
            HRESULT status = context_->Map(staging_.Get(), 0, D3D11_MAP_WRITE, 0, &mapped);
            if (FAILED(status))
                return failure("Map", status);
            if (!mapped.pData || mapped.RowPitch < static_cast<UINT>(width_) ||
                mapped.RowPitch > static_cast<UINT>(std::numeric_limits<int>::max())) {
                context_->Unmap(staging_.Get(), 0);
                return failure("Invalid staging pitch", E_INVALIDARG);
            }
            auto* y = static_cast<uint8_t*>(mapped.pData);
            auto* uv = y + static_cast<size_t>(mapped.RowPitch) * static_cast<size_t>(height_);
            bool converted = false;
            if (host_kind == HostFrameKind::Nv12) {
                converted = nv12_copy(*frame.nv12, y, static_cast<int>(mapped.RowPitch), uv,
                                      static_cast<int>(mapped.RowPitch));
            } else {
                const auto& b = *frame.bgra;
                converted = rgb32_to_nv12(b.is_rgba ? PixelFormat::Rgba : PixelFormat::Bgra,
                                          *bgra_matrix,
                                          b.data,
                                          b.stride,
                                          y,
                                          static_cast<int>(mapped.RowPitch),
                                          uv,
                                          static_cast<int>(mapped.RowPitch),
                                          b.width,
                                          b.height);
            }
            context_->Unmap(staging_.Get(), 0);
            if (!converted)
                return failure("NV12/BGRA upload conversion", E_INVALIDARG);
            auto& texture = ring_[static_cast<size_t>(frame_index_) % ring_.size()];
            context_->CopyResource(texture.Get(), staging_.Get());
            auto sample = make_sample(*texture.Get());
            if (!sample)
                return std::unexpected(sample.error());
            return encode_sample(*sample->Get(), key);
        }

        std::expected<EncodedPacket, EncoderFault> MfBackend::encode_i420(const I420FrameView& i420, bool force_key) {
            detail::ensure_com_mta();
            if (!transform_)
                return failure("encoder closed", MF_E_SHUTDOWN);
            auto sample = upload(i420);
            if (!sample)
                return std::unexpected(sample.error());
            return encode_sample(*sample->Get(), force_key);
        }

        std::expected<EncodedPacket, EncoderFault> MfBackend::encode_native(ID3D11Texture2D& texture, bool force_key) {
            detail::ensure_com_mta();
            if (!transform_)
                return failure("encoder closed", MF_E_SHUTDOWN);
            auto sample = make_sample(texture);
            if (!sample)
                return std::unexpected(sample.error());
            return encode_sample(*sample->Get(), force_key);
        }

        std::expected<EncodedPacket, EncoderFault> MfBackend::encode_sample(IMFSample& sample, bool force_key) {
            if (force_key && codec_api_)
                set_optional("key frame", set_uint32(*codec_api_.Get(), CODECAPI_AVEncVideoForceKeyFrame, 1));
            bool fed = false;
            for (int iteration = 0; iteration < kMaxEventsPerFrame; ++iteration) {
                if (!fed && credits_ > 0) {
                    const HRESULT status = transform_->ProcessInput(0, &sample, 0);
                    if (FAILED(status))
                        return failure("ProcessInput", status, d3d_->device.Get());
                    fed = true;
                    --credits_;
                    ++frame_index_;
                    next_sample_time_ += frame_duration_;
                }
                ComPtr<IMFMediaEvent> event;
                HRESULT status = events_->GetEvent(0, &event);
                if (FAILED(status))
                    return failure("GetEvent", status, d3d_->device.Get());
                MediaEventType type = MEUnknown;
                event->GetType(&type);
                HRESULT event_status = S_OK;
                event->GetStatus(&event_status);
                if (FAILED(event_status))
                    return failure("media event", event_status, d3d_->device.Get());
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
            return failure("Media Foundation event loop limit exceeded", E_FAIL);
        }
    } // namespace

    std::shared_ptr<EncoderBackend> create_mf_backend(std::shared_ptr<D3dDevice> d3d, std::string mft_name) {
        if (!d3d)
            return nullptr;
        return std::make_shared<MfBackend>(std::move(d3d), std::move(mft_name));
    }

} // namespace hwvideo
