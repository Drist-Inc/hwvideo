#include "hwvideo/backends.hpp"
#include "hwvideo/bitstream.hpp"
#include "hwvideo/frame_geometry.hpp"
#include "hwvideo/log.hpp"
#include "hwvideo/nvenc_api.hpp"
#include "hwvideo/pixel_convert.hpp"

#if defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC

#if defined(_WIN32)
#include "hwvideo/platform/windows_d3d11.hpp"
#include <format>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace hwvideo {
    namespace {
        constexpr bool nvenc_rc_is_trusted() {
#if defined(_WIN32)
            return true;
#else
            return false;
#endif
        }

        EncoderFault driver_error(std::string operation, int status) {
            auto msg = std::move(operation) + " (" + std::to_string(status) + ")";
            return status == NV_ENC_ERR_DEVICE_NOT_EXIST ? EncoderFault::device(std::move(msg))
                                                         : EncoderFault::config(std::move(msg));
        }

        void* native_device(const std::shared_ptr<D3dDevice>& d3d) {
#if defined(_WIN32)
            return d3d ? d3d->device.Get() : nullptr;
#else
            (void) d3d;
            return nullptr;
#endif
        }

        bool supports_native_frame(const FrameInput& frame, const std::shared_ptr<D3dDevice>& d3d, int ordinal) {
#if defined(_WIN32)
            (void) ordinal;
            return frame.native.kind == NativeFrameKind::D3d11Texture && frame.native.handle != nullptr && d3d != nullptr;
#elif defined(__linux__)
            (void) d3d;
            return frame.native.kind == NativeFrameKind::CudaNv12 && frame.native.handle != nullptr &&
                   frame.native.device_ordinal == ordinal && frame.width > 0 &&
                   frame.native.pitch >= static_cast<uint32_t>(frame.width) && frame.native.pitch % 4 == 0;
#else
            (void) frame;
            (void) d3d;
            (void) ordinal;
            return false;
#endif
        }

        const GUID& codec_guid(VideoCodec codec) {
            switch (codec) {
                case VideoCodec::Av1:
                    return NV_ENC_CODEC_AV1_GUID;
                case VideoCodec::H264:
                    return NV_ENC_CODEC_H264_GUID;
            }
            HWVIDEO_LOG_ERROR() << "codec_guid: no codec " << static_cast<int>(codec);
            return NV_ENC_CODEC_AV1_GUID;
        }

        void configure_av1(NV_ENC_CONFIG& config, const EncoderSettings& params, bool multiple_refs) {
            config.profileGUID = NV_ENC_AV1_PROFILE_MAIN_GUID;
            auto& av1 = config.encodeCodecConfig.av1Config;
            av1 = {};
            av1.level = NV_ENC_LEVEL_AV1_AUTOSELECT;
            av1.chromaFormatIDC = 1;
            av1.inputBitDepth = NV_ENC_BIT_DEPTH_8;
            av1.outputBitDepth = NV_ENC_BIT_DEPTH_8;
            av1.colorPrimaries = static_cast<NV_ENC_VUI_COLOR_PRIMARIES>(params.colour.primaries);
            av1.transferCharacteristics = static_cast<NV_ENC_VUI_TRANSFER_CHARACTERISTIC>(params.colour.transfer);
            av1.matrixCoefficients = static_cast<NV_ENC_VUI_MATRIX_COEFFS>(params.colour.matrix);
            av1.colorRange = params.colour.full_range ? 1 : 0;
            av1.idrPeriod = NVENC_INFINITE_GOPLENGTH;
            av1.repeatSeqHdr = 1;
            av1.maxNumRefFramesInDPB = multiple_refs ? 2 : 1;
            av1.numFwdRefs = multiple_refs ? NV_ENC_NUM_REF_FRAMES_2 : NV_ENC_NUM_REF_FRAMES_1;
            av1.numBwdRefs = NV_ENC_NUM_REF_FRAMES_1;
        }

        void configure_h264(NV_ENC_CONFIG& config, const EncoderSettings& params, bool multiple_refs) {
            config.profileGUID = params.h264_main ? NV_ENC_H264_PROFILE_MAIN_GUID : NV_ENC_H264_PROFILE_BASELINE_GUID;
            auto& h264 = config.encodeCodecConfig.h264Config;
            h264 = {};
            h264.level = NV_ENC_LEVEL_AUTOSELECT;
            h264.chromaFormatIDC = 1;
            h264.inputBitDepth = NV_ENC_BIT_DEPTH_8;
            h264.outputBitDepth = NV_ENC_BIT_DEPTH_8;
            h264.entropyCodingMode =
                params.h264_main ? NV_ENC_H264_ENTROPY_CODING_MODE_CABAC : NV_ENC_H264_ENTROPY_CODING_MODE_CAVLC;
            h264.idrPeriod = NVENC_INFINITE_GOPLENGTH;
            h264.repeatSPSPPS = 1;
            h264.maxNumRefFrames = multiple_refs ? 2 : 1;
            h264.numRefL0 = multiple_refs ? NV_ENC_NUM_REF_FRAMES_2 : NV_ENC_NUM_REF_FRAMES_1;
            auto& vui = h264.h264VUIParameters;
            vui.videoSignalTypePresentFlag = 1;
            vui.videoFormat = NV_ENC_VUI_VIDEO_FORMAT_UNSPECIFIED;
            vui.videoFullRangeFlag = params.colour.full_range ? 1 : 0;
            vui.colourDescriptionPresentFlag = 1;
            vui.colourPrimaries = static_cast<NV_ENC_VUI_COLOR_PRIMARIES>(params.colour.primaries);
            vui.transferCharacteristics = static_cast<NV_ENC_VUI_TRANSFER_CHARACTERISTIC>(params.colour.transfer);
            vui.colourMatrix = static_cast<NV_ENC_VUI_MATRIX_COEFFS>(params.colour.matrix);
        }

        void configure_codec(NV_ENC_CONFIG& config, const EncoderSettings& params, bool multiple_refs) {
            switch (params.codec) {
                case VideoCodec::Av1:
                    configure_av1(config, params, multiple_refs);
                    return;
                case VideoCodec::H264:
                    configure_h264(config, params, multiple_refs);
                    return;
            }
            HWVIDEO_LOG_ERROR() << "configure_codec: no codec " << static_cast<int>(params.codec);
        }

        class NvencBackend final : public NvencHostEncoder {
        public:
            NvencBackend(std::shared_ptr<NvencApi> api, int ordinal, std::shared_ptr<D3dDevice> d3d, bool host_writer = false);
            ~NvencBackend() override;
            NvencBackend(const NvencBackend&) = delete;
            NvencBackend& operator=(const NvencBackend&) = delete;
            bool native_input(const FrameInput& frame) const override;
            bool deliver_later(EncodedOutput output) override;
            std::expected<void, EncoderFault> open(const EncoderSettings& settings) override;
            std::expected<EncodedPacket, EncoderFault>
            encode(const FrameInput& frame, uint32_t rtp_timestamp, bool key) override;
            std::expected<EncodedPacket, EncoderFault>
            encode_nv12(const void* source, Writer write, uint32_t timestamp, bool force_key) override;
            std::expected<RateChange, EncoderFault> set_rates(uint32_t bitrate, double fps) override;
            void close() override;
            std::string name() const override;
            bool trusted_rate_control() const override;

        private:
            struct Buffer {
                NV_ENC_INPUT_PTR input{};
                NV_ENC_OUTPUT_PTR output{};
            };
            struct SharedRegistration {
                NV_ENC_REGISTERED_PTR resource{};
                const void* handle = nullptr;
                uint32_t pitch = 0;
                std::shared_ptr<const void> owner;
            };

            std::expected<void, EncoderFault> release_shared_registrations();
            std::expected<EncodedPacket, EncoderFault>
            encode_native(const FrameInput& frame, uint32_t rtp_timestamp, bool force_key);
            std::expected<EncodedPacket, EncoderFault>
            encode_registered(NV_ENC_REGISTERED_PTR resource, uint32_t pitch, uint32_t rtp_timestamp, bool force_key);
            void set_rate_config(uint32_t bitrate, double fps);
            std::expected<EncodedPacket, EncoderFault> submit(NV_ENC_INPUT_PTR input,
                                                              NV_ENC_BUFFER_FORMAT format,
                                                              uint32_t pitch,
                                                              uint32_t rtp_timestamp,
                                                              bool force_key);

            std::shared_ptr<NvencApi> api_;
            const int ordinal_;
            const bool host_writer_;
            std::shared_ptr<D3dDevice> d3d_;
            NvencSession session_;
            VideoCodec codec_{VideoCodec::Av1};
            bool native_{};
            NV_ENC_INITIALIZE_PARAMS params_{};
            NV_ENC_CONFIG config_{};
            std::array<Buffer, 4> buffers_{};
            uint32_t frame_index_{};
            std::array<SharedRegistration, kCaptureTextureSlots> shared_registered_{};
            uint64_t shared_pool_revision_ = 0;
        };

        NvencBackend::NvencBackend(std::shared_ptr<NvencApi> api, int ordinal, std::shared_ptr<D3dDevice> d3d, bool host_writer)
            : api_(std::move(api))
            , ordinal_(ordinal)
            , host_writer_(host_writer)
            , d3d_(std::move(d3d))
            , session_(api_) {}
        NvencBackend::~NvencBackend() { close(); }

        bool NvencBackend::deliver_later(EncodedOutput) { return false; }

        bool NvencBackend::native_input(const FrameInput& frame) const {
            return supports_native_frame(frame, d3d_, ordinal_);
        }

        std::string NvencBackend::name() const { return "NVENC"; }

        bool NvencBackend::trusted_rate_control() const { return nvenc_rc_is_trusted(); }

        void NvencBackend::close() {
            {
                const NvencSession::Current current(session_);
                (void) release_shared_registrations();
                for (auto& buffer : buffers_) {
                    if (buffer.input)
                        session_.functions().nvEncDestroyInputBuffer(session_.handle(), buffer.input);
                    if (buffer.output)
                        session_.functions().nvEncDestroyBitstreamBuffer(session_.handle(), buffer.output);
                    buffer = {};
                }
            }
            session_.close();
            // Keep textures/device pointers alive until session destruction finishes.
            shared_registered_ = {};
            shared_pool_revision_ = 0;
        }

        std::expected<void, EncoderFault> NvencBackend::release_shared_registrations() {
            for (auto& registration : shared_registered_) {
                if (registration.resource) {
                    const auto status =
                        session_.functions().nvEncUnregisterResource(session_.handle(), registration.resource);
                    if (status != NV_ENC_SUCCESS)
                        return std::unexpected(driver_error("nvEncUnregisterResource", status));
                }
                registration = {};
            }
            return {};
        }

        void NvencBackend::set_rate_config(uint32_t bitrate, double fps) {
            const double safe_fps = clamp_encoder_fps(fps);
            params_.frameRateNum = fps_to_millihz(safe_fps);
            params_.frameRateDen = 1000;
            auto& rc = config_.rcParams;
            rc.averageBitRate = bitrate;
            rc.maxBitRate = bitrate;
            const uint32_t frame_bits = static_cast<uint32_t>(bitrate / safe_fps);
            // Limit H.264 screen updates to one frame of rate-control history.
            rc.vbvBufferSize = codec_ == VideoCodec::H264 ? std::max(1U, frame_bits)
                                                          : std::max({1U, bitrate / 10, frame_bits});
            rc.vbvInitialDelay = std::max(1U, rc.vbvBufferSize / 2);
        }

        std::expected<void, EncoderFault> NvencBackend::open(const EncoderSettings& open_params) {
            close();
            if (!valid_encoder_settings(open_params))
                return std::unexpected(EncoderFault::config("Invalid NVENC encoder settings"));
            codec_ = open_params.codec;
            native_ = open_params.native;
            if (auto opened = session_.open(ordinal_, native_device(d3d_)); !opened) {
                auto fault = driver_error(opened.error().message, opened.error().status);
#if defined(_WIN32)
                if (d3d_) {
                    const HRESULT removed = d3d_->device->GetDeviceRemovedReason();
                    if (FAILED(removed)) {
                        fault = EncoderFault::device(
                            fault.message +
                            std::format("; Direct3D 11 device removed (0x{:08X})", static_cast<uint32_t>(removed)));
                    }
                }
#endif
                return std::unexpected(std::move(fault));
            }
            const auto& f = session_.functions();
            const GUID& guid = codec_guid(codec_);
            GUID preset_guid{};
            NV_ENC_TUNING_INFO tuning_info{};
            NV_ENC_PRESET_CONFIG preset{};
            const auto select_preset = [&](GUID id, NV_ENC_TUNING_INFO tuning) {
                preset_guid = id;
                tuning_info = tuning;
                preset = {};
                preset.version = NV_ENC_PRESET_CONFIG_VER;
                preset.presetCfg.version = NV_ENC_CONFIG_VER;
                return f.nvEncGetEncodePresetConfigEx(session_.handle(), guid, id, tuning, &preset);
            };
            const auto unsupported = [](NVENCSTATUS status) {
                return status == NV_ENC_ERR_UNSUPPORTED_PARAM || status == NV_ENC_ERR_INVALID_PARAM;
            };
            // Only the synchronous Linux writer opts into P1. Native WebRTC sessions retain P3.
            auto status = NV_ENC_ERR_UNSUPPORTED_PARAM;
            const bool host_av1 = host_writer_ && !native_ && codec_ == VideoCodec::Av1;
            if (host_av1)
                status = select_preset(NV_ENC_PRESET_P1_GUID, NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY);
            if (unsupported(status))
                status = select_preset(NV_ENC_PRESET_P3_GUID, NV_ENC_TUNING_INFO_LOW_LATENCY);
            if (unsupported(status))
                status = select_preset(NV_ENC_PRESET_P4_GUID, NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY);
            if (status != NV_ENC_SUCCESS)
                return std::unexpected(driver_error("nvEncGetEncodePresetConfigEx", status));
            config_ = preset.presetCfg;
            config_.version = NV_ENC_CONFIG_VER;
            config_.gopLength = NVENC_INFINITE_GOPLENGTH;
            config_.frameIntervalP = 1;
            config_.frameFieldMode = NV_ENC_PARAMS_FRAME_FIELD_MODE_FRAME;
            auto& rc = config_.rcParams;
            rc = {};
            rc.version = NV_ENC_RC_PARAMS_VER;
            rc.rateControlMode = NV_ENC_PARAMS_RC_CBR;
            rc.zeroReorderDelay = 1;
            rc.disableIadapt = 1;
            rc.disableBadapt = 1;
            const auto capability = [&](NV_ENC_CAPS query) {
                if (!f.nvEncGetEncodeCaps)
                    return 0;
                NV_ENC_CAPS_PARAM caps{};
                caps.version = NV_ENC_CAPS_PARAM_VER;
                caps.capsToQuery = query;
                int value = 0;
                return f.nvEncGetEncodeCaps(session_.handle(), guid, &caps, &value) == NV_ENC_SUCCESS ? value : 0;
            };
            configure_codec(config_, open_params, capability(NV_ENC_CAPS_SUPPORT_MULTIPLE_REF_FRAMES) > 0);
            params_ = {};
            params_.version = NV_ENC_INITIALIZE_PARAMS_VER;
            params_.encodeGUID = guid;
            params_.presetGUID = preset_guid;
            params_.tuningInfo = tuning_info;
            params_.encodeWidth = params_.darWidth = params_.maxEncodeWidth = static_cast<uint32_t>(open_params.width);
            params_.encodeHeight = params_.darHeight = params_.maxEncodeHeight =
                static_cast<uint32_t>(open_params.height);
            params_.enablePTD = 1;
            params_.encodeConfig = &config_;
            set_rate_config(open_params.bitrate, open_params.fps);
            const bool tiled = host_av1 && open_params.width >= 1920 && open_params.height >= 1080;
            if (tiled) {
                // Independent tiles let software receivers decode in parallel while the GPU wakes.
                auto& av1 = config_.encodeCodecConfig.av1Config;
                av1.numTileColumns = 4;
                av1.numTileRows = 2;
                if (capability(NV_ENC_CAPS_NUM_ENCODER_ENGINES) >= 2)
                    params_.splitEncodeMode = NV_ENC_SPLIT_TWO_FORCED_MODE;
            }
            status = f.nvEncInitializeEncoder(session_.handle(), &params_);
            if (tiled && unsupported(status)) {
                params_.splitEncodeMode = NV_ENC_SPLIT_AUTO_MODE;
                config_.encodeCodecConfig.av1Config.numTileColumns = 0;
                config_.encodeCodecConfig.av1Config.numTileRows = 0;
                status = f.nvEncInitializeEncoder(session_.handle(), &params_);
            }
            if (status != NV_ENC_SUCCESS)
                return std::unexpected(driver_error("nvEncInitializeEncoder", status));
            for (auto& buffer : buffers_) {
                if (!open_params.native) {
                    NV_ENC_CREATE_INPUT_BUFFER input{};
                    input.version = NV_ENC_CREATE_INPUT_BUFFER_VER;
                    input.width = static_cast<uint32_t>(open_params.width);
                    input.height = static_cast<uint32_t>(open_params.height);
                    input.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;
                    status = f.nvEncCreateInputBuffer(session_.handle(), &input);
                    if (status != NV_ENC_SUCCESS)
                        return std::unexpected(driver_error("nvEncCreateInputBuffer", status));
                    buffer.input = input.inputBuffer;
                }
                NV_ENC_CREATE_BITSTREAM_BUFFER output{};
                output.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
                status = f.nvEncCreateBitstreamBuffer(session_.handle(), &output);
                if (status != NV_ENC_SUCCESS)
                    return std::unexpected(driver_error("nvEncCreateBitstreamBuffer", status));
                buffer.output = output.bitstreamBuffer;
            }
            frame_index_ = 0;
            return {};
        }

        std::expected<RateChange, EncoderFault> NvencBackend::set_rates(uint32_t bitrate, double fps) {
            set_rate_config(bitrate, fps);
            NV_ENC_RECONFIGURE_PARAMS reconfigure{};
            reconfigure.version = NV_ENC_RECONFIGURE_PARAMS_VER;
            reconfigure.reInitEncodeParams = params_;
            const auto status = session_.functions().nvEncReconfigureEncoder(session_.handle(), &reconfigure);
            if (status != NV_ENC_SUCCESS)
                return std::unexpected(driver_error("nvEncReconfigureEncoder", status));
            return RateChange::Applied;
        }

        std::expected<EncodedPacket, EncoderFault>
        NvencBackend::encode(const FrameInput& frame, uint32_t rtp_timestamp, bool key) {
            if (native_) {
                const NvencSession::Current current(session_);
                if (!current.entered())
                    return std::unexpected(driver_error("cuCtxPushCurrent", NV_ENC_ERR_GENERIC));
                return encode_native(frame, rtp_timestamp, key);
            }
            const auto host_kind = select_host_frame(frame);
            if (host_kind == HostFrameKind::None || host_kind == HostFrameKind::Ambiguous ||
                frame.width != static_cast<int>(params_.encodeWidth) ||
                frame.height != static_cast<int>(params_.encodeHeight))
                return std::unexpected(driver_error("Host frame does not match NVENC session", NV_ENC_ERR_INVALID_PARAM));

            if (host_kind == HostFrameKind::Nv12) {
                const auto& nv12 = *frame.nv12;
                const auto write = [](const void* source, uint8_t* y, uint8_t* uv, int pitch, int, int) noexcept {
                    return nv12_copy(*static_cast<const Nv12FrameView*>(source), y, pitch, uv, pitch);
                };
                return encode_nv12(&nv12, write, rtp_timestamp, key);
            }
            if (host_kind == HostFrameKind::Bgra) {
                const auto matrix = color_matrix_from_encoder_colour(frame.colour);
                if (!matrix)
                    return std::unexpected(driver_error("Unsupported color matrix for BGRA->NV12",
                                                        NV_ENC_ERR_INVALID_PARAM));
                struct BgraArgs {
                    const BgraFrameView* view;
                    ColorMatrix matrix;
                } args{&*frame.bgra, *matrix};
                const auto write = [](const void* source, uint8_t* y, uint8_t* uv, int pitch, int, int) noexcept {
                    const auto& a = *static_cast<const BgraArgs*>(source);
                    const auto& b = *a.view;
                    return rgb32_to_nv12(b.is_rgba ? PixelFormat::Rgba : PixelFormat::Bgra,
                                         a.matrix,
                                         b.data,
                                         b.stride,
                                         y,
                                         pitch,
                                         uv,
                                         pitch,
                                         b.width,
                                         b.height);
                };
                return encode_nv12(&args, write, rtp_timestamp, key);
            }
            const auto& i420 = *frame.i420;
            const auto write = [](const void* source, uint8_t* y, uint8_t* uv, int pitch, int, int) noexcept {
                return i420_to_nv12(*static_cast<const I420FrameView*>(source), y, pitch, uv, pitch);
            };
            return encode_nv12(&i420, write, rtp_timestamp, key);
        }

        std::expected<EncodedPacket, EncoderFault>
        NvencBackend::encode_nv12(const void* source, Writer write, uint32_t rtp_timestamp, bool force_key) {
            if (!source || !write || native_ || !session_.handle())
                return std::unexpected(EncoderFault::config("Invalid NVENC host input"));
            const NvencSession::Current current(session_);
            if (!current.entered())
                return std::unexpected(driver_error("cuCtxPushCurrent", NV_ENC_ERR_GENERIC));
            const auto& f = session_.functions();
            const auto& buffer = buffers_[frame_index_ % buffers_.size()];
            if (!buffer.input || !buffer.output)
                return std::unexpected(EncoderFault::config("NVENC host buffers unavailable"));
            NV_ENC_LOCK_INPUT_BUFFER input{};
            input.version = NV_ENC_LOCK_INPUT_BUFFER_VER;
            input.inputBuffer = buffer.input;
            auto status = f.nvEncLockInputBuffer(session_.handle(), &input);
            if (status != NV_ENC_SUCCESS)
                return std::unexpected(driver_error("nvEncLockInputBuffer", status));
            if (!input.bufferDataPtr || input.pitch < params_.encodeWidth ||
                input.pitch > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
                f.nvEncUnlockInputBuffer(session_.handle(), buffer.input);
                return std::unexpected(driver_error("Invalid NV12 input buffer", NV_ENC_ERR_INVALID_PARAM));
            }
            auto* y = static_cast<uint8_t*>(input.bufferDataPtr);
            auto* uv = y + static_cast<size_t>(input.pitch) * params_.encodeHeight;
            const bool converted = write(source, y, uv, static_cast<int>(input.pitch),
                                         static_cast<int>(params_.encodeWidth), static_cast<int>(params_.encodeHeight));
            status = f.nvEncUnlockInputBuffer(session_.handle(), buffer.input);
            if (status != NV_ENC_SUCCESS)
                return std::unexpected(driver_error("nvEncUnlockInputBuffer", status));
            if (!converted)
                return std::unexpected(driver_error("NV12 input conversion", NV_ENC_ERR_INVALID_PARAM));
            return submit(buffer.input, NV_ENC_BUFFER_FORMAT_NV12, input.pitch, rtp_timestamp, force_key);
        }

        std::expected<EncodedPacket, EncoderFault>
        NvencBackend::encode_native(const FrameInput& frame, uint32_t rtp_timestamp, bool force_key) {
            if (!native_input(frame) || frame.width != static_cast<int>(params_.encodeWidth) ||
                frame.height != static_cast<int>(params_.encodeHeight))
                return std::unexpected(driver_error("Native frame does not match NVENC session", NV_ENC_ERR_INVALID_PARAM));
            const auto& native = frame.native;
            if (!native.valid() || native.slot_index >= shared_registered_.size())
                return std::unexpected(driver_error("Invalid native GPU slot", NV_ENC_ERR_INVALID_PARAM));
            if (shared_pool_revision_ != native.pool_revision) {
                if (auto released = release_shared_registrations(); !released)
                    return std::unexpected(released.error());
                shared_pool_revision_ = native.pool_revision;
            }
            auto& registration = shared_registered_[native.slot_index];
            if (registration.resource && (registration.handle != native.handle || registration.pitch != native.pitch)) {
                const auto status =
                    session_.functions().nvEncUnregisterResource(session_.handle(), registration.resource);
                if (status != NV_ENC_SUCCESS)
                    return std::unexpected(driver_error("nvEncUnregisterResource", status));
                registration = {};
            }
            if (!registration.resource) {
                NV_ENC_REGISTER_RESOURCE resource{};
                resource.version = NV_ENC_REGISTER_RESOURCE_VER;
#if defined(_WIN32)
                if (!d3d_ || !d3d_->device)
                    return std::unexpected(driver_error("Missing Direct3D 11 device", NV_ENC_ERR_INVALID_PTR));
                auto* texture = static_cast<ID3D11Texture2D*>(const_cast<void*>(native.handle));
                Microsoft::WRL::ComPtr<ID3D11Device> texture_device;
                texture->GetDevice(&texture_device);
                if (texture_device.Get() != d3d_->device.Get())
                    return std::unexpected(driver_error("Direct3D 11 texture belongs to another device",
                                                        NV_ENC_ERR_INVALID_PARAM));
                resource.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_DIRECTX;
#elif defined(__linux__)
                resource.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
                resource.pitch = native.pitch;
#else
                return std::unexpected(driver_error("Native frames need Windows or Linux", NV_ENC_ERR_UNSUPPORTED_PARAM));
#endif
                resource.width = params_.encodeWidth;
                resource.height = params_.encodeHeight;
                resource.resourceToRegister = const_cast<void*>(native.handle);
                resource.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
                resource.bufferUsage = NV_ENC_INPUT_IMAGE;
                const auto registered = session_.functions().nvEncRegisterResource(session_.handle(), &resource);
                if (registered != NV_ENC_SUCCESS)
                    return std::unexpected(driver_error("nvEncRegisterResource", registered));
                registration = {resource.registeredResource, native.handle, native.pitch, native.owner};
            }
            const uint32_t pitch = native.pitch ? native.pitch : params_.encodeWidth;
            return encode_registered(registration.resource, pitch, rtp_timestamp, force_key);
        }

        std::expected<EncodedPacket, EncoderFault> NvencBackend::encode_registered(NV_ENC_REGISTERED_PTR resource,
                                                                                   uint32_t pitch,
                                                                                   uint32_t rtp_timestamp,
                                                                                   bool force_key) {
            const auto& f = session_.functions();
            NV_ENC_MAP_INPUT_RESOURCE mapping{};
            mapping.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
            mapping.registeredResource = resource;
            const auto status = f.nvEncMapInputResource(session_.handle(), &mapping);
            if (status != NV_ENC_SUCCESS)
                return std::unexpected(driver_error("nvEncMapInputResource", status));
            struct Mapped {
                const NV_ENCODE_API_FUNCTION_LIST& functions;
                void* session;
                NV_ENC_INPUT_PTR input;
                ~Mapped() { functions.nvEncUnmapInputResource(session, input); }
            } mapped{f, session_.handle(), mapping.mappedResource};
            return submit(mapping.mappedResource, mapping.mappedBufferFmt, pitch, rtp_timestamp, force_key);
        }

        std::expected<EncodedPacket, EncoderFault> NvencBackend::submit(NV_ENC_INPUT_PTR input,
                                                                        NV_ENC_BUFFER_FORMAT format,
                                                                        uint32_t pitch,
                                                                        uint32_t rtp_timestamp,
                                                                        bool force_key) {
            const auto& f = session_.functions();
            const auto& buffer = buffers_[frame_index_ % buffers_.size()];
            NV_ENC_PIC_PARAMS picture{};
            picture.version = NV_ENC_PIC_PARAMS_VER;
            picture.inputBuffer = input;
            picture.outputBitstream = buffer.output;
            picture.bufferFmt = format;
            picture.inputWidth = params_.encodeWidth;
            picture.inputHeight = params_.encodeHeight;
            picture.inputPitch = pitch;
            picture.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
            picture.inputTimeStamp = rtp_timestamp;
            picture.frameIdx = frame_index_++;
            if (force_key)
                picture.encodePicFlags = NV_ENC_PIC_FLAG_FORCEIDR | NV_ENC_PIC_FLAG_OUTPUT_SPSPPS;
            auto status = f.nvEncEncodePicture(session_.handle(), &picture);
            if (status != NV_ENC_SUCCESS)
                return std::unexpected(driver_error("nvEncEncodePicture", status));
            NV_ENC_LOCK_BITSTREAM output{};
            output.version = NV_ENC_LOCK_BITSTREAM_VER;
            output.outputBitstream = buffer.output;
            status = f.nvEncLockBitstream(session_.handle(), &output);
            if (status != NV_ENC_SUCCESS)
                return std::unexpected(driver_error("nvEncLockBitstream", status));
            const auto* bytes = static_cast<const uint8_t*>(output.bitstreamBufferPtr);
            bool key = output.pictureType == NV_ENC_PIC_TYPE_IDR || output.pictureType == NV_ENC_PIC_TYPE_I;
            if (bytes && output.bitstreamSizeInBytes && output.bitstreamSizeInBytes <= kMaxBitstreamBytes &&
                codec_ == VideoCodec::H264)
                key = h264_has_idr({bytes, output.bitstreamSizeInBytes});
            // hwEncodeStatus is a completion state, not an NVENCSTATUS error code.
            if (!bytes || !output.bitstreamSizeInBytes || output.bitstreamSizeInBytes > kMaxBitstreamBytes ||
                output.outputTimeStamp != picture.inputTimeStamp || output.temporalId != 0 || (force_key && !key)) {
                f.nvEncUnlockBitstream(session_.handle(), buffer.output);
                return std::unexpected(driver_error("Unexpected encoder output", NV_ENC_ERR_GENERIC));
            }
            EncodedPacket encoded{std::vector<uint8_t>(bytes, bytes + output.bitstreamSizeInBytes), key};
            status = f.nvEncUnlockBitstream(session_.handle(), buffer.output);
            if (status != NV_ENC_SUCCESS)
                return std::unexpected(driver_error("nvEncUnlockBitstream", status));
            return encoded;
        }
    } // namespace

#ifdef HWVIDEO_HAS_NVENC_HOST_ENCODER
    std::shared_ptr<NvencHostEncoder> create_nvenc_host_encoder(std::shared_ptr<NvencApi> api, int device_ordinal) {
        if (!api || device_ordinal < 0)
            return nullptr;
        return std::make_shared<NvencBackend>(std::move(api), device_ordinal, nullptr, true);
    }
#endif

    std::shared_ptr<EncoderBackend>
    create_nvenc_backend(std::shared_ptr<NvencApi> api, int device_ordinal, std::shared_ptr<D3dDevice> d3d) {
        if (!api)
            return nullptr;
        return std::make_shared<NvencBackend>(std::move(api), device_ordinal, std::move(d3d));
    }

} // namespace hwvideo

#else

namespace hwvideo {

    std::shared_ptr<EncoderBackend> create_nvenc_backend(std::shared_ptr<NvencApi>, int, std::shared_ptr<D3dDevice>) {
        return nullptr;
    }

} // namespace hwvideo

#endif
