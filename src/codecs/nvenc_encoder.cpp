#include "media/video/codecs/nvenc_encoder.hpp"
#include "media/media_config.hpp"
#include "media/video/codecs/h264_bitstream.hpp"
#include "media/video/codecs/hardware_encoding.hpp"
#include "media/video/codecs/nvenc_api.hpp"

#if defined(_WIN32)
#include "media/video/gpu/d3d11_device_win.hpp"
#include "media/video/gpu/d3d11_frame_buffer_win.hpp"
#endif

#include "api/video/color_space.h"
#include "api/video/i420_buffer.h"
#include "api/video_codecs/h264_profile_level_id.h"
#include "common_video/h264/h264_bitstream_parser.h"
#include "modules/video_coding/include/video_codec_interface.h"
#include "modules/video_coding/include/video_error_codes.h"
#include "modules/video_coding/svc/create_scalability_structure.h"
#include "rtc_base/logging.h"
#include "third_party/libyuv/include/libyuv/convert.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace driscord::media::detail {
    namespace {
        struct DriverError {
            std::string operation;
            int status;
        };

        bool device_fault(int status) { return status == NV_ENC_ERR_DEVICE_NOT_EXIST; }

        struct Colour {
            int primaries = NV_ENC_VUI_COLOR_PRIMARIES_BT709;
            int transfer = NV_ENC_VUI_TRANSFER_CHARACTERISTIC_BT709;
            int matrix = NV_ENC_VUI_MATRIX_COEFFS_BT709;
            bool full_range = false;
            bool operator==(const Colour&) const = default;
        };

        Colour colour_of(const std::optional<webrtc::ColorSpace>& space) {
            if (!space)
                return {};
            return {static_cast<int>(space->primaries()),
                    static_cast<int>(space->transfer()),
                    static_cast<int>(space->matrix()),
                    space->range() == webrtc::ColorSpace::RangeID::kFull};
        }

        void* native_device(const std::shared_ptr<D3dDevice>& d3d) {
#if defined(_WIN32)
            return d3d ? d3d->device.Get() : nullptr;
#else
            (void) d3d;
            return nullptr;
#endif
        }

        struct OpenParams {
            VideoCodec codec;
            bool h264_main;
            int width;
            int height;
            uint32_t bitrate;
            double fps;
            Colour colour;
            bool textures;
        };

#if defined(_WIN32)
        int nvenc_status(HRESULT status, const std::shared_ptr<D3dDevice>& d3d) {
            if (status == E_OUTOFMEMORY)
                return NV_ENC_ERR_OUT_OF_MEMORY;
            if (status == E_INVALIDARG)
                return NV_ENC_ERR_INVALID_PARAM;
            if (status == DXGI_ERROR_DEVICE_REMOVED || status == DXGI_ERROR_DEVICE_RESET ||
                status == DXGI_ERROR_DEVICE_HUNG || (d3d && FAILED(d3d->device->GetDeviceRemovedReason())))
                return NV_ENC_ERR_DEVICE_NOT_EXIST;
            return NV_ENC_ERR_GENERIC;
        }

        bool texture_frame(const webrtc::VideoFrameBuffer& buffer, const std::shared_ptr<D3dDevice>& d3d) {
            const auto* native = D3d11FrameBuffer::from(buffer);
            return native && d3d && native->device() == d3d->device.Get();
        }
#else
        bool texture_frame(const webrtc::VideoFrameBuffer&, const std::shared_ptr<D3dDevice>&) { return false; }
#endif

        struct Encoded {
            webrtc::scoped_refptr<webrtc::EncodedImageBuffer> data;
            bool key;
        };

        const GUID& codec_guid(VideoCodec codec) {
            switch (codec) {
                case VideoCodec::Av1:
                    return NV_ENC_CODEC_AV1_GUID;
                case VideoCodec::H264:
                    return NV_ENC_CODEC_H264_GUID;
            }
            LOG_ERROR() << "codec_guid: no codec " << static_cast<int>(codec);
            return NV_ENC_CODEC_AV1_GUID;
        }

        webrtc::VideoCodecType webrtc_codec(VideoCodec codec) {
            switch (codec) {
                case VideoCodec::Av1:
                    return webrtc::kVideoCodecAV1;
                case VideoCodec::H264:
                    return webrtc::kVideoCodecH264;
            }
            LOG_ERROR() << "webrtc_codec: no codec " << static_cast<int>(codec);
            return webrtc::kVideoCodecGeneric;
        }

        void configure_av1(NV_ENC_CONFIG& config, const OpenParams& params) {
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
            av1.maxNumRefFramesInDPB = 1;
            av1.numFwdRefs = NV_ENC_NUM_REF_FRAMES_1;
            av1.numBwdRefs = NV_ENC_NUM_REF_FRAMES_1;
        }

        void configure_h264(NV_ENC_CONFIG& config, const OpenParams& params) {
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
            h264.maxNumRefFrames = 1;
            h264.numRefL0 = NV_ENC_NUM_REF_FRAMES_1;
            auto& vui = h264.h264VUIParameters;
            vui.videoSignalTypePresentFlag = 1;
            vui.videoFormat = NV_ENC_VUI_VIDEO_FORMAT_UNSPECIFIED;
            vui.videoFullRangeFlag = params.colour.full_range ? 1 : 0;
            vui.colourDescriptionPresentFlag = 1;
            vui.colourPrimaries = static_cast<NV_ENC_VUI_COLOR_PRIMARIES>(params.colour.primaries);
            vui.transferCharacteristics = static_cast<NV_ENC_VUI_TRANSFER_CHARACTERISTIC>(params.colour.transfer);
            vui.colourMatrix = static_cast<NV_ENC_VUI_MATRIX_COEFFS>(params.colour.matrix);
        }

        void configure_codec(NV_ENC_CONFIG& config, const OpenParams& params) {
            switch (params.codec) {
                case VideoCodec::Av1:
                    configure_av1(config, params);
                    return;
                case VideoCodec::H264:
                    configure_h264(config, params);
                    return;
            }
            LOG_ERROR() << "configure_codec: no codec " << static_cast<int>(params.codec);
        }

        class Core final {
        public:
            Core(std::shared_ptr<NvencApi> api, std::shared_ptr<D3dDevice> d3d);
            ~Core();
            Core(const Core&) = delete;
            Core& operator=(const Core&) = delete;
            std::expected<void, DriverError> open(int ordinal, const OpenParams& open_params);
            std::expected<void, DriverError> reconfigure(uint32_t bitrate, double fps, bool force_idr);
            std::expected<Encoded, DriverError>
            encode(const webrtc::I420BufferInterface& i420, uint32_t rtp_timestamp, bool force_key);
            std::expected<Encoded, DriverError>
            encode_texture(const webrtc::VideoFrameBuffer& frame, uint32_t rtp_timestamp, bool force_key);
            void shutdown();

        private:
            struct Buffer {
                NV_ENC_INPUT_PTR input{};
                NV_ENC_OUTPUT_PTR output{};
            };
            void set_rate_config(uint32_t bitrate, double fps);
            std::expected<Encoded, DriverError> submit(NV_ENC_INPUT_PTR input,
                                                       NV_ENC_BUFFER_FORMAT format,
                                                       uint32_t pitch,
                                                       uint32_t rtp_timestamp,
                                                       bool force_key);

            std::shared_ptr<NvencApi> api_;
            std::shared_ptr<D3dDevice> d3d_;
            NvencSession session_;
            VideoCodec codec_{VideoCodec::Av1};
            NV_ENC_INITIALIZE_PARAMS params_{};
            NV_ENC_CONFIG config_{};
            std::array<Buffer, 4> buffers_{};
            uint32_t frame_index_{};
#if defined(_WIN32)
            struct SharedRegistration {
                NV_ENC_REGISTERED_PTR resource{};
                Microsoft::WRL::ComPtr<ID3D11Texture2D> texture;
                uint64_t allocation_revision = 0;
            };
            std::expected<void, DriverError> release_shared_registrations();
            std::array<SharedRegistration, kCaptureTextureSlots> shared_registered_{};
            uint64_t shared_pool_revision_ = 0;
            std::unique_ptr<D3d11EncoderInput> textures_;
            std::vector<NV_ENC_REGISTERED_PTR> registered_;
#endif
        };

        Core::Core(std::shared_ptr<NvencApi> api, std::shared_ptr<D3dDevice> d3d)
            : api_(std::move(api))
            , d3d_(std::move(d3d))
            , session_(api_) {}
        Core::~Core() { shutdown(); }

        void Core::shutdown() {
#if defined(_WIN32)
            (void) release_shared_registrations();
            for (auto& resource : registered_) {
                if (resource)
                    session_.functions().nvEncUnregisterResource(session_.handle(), resource);
            }
            registered_.clear();
#endif
            for (auto& buffer : buffers_) {
                if (buffer.input)
                    session_.functions().nvEncDestroyInputBuffer(session_.handle(), buffer.input);
                if (buffer.output)
                    session_.functions().nvEncDestroyBitstreamBuffer(session_.handle(), buffer.output);
                buffer = {};
            }
            session_.close();
#if defined(_WIN32)
            // A failed unregister must keep the texture alive until the
            // encoder session has released its remaining resource handles.
            shared_registered_ = {};
            shared_pool_revision_ = 0;
            textures_.reset();
#endif
        }

#if defined(_WIN32)
        std::expected<void, DriverError> Core::release_shared_registrations() {
            for (auto& registration : shared_registered_) {
                if (registration.resource) {
                    const auto status =
                        session_.functions().nvEncUnregisterResource(session_.handle(), registration.resource);
                    if (status != NV_ENC_SUCCESS)
                        return std::unexpected(DriverError{"nvEncUnregisterResource", status});
                }
                registration = {};
            }
            return {};
        }
#endif

        void Core::set_rate_config(uint32_t bitrate, double fps) {
            params_.frameRateNum = static_cast<uint32_t>(std::llround(fps * 1000));
            params_.frameRateDen = 1000;
            auto& rc = config_.rcParams;
            rc.averageBitRate = bitrate;
            rc.maxBitRate = bitrate;
            rc.vbvBufferSize = std::max(1U, static_cast<uint32_t>(bitrate / fps));
            rc.vbvInitialDelay = rc.vbvBufferSize;
        }

        std::expected<void, DriverError> Core::open(int ordinal, const OpenParams& open_params) {
            shutdown();
            codec_ = open_params.codec;
            if (auto opened = session_.open(ordinal, native_device(d3d_)); !opened)
                return std::unexpected(DriverError{opened.error().message, opened.error().status});
            const auto& f = session_.functions();
            const GUID& guid = codec_guid(codec_);
            NV_ENC_PRESET_CONFIG preset{};
            preset.version = NV_ENC_PRESET_CONFIG_VER;
            preset.presetCfg.version = NV_ENC_CONFIG_VER;
            auto status = f.nvEncGetEncodePresetConfigEx(session_.handle(),
                                                         guid,
                                                         NV_ENC_PRESET_P4_GUID,
                                                         NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY,
                                                         &preset);
            if (status != NV_ENC_SUCCESS)
                return std::unexpected(DriverError{"nvEncGetEncodePresetConfigEx", status});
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
            configure_codec(config_, open_params);
            params_ = {};
            params_.version = NV_ENC_INITIALIZE_PARAMS_VER;
            params_.encodeGUID = guid;
            params_.presetGUID = NV_ENC_PRESET_P4_GUID;
            params_.tuningInfo = NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY;
            params_.encodeWidth = params_.darWidth = params_.maxEncodeWidth = open_params.width;
            params_.encodeHeight = params_.darHeight = params_.maxEncodeHeight = open_params.height;
            params_.enablePTD = 1;
            params_.encodeConfig = &config_;
            set_rate_config(open_params.bitrate, open_params.fps);
            status = f.nvEncInitializeEncoder(session_.handle(), &params_);
            if (status != NV_ENC_SUCCESS)
                return std::unexpected(DriverError{"nvEncInitializeEncoder", status});
            for (auto& buffer : buffers_) {
                if (!open_params.textures) {
                    NV_ENC_CREATE_INPUT_BUFFER input{};
                    input.version = NV_ENC_CREATE_INPUT_BUFFER_VER;
                    input.width = open_params.width;
                    input.height = open_params.height;
                    input.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;
                    status = f.nvEncCreateInputBuffer(session_.handle(), &input);
                    if (status != NV_ENC_SUCCESS)
                        return std::unexpected(DriverError{"nvEncCreateInputBuffer", status});
                    buffer.input = input.inputBuffer;
                }
                NV_ENC_CREATE_BITSTREAM_BUFFER output{};
                output.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
                status = f.nvEncCreateBitstreamBuffer(session_.handle(), &output);
                if (status != NV_ENC_SUCCESS)
                    return std::unexpected(DriverError{"nvEncCreateBitstreamBuffer", status});
                buffer.output = output.bitstreamBuffer;
            }
            frame_index_ = 0;
            return {};
        }

        std::expected<void, DriverError> Core::reconfigure(uint32_t bitrate, double fps, bool force_idr) {
            set_rate_config(bitrate, fps);
            NV_ENC_RECONFIGURE_PARAMS reconfigure{};
            reconfigure.version = NV_ENC_RECONFIGURE_PARAMS_VER;
            reconfigure.reInitEncodeParams = params_;
            reconfigure.forceIDR = force_idr;
            const auto status = session_.functions().nvEncReconfigureEncoder(session_.handle(), &reconfigure);
            if (status != NV_ENC_SUCCESS)
                return std::unexpected(DriverError{"nvEncReconfigureEncoder", status});
            return {};
        }

        std::expected<Encoded, DriverError>
        Core::encode(const webrtc::I420BufferInterface& i420, uint32_t rtp_timestamp, bool force_key) {
            const auto& f = session_.functions();
            const auto& buffer = buffers_[frame_index_ % buffers_.size()];
            NV_ENC_LOCK_INPUT_BUFFER input{};
            input.version = NV_ENC_LOCK_INPUT_BUFFER_VER;
            input.inputBuffer = buffer.input;
            auto status = f.nvEncLockInputBuffer(session_.handle(), &input);
            if (status != NV_ENC_SUCCESS)
                return std::unexpected(DriverError{"nvEncLockInputBuffer", status});
            if (!input.bufferDataPtr || input.pitch < params_.encodeWidth ||
                input.pitch > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
                f.nvEncUnlockInputBuffer(session_.handle(), buffer.input);
                return std::unexpected(DriverError{"Invalid NV12 input buffer", NV_ENC_ERR_INVALID_PARAM});
            }
            auto* y = static_cast<uint8_t*>(input.bufferDataPtr);
            const int copied = libyuv::I420ToNV12(i420.DataY(),
                                                  i420.StrideY(),
                                                  i420.DataU(),
                                                  i420.StrideU(),
                                                  i420.DataV(),
                                                  i420.StrideV(),
                                                  y,
                                                  input.pitch,
                                                  y + static_cast<size_t>(input.pitch) * i420.height(),
                                                  input.pitch,
                                                  i420.width(),
                                                  i420.height());
            status = f.nvEncUnlockInputBuffer(session_.handle(), buffer.input);
            if (status != NV_ENC_SUCCESS)
                return std::unexpected(DriverError{"nvEncUnlockInputBuffer", status});
            if (copied)
                return std::unexpected(DriverError{"I420ToNV12", NV_ENC_ERR_INVALID_PARAM});
            return submit(buffer.input, NV_ENC_BUFFER_FORMAT_NV12, input.pitch, rtp_timestamp, force_key);
        }

        std::expected<Encoded, DriverError>
        Core::encode_texture(const webrtc::VideoFrameBuffer& frame, uint32_t rtp_timestamp, bool force_key) {
#if defined(_WIN32)
            const auto* native = D3d11FrameBuffer::from(frame);
            if (!native)
                return std::unexpected(DriverError{"Not a Direct3D 11 frame", NV_ENC_ERR_INVALID_PARAM});
            const auto& f = session_.functions();
            if (shared_pool_revision_ != native->pool_revision()) {
                if (auto released = release_shared_registrations(); !released)
                    return std::unexpected(released.error());
                shared_pool_revision_ = native->pool_revision();
            }
            auto shared = native->shared_nv12();
            if (!shared)
                return std::unexpected(
                    DriverError{"Shared BGRA to NV12 video processor", nvenc_status(shared.error(), d3d_)});
            NV_ENC_REGISTERED_PTR* resource = nullptr;
            ID3D11Texture2D* texture = nullptr;
            SharedRegistration* shared_registration = nullptr;
            if (*shared) {
                const auto& nv12 = **shared;
                if (nv12.slot_index >= shared_registered_.size())
                    return std::unexpected(DriverError{"Invalid shared NV12 slot", NV_ENC_ERR_INVALID_PARAM});
                auto& registration = shared_registered_[nv12.slot_index];
                if (registration.resource && (registration.texture.Get() != nv12.texture.Get() ||
                                              registration.allocation_revision != nv12.allocation_revision)) {
                    const auto status = f.nvEncUnregisterResource(session_.handle(), registration.resource);
                    if (status != NV_ENC_SUCCESS)
                        return std::unexpected(DriverError{"nvEncUnregisterResource", status});
                    registration = {};
                }
                shared_registration = &registration;
                resource = &registration.resource;
                texture = nv12.texture.Get();
            } else {
                if (!textures_) {
                    textures_ = std::make_unique<D3d11EncoderInput>(d3d_,
                                                                    static_cast<int>(params_.encodeWidth),
                                                                    static_cast<int>(params_.encodeHeight));
                    if (auto created = textures_->create(); !created)
                        return std::unexpected(DriverError{"NV12 texture ring", nvenc_status(created.error(), d3d_)});
                    registered_.assign(kEncoderTextureRing, nullptr);
                }
                auto nv12 = textures_->convert(*native);
                if (!nv12)
                    return std::unexpected(
                        DriverError{"BGRA to NV12 video processor", nvenc_status(nv12.error(), d3d_)});
                resource = &registered_[nv12->index];
                texture = nv12->texture;
            }
            if (!*resource) {
                NV_ENC_REGISTER_RESOURCE registration{};
                registration.version = NV_ENC_REGISTER_RESOURCE_VER;
                registration.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_DIRECTX;
                registration.width = params_.encodeWidth;
                registration.height = params_.encodeHeight;
                registration.resourceToRegister = texture;
                registration.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
                registration.bufferUsage = NV_ENC_INPUT_IMAGE;
                const auto registered = f.nvEncRegisterResource(session_.handle(), &registration);
                if (registered != NV_ENC_SUCCESS)
                    return std::unexpected(DriverError{"nvEncRegisterResource", registered});
                *resource = registration.registeredResource;
                if (shared_registration) {
                    shared_registration->texture = (**shared).texture;
                    shared_registration->allocation_revision = (**shared).allocation_revision;
                }
            }
            NV_ENC_MAP_INPUT_RESOURCE mapping{};
            mapping.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
            mapping.registeredResource = *resource;
            const auto status = f.nvEncMapInputResource(session_.handle(), &mapping);
            if (status != NV_ENC_SUCCESS)
                return std::unexpected(DriverError{"nvEncMapInputResource", status});
            struct Mapped {
                const NV_ENCODE_API_FUNCTION_LIST& functions;
                void* session;
                NV_ENC_INPUT_PTR input;
                ~Mapped() { functions.nvEncUnmapInputResource(session, input); }
            } mapped{f, session_.handle(), mapping.mappedResource};
            return submit(mapping.mappedResource,
                          mapping.mappedBufferFmt,
                          params_.encodeWidth,
                          rtp_timestamp,
                          force_key);
#else
            (void) frame;
            (void) rtp_timestamp;
            (void) force_key;
            return std::unexpected(DriverError{"Direct3D 11 frames are Windows only", NV_ENC_ERR_UNSUPPORTED_PARAM});
#endif
        }

        std::expected<Encoded, DriverError> Core::submit(NV_ENC_INPUT_PTR input,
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
                return std::unexpected(DriverError{"nvEncEncodePicture", status});
            NV_ENC_LOCK_BITSTREAM output{};
            output.version = NV_ENC_LOCK_BITSTREAM_VER;
            output.outputBitstream = buffer.output;
            status = f.nvEncLockBitstream(session_.handle(), &output);
            if (status != NV_ENC_SUCCESS)
                return std::unexpected(DriverError{"nvEncLockBitstream", status});
            const auto* bytes = static_cast<const uint8_t*>(output.bitstreamBufferPtr);
            bool key = output.pictureType == NV_ENC_PIC_TYPE_IDR || output.pictureType == NV_ENC_PIC_TYPE_I;
            if (bytes && output.bitstreamSizeInBytes && codec_ == VideoCodec::H264)
                key = h264_has_idr({bytes, output.bitstreamSizeInBytes});
            // hwEncodeStatus is a completion state, not an NVENCSTATUS error code.
            if (!bytes || !output.bitstreamSizeInBytes || output.outputTimeStamp != picture.inputTimeStamp ||
                output.temporalId != 0 || (force_key && !key)) {
                f.nvEncUnlockBitstream(session_.handle(), buffer.output);
                return std::unexpected(DriverError{"Unexpected encoder output", NV_ENC_ERR_GENERIC});
            }
            Encoded encoded{webrtc::EncodedImageBuffer::Create(bytes, output.bitstreamSizeInBytes), key};
            status = f.nvEncUnlockBitstream(session_.handle(), buffer.output);
            if (status != NV_ENC_SUCCESS)
                return std::unexpected(DriverError{"nvEncUnlockBitstream", status});
            return encoded;
        }

        class NvencEncoder final : public webrtc::VideoEncoder {
        public:
            NvencEncoder(std::shared_ptr<NvencApi> api,
                         int device,
                         std::shared_ptr<D3dDevice> d3d,
                         const webrtc::SdpVideoFormat& format,
                         std::shared_ptr<HardwareEncoding> hardware);
            ~NvencEncoder() override;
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
            int fail(const std::string& operation, int status);
            int timed_out(const char* operation);
            void close();
            std::optional<webrtc::CodecSpecificInfo>
            codec_info(webrtc::EncodedImage& image,
                       bool key,
                       std::optional<webrtc::ScalableVideoController::LayerFrameConfig>& layer);

            std::shared_ptr<NvencApi> api_;
            const int device_;
            std::shared_ptr<D3dDevice> d3d_;
            const VideoCodec codec_type_;
            const bool h264_main_;
            const webrtc::H264PacketizationMode h264_mode_;
            std::shared_ptr<HardwareEncoding> hardware_;
            utils::DeadlineWorker worker_;
            std::shared_ptr<Core> core_;
            State state_{State::Closed};
            webrtc::VideoCodec codec_{};
            webrtc::EncodedImageCallback* callback_{};
            int width_{};
            int height_{};
            Colour colour_;
            bool textures_{};
            uint32_t sent_{};
            uint32_t bitrate_{};
            double fps_{};
            std::unique_ptr<webrtc::ScalableVideoController> controller_;
            webrtc::H264BitstreamParser parser_;
        };

        VideoCodec codec_of(const webrtc::SdpVideoFormat& format) {
            return webrtc::PayloadStringToCodecType(format.name) == webrtc::kVideoCodecH264 ? VideoCodec::H264
                                                                                            : VideoCodec::Av1;
        }

        bool main_profile(const webrtc::SdpVideoFormat& format) {
            const auto id = webrtc::ParseSdpForH264ProfileLevelId(format.parameters);
            return id && id->profile == webrtc::H264Profile::kProfileMain;
        }

        NvencEncoder::NvencEncoder(std::shared_ptr<NvencApi> api,
                                   int device,
                                   std::shared_ptr<D3dDevice> d3d,
                                   const webrtc::SdpVideoFormat& format,
                                   std::shared_ptr<HardwareEncoding> hardware)
            : api_(std::move(api))
            , device_(device)
            , d3d_(std::move(d3d))
            , codec_type_(codec_of(format))
            , h264_main_(main_profile(format))
            , h264_mode_(h264_packetization_mode(format).value_or(webrtc::H264PacketizationMode::SingleNalUnit))
            , hardware_(std::move(hardware)) {}
        NvencEncoder::~NvencEncoder() { close(); }

        void NvencEncoder::close() {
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
            controller_.reset();
        }

        int32_t NvencEncoder::Release() {
            close();
            state_ = State::Closed;
            return WEBRTC_VIDEO_CODEC_OK;
        }

        int NvencEncoder::fail(const std::string& operation, int status) {
            if (state_ != State::Failed)
                RTC_LOG(LS_WARNING) << "NVENC: " << operation << " (" << status << "); falling back to software";
            if (device_fault(status))
                hardware_->mark_broken(operation.c_str());
            close();
            state_ = State::Failed;
            return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
        }

        int NvencEncoder::timed_out(const char* operation) {
            RTC_LOG(LS_WARNING) << "NVENC: " << operation << " timed out; falling back to software";
            hardware_->mark_broken(operation);
            abandon_nvenc(std::move(core_));
            core_.reset();
            controller_.reset();
            state_ = State::Failed;
            return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
        }

        int NvencEncoder::initialize(int width, int height) {
            close();
            if (hardware_->broken())
                return fail("hardware device unavailable", NV_ENC_ERR_DEVICE_NOT_EXIST);
            core_ = std::make_shared<Core>(api_, d3d_);
            const OpenParams
                params{codec_type_, h264_main_, width, height, std::max(1U, bitrate_), fps_, colour_, textures_};
            auto opened = worker_.run(kHardwareInitDeadline, [core = core_, ordinal = device_, params] {
                return core->open(ordinal, params);
            });
            if (!opened)
                return timed_out("open");
            if (!*opened)
                return fail(opened->error().operation, opened->error().status);
            width_ = width;
            height_ = height;
            sent_ = 0;
            if (textures_)
                RTC_LOG(LS_INFO) << "NVENC: encoding Direct3D 11 textures (zero-copy) at " << width << "x" << height;
            if (codec_type_ == VideoCodec::Av1)
                controller_ = webrtc::CreateScalabilityStructure(webrtc::ScalabilityMode::kL1T1);
            state_ = bitrate_ ? State::Encoding : State::Paused;
            return WEBRTC_VIDEO_CODEC_OK;
        }

        int NvencEncoder::InitEncode(const webrtc::VideoCodec* codec, const Settings&) {
            Release();
            if (!codec || codec->codecType != webrtc_codec(codec_type_) || codec->width < 2 || codec->height < 2 ||
                codec->width % 2 || codec->height % 2 || codec->maxFramerate == 0 ||
                codec->maxFramerate > std::numeric_limits<uint32_t>::max() / 1000 ||
                codec->startBitrate > std::numeric_limits<uint32_t>::max() / 1000 ||
                codec->maxBitrate > std::numeric_limits<uint32_t>::max() / 1000)
                return WEBRTC_VIDEO_CODEC_ERR_PARAMETER;
            if (codec->numberOfSimulcastStreams > 1)
                return WEBRTC_VIDEO_CODEC_ERR_SIMULCAST_PARAMETERS_NOT_SUPPORTED;
            if (hardware_->broken() ||
                (codec_type_ == VideoCodec::H264 && h264_mode_ != webrtc::H264PacketizationMode::NonInterleaved)) {
                state_ = State::Failed;
                return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
            }
            if (codec->GetScalabilityMode().value_or(webrtc::ScalabilityMode::kL1T1) != webrtc::ScalabilityMode::kL1T1)
                return fail("Only L1T1 is supported", NV_ENC_ERR_UNSUPPORTED_PARAM);
            codec_ = *codec;
            bitrate_ = codec_.startBitrate * 1000;
            if (codec_.maxBitrate)
                bitrate_ = std::min(bitrate_, codec_.maxBitrate * 1000);
            fps_ = codec_.maxFramerate;
            colour_ = {};
            textures_ = false;
            width_ = codec_.width;
            height_ = codec_.height;
            sent_ = 0;
            // The first requested frame selects the native input path and opens
            // the session. Inactive simulcast layers need no encoder resources.
            state_ = bitrate_ ? State::Encoding : State::Paused;
            return WEBRTC_VIDEO_CODEC_OK;
        }

        int32_t NvencEncoder::RegisterEncodeCompleteCallback(webrtc::EncodedImageCallback* callback) {
            callback_ = callback;
            return WEBRTC_VIDEO_CODEC_OK;
        }

        void NvencEncoder::SetRates(const RateControlParameters& rates) {
            if (state_ == State::Closed || state_ == State::Failed)
                return;
            uint32_t bitrate = rates.bitrate.get_sum_bps();
            if (!bitrate) {
                bitrate_ = 0;
                close();
                sent_ = 0;
                state_ = State::Paused;
                return;
            }
            if (!std::isfinite(rates.framerate_fps) || rates.framerate_fps < 1 ||
                rates.framerate_fps > std::numeric_limits<uint32_t>::max() / 1000)
                return;
            if (rates.bitrate.GetBitrate(0, 0) != bitrate) {
                fail("Only L1T1 rates are supported", NV_ENC_ERR_UNSUPPORTED_PARAM);
                return;
            }
            if (codec_.maxBitrate)
                bitrate = std::min(bitrate, codec_.maxBitrate * 1000);
            if (state_ == State::Encoding && bitrate_ == bitrate && fps_ == rates.framerate_fps)
                return;
            if (!core_) {
                bitrate_ = bitrate;
                fps_ = rates.framerate_fps;
                state_ = State::Encoding;
                return;
            }
            const double fps = rates.framerate_fps;
            auto reconfigured = worker_.run(kHardwareFrameDeadline, [core = core_, bitrate, fps] {
                return core->reconfigure(bitrate, fps, false);
            });
            if (!reconfigured) {
                timed_out("nvEncReconfigureEncoder");
                return;
            }
            if (!*reconfigured) {
                fail(reconfigured->error().operation, reconfigured->error().status);
                return;
            }
            bitrate_ = bitrate;
            fps_ = fps;
            state_ = State::Encoding;
        }

        std::optional<webrtc::CodecSpecificInfo>
        NvencEncoder::codec_info(webrtc::EncodedImage& image,
                                 bool key,
                                 std::optional<webrtc::ScalableVideoController::LayerFrameConfig>& layer) {
            switch (codec_type_) {
                case VideoCodec::Av1: {
                    if (key)
                        layer->Keyframe();
                    webrtc::CodecSpecificInfo info;
                    info.codecType = webrtc::kVideoCodecAV1;
                    info.scalability_mode = webrtc::ScalabilityMode::kL1T1;
                    info.generic_frame_info = controller_->OnEncodeDone(*layer);
                    if (key)
                        info.template_structure = controller_->DependencyStructure();
                    return info;
                }
                case VideoCodec::H264:
                    h264_set_qp(parser_, image);
                    return h264_codec_info(h264_mode_, key);
            }
            LOG_ERROR() << "codec_info: no codec " << static_cast<int>(codec_type_);
            return std::nullopt;
        }

        int32_t NvencEncoder::Encode(const webrtc::VideoFrame& frame,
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
                return fail("Invalid input dimensions", NV_ENC_ERR_INVALID_PARAM);
            const Colour colour = colour_of(frame.color_space());
            const auto buffer = frame.video_frame_buffer();
            const bool textures = texture_frame(*buffer, d3d_);
            if (!core_ || frame.width() != width_ || frame.height() != height_ || colour != colour_ ||
                textures != textures_) {
                colour_ = colour;
                textures_ = textures;
                const int result = initialize(frame.width(), frame.height());
                if (result != WEBRTC_VIDEO_CODEC_OK)
                    return result;
            }
            webrtc::scoped_refptr<webrtc::I420BufferInterface> i420;
            if (!textures) {
                i420 = buffer->ToI420();
                if (!i420)
                    return fail("I420 conversion failed", NV_ENC_ERR_INVALID_PARAM);
            }
            const bool requested_key =
                frame_types &&
                std::ranges::find(*frame_types, webrtc::VideoFrameType::kVideoFrameKey) != frame_types->end();
            std::optional<webrtc::ScalableVideoController::LayerFrameConfig> layer;
            if (controller_)
                layer = controller_->NextFrameConfig(requested_key).front();
            const bool force_key = layer ? layer->IsKeyframe() : requested_key || sent_ == 0;
            auto result = worker_.run(kHardwareFrameDeadline,
                                      [core = core_, i420, buffer, timestamp = frame.rtp_timestamp(), force_key] {
                                          return i420 ? core->encode(*i420, timestamp, force_key)
                                                      : core->encode_texture(*buffer, timestamp, force_key);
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
            const auto info = codec_info(encoded, key, layer);
            if (!info)
                return fail("Unknown codec", NV_ENC_ERR_UNSUPPORTED_PARAM);
            const auto delivered = callback_->OnEncodedImage(encoded, &*info);
            return delivered.error == webrtc::EncodedImageCallback::Result::OK ? WEBRTC_VIDEO_CODEC_OK
                                                                               : WEBRTC_VIDEO_CODEC_ERROR;
        }

        webrtc::VideoEncoder::EncoderInfo NvencEncoder::GetEncoderInfo() const {
            EncoderInfo info;
            info.implementation_name = "NVENC";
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

    std::unique_ptr<webrtc::VideoEncoder> create_nvenc_encoder(std::shared_ptr<NvencApi> api,
                                                               int device,
                                                               const webrtc::SdpVideoFormat& format,
                                                               std::shared_ptr<HardwareEncoding> hardware,
                                                               std::shared_ptr<D3dDevice> d3d) {
        return std::make_unique<NvencEncoder>(std::move(api), device, std::move(d3d), format, std::move(hardware));
    }
} // namespace driscord::media::detail
