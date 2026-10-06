#include "media/video/codecs/nvenc_encoder.hpp"
#include "media/video/codecs/nvenc_api.hpp"

#include "api/video/i420_buffer.h"
#include "modules/video_coding/include/video_codec_interface.h"
#include "modules/video_coding/include/video_error_codes.h"
#include "modules/video_coding/svc/create_scalability_structure.h"
#include "rtc_base/logging.h"
#include "third_party/libyuv/include/libyuv/convert.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace driscord::media::detail {
    namespace {
        class NvencEncoder final : public webrtc::VideoEncoder {
        public:
            NvencEncoder(std::shared_ptr<NvencApi> api, int device);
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
            struct Buffer {
                NV_ENC_INPUT_PTR input{};
                NV_ENC_OUTPUT_PTR output{};
            };
            int initialize(int width, int height);
            int fail(const char* operation, int status);
            void close();
            void set_rate_config(uint32_t bitrate, double fps);

            std::shared_ptr<NvencApi> api_;
            const int device_;
            NvencSession session_;
            State state_{State::Closed};
            webrtc::VideoCodec codec_{};
            webrtc::EncodedImageCallback* callback_{};
            NV_ENC_INITIALIZE_PARAMS params_{};
            NV_ENC_CONFIG config_{};
            std::array<Buffer, 4> buffers_{};
            uint32_t frame_index_{};
            uint32_t bitrate_{};
            double fps_{};
            std::unique_ptr<webrtc::ScalableVideoController> controller_;
        };

        NvencEncoder::NvencEncoder(std::shared_ptr<NvencApi> api, int device)
            : api_(std::move(api))
            , device_(device)
            , session_(api_) {}
        NvencEncoder::~NvencEncoder() { close(); }

        void NvencEncoder::close() {
            for (auto& buffer : buffers_) {
                if (buffer.input)
                    api_->functions.nvEncDestroyInputBuffer(session_.handle(), buffer.input);
                if (buffer.output)
                    api_->functions.nvEncDestroyBitstreamBuffer(session_.handle(), buffer.output);
                buffer = {};
            }
            session_.close();
            controller_.reset();
        }

        int32_t NvencEncoder::Release() {
            close();
            state_ = State::Closed;
            return WEBRTC_VIDEO_CODEC_OK;
        }

        int NvencEncoder::fail(const char* operation, int status) {
            if (state_ != State::Failed)
                RTC_LOG(LS_WARNING) << "NVENC: " << operation << " (" << status << "); falling back to software AV1";
            close();
            state_ = State::Failed;
            return WEBRTC_VIDEO_CODEC_FALLBACK_SOFTWARE;
        }

        void NvencEncoder::set_rate_config(uint32_t bitrate, double fps) {
            params_.frameRateNum = static_cast<uint32_t>(std::llround(fps * 1000));
            params_.frameRateDen = 1000;
            auto& rc = config_.rcParams;
            rc.averageBitRate = bitrate;
            rc.maxBitRate = bitrate;
            rc.vbvBufferSize = std::max(1U, static_cast<uint32_t>(bitrate / fps));
            rc.vbvInitialDelay = rc.vbvBufferSize;
        }

        int NvencEncoder::initialize(int width, int height) {
            close();
            if (auto opened = session_.open(device_); !opened)
                return fail(opened.error().c_str(), -1);
            const auto& f = api_->functions;
            NV_ENC_PRESET_CONFIG preset{};
            preset.version = NV_ENC_PRESET_CONFIG_VER;
            preset.presetCfg.version = NV_ENC_CONFIG_VER;
            auto status = f.nvEncGetEncodePresetConfigEx(session_.handle(),
                                                         NV_ENC_CODEC_AV1_GUID,
                                                         NV_ENC_PRESET_P4_GUID,
                                                         NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY,
                                                         &preset);
            if (status != NV_ENC_SUCCESS)
                return fail("nvEncGetEncodePresetConfigEx", status);
            config_ = preset.presetCfg;
            config_.version = NV_ENC_CONFIG_VER;
            config_.profileGUID = NV_ENC_AV1_PROFILE_MAIN_GUID;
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
            auto& av1 = config_.encodeCodecConfig.av1Config;
            av1 = {};
            av1.level = NV_ENC_LEVEL_AV1_AUTOSELECT;
            av1.chromaFormatIDC = 1;
            av1.inputBitDepth = NV_ENC_BIT_DEPTH_8;
            av1.outputBitDepth = NV_ENC_BIT_DEPTH_8;
            av1.colorPrimaries = NV_ENC_VUI_COLOR_PRIMARIES_UNSPECIFIED;
            av1.transferCharacteristics = NV_ENC_VUI_TRANSFER_CHARACTERISTIC_UNSPECIFIED;
            av1.matrixCoefficients = NV_ENC_VUI_MATRIX_COEFFS_UNSPECIFIED;
            av1.idrPeriod = NVENC_INFINITE_GOPLENGTH;
            av1.repeatSeqHdr = 1;
            av1.maxNumRefFramesInDPB = 1;
            av1.numFwdRefs = NV_ENC_NUM_REF_FRAMES_1;
            av1.numBwdRefs = NV_ENC_NUM_REF_FRAMES_1;
            params_ = {};
            params_.version = NV_ENC_INITIALIZE_PARAMS_VER;
            params_.encodeGUID = NV_ENC_CODEC_AV1_GUID;
            params_.presetGUID = NV_ENC_PRESET_P4_GUID;
            params_.tuningInfo = NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY;
            params_.encodeWidth = params_.darWidth = params_.maxEncodeWidth = width;
            params_.encodeHeight = params_.darHeight = params_.maxEncodeHeight = height;
            params_.enablePTD = 1;
            params_.encodeConfig = &config_;
            set_rate_config(std::max(1U, bitrate_), fps_);
            status = f.nvEncInitializeEncoder(session_.handle(), &params_);
            if (status != NV_ENC_SUCCESS)
                return fail("nvEncInitializeEncoder", status);
            for (auto& buffer : buffers_) {
                NV_ENC_CREATE_INPUT_BUFFER input{};
                input.version = NV_ENC_CREATE_INPUT_BUFFER_VER;
                input.width = width;
                input.height = height;
                input.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;
                status = f.nvEncCreateInputBuffer(session_.handle(), &input);
                if (status != NV_ENC_SUCCESS)
                    return fail("nvEncCreateInputBuffer", status);
                buffer.input = input.inputBuffer;
                NV_ENC_CREATE_BITSTREAM_BUFFER output{};
                output.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
                status = f.nvEncCreateBitstreamBuffer(session_.handle(), &output);
                if (status != NV_ENC_SUCCESS)
                    return fail("nvEncCreateBitstreamBuffer", status);
                buffer.output = output.bitstreamBuffer;
            }
            controller_ = webrtc::CreateScalabilityStructure(webrtc::ScalabilityMode::kL1T1);
            frame_index_ = 0;
            state_ = bitrate_ ? State::Encoding : State::Paused;
            return WEBRTC_VIDEO_CODEC_OK;
        }

        int NvencEncoder::InitEncode(const webrtc::VideoCodec* codec, const Settings&) {
            Release();
            if (!codec || codec->codecType != webrtc::kVideoCodecAV1 || codec->width < 2 || codec->height < 2 ||
                codec->width % 2 || codec->height % 2 || codec->maxFramerate == 0 ||
                codec->maxFramerate > std::numeric_limits<uint32_t>::max() / 1000 ||
                codec->startBitrate > std::numeric_limits<uint32_t>::max() / 1000 ||
                codec->maxBitrate > std::numeric_limits<uint32_t>::max() / 1000)
                return WEBRTC_VIDEO_CODEC_ERR_PARAMETER;
            if (codec->numberOfSimulcastStreams > 1)
                return WEBRTC_VIDEO_CODEC_ERR_SIMULCAST_PARAMETERS_NOT_SUPPORTED;
            if (codec->GetScalabilityMode().value_or(webrtc::ScalabilityMode::kL1T1) != webrtc::ScalabilityMode::kL1T1)
                return fail("Only L1T1 is supported", NV_ENC_ERR_UNSUPPORTED_PARAM);
            codec_ = *codec;
            bitrate_ = codec_.startBitrate * 1000;
            if (codec_.maxBitrate)
                bitrate_ = std::min(bitrate_, codec_.maxBitrate * 1000);
            fps_ = codec_.maxFramerate;
            return initialize(codec_.width, codec_.height);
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
            const bool resume = state_ == State::Paused;
            set_rate_config(bitrate, rates.framerate_fps);
            NV_ENC_RECONFIGURE_PARAMS reconfigure{};
            reconfigure.version = NV_ENC_RECONFIGURE_PARAMS_VER;
            reconfigure.reInitEncodeParams = params_;
            reconfigure.forceIDR = resume;
            const auto status = api_->functions.nvEncReconfigureEncoder(session_.handle(), &reconfigure);
            if (status != NV_ENC_SUCCESS) {
                fail("nvEncReconfigureEncoder", status);
                return;
            }
            bitrate_ = bitrate;
            fps_ = rates.framerate_fps;
            if (resume)
                controller_ = webrtc::CreateScalabilityStructure(webrtc::ScalabilityMode::kL1T1);
            state_ = State::Encoding;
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
            if (frame.width() != static_cast<int>(params_.encodeWidth) ||
                frame.height() != static_cast<int>(params_.encodeHeight)) {
                const int result = initialize(frame.width(), frame.height());
                if (result != WEBRTC_VIDEO_CODEC_OK)
                    return result;
            }
            const auto i420 = frame.video_frame_buffer()->ToI420();
            if (!i420)
                return fail("I420 conversion failed", NV_ENC_ERR_INVALID_PARAM);
            const auto& f = api_->functions;
            const auto& buffer = buffers_[frame_index_ % buffers_.size()];
            NV_ENC_LOCK_INPUT_BUFFER input{};
            input.version = NV_ENC_LOCK_INPUT_BUFFER_VER;
            input.inputBuffer = buffer.input;
            auto status = f.nvEncLockInputBuffer(session_.handle(), &input);
            if (status != NV_ENC_SUCCESS)
                return fail("nvEncLockInputBuffer", status);
            if (!input.bufferDataPtr || input.pitch < params_.encodeWidth ||
                input.pitch > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
                f.nvEncUnlockInputBuffer(session_.handle(), buffer.input);
                return fail("Invalid NV12 input buffer", NV_ENC_ERR_INVALID_PARAM);
            }
            auto* y = static_cast<uint8_t*>(input.bufferDataPtr);
            const int copied = libyuv::I420ToNV12(i420->DataY(),
                                                  i420->StrideY(),
                                                  i420->DataU(),
                                                  i420->StrideU(),
                                                  i420->DataV(),
                                                  i420->StrideV(),
                                                  y,
                                                  input.pitch,
                                                  y + static_cast<size_t>(input.pitch) * frame.height(),
                                                  input.pitch,
                                                  frame.width(),
                                                  frame.height());
            status = f.nvEncUnlockInputBuffer(session_.handle(), buffer.input);
            if (status != NV_ENC_SUCCESS)
                return fail("nvEncUnlockInputBuffer", status);
            if (copied)
                return fail("I420ToNV12", copied);
            const bool requested_key =
                frame_types &&
                std::ranges::find(*frame_types, webrtc::VideoFrameType::kVideoFrameKey) != frame_types->end();
            auto layer = controller_->NextFrameConfig(requested_key).front();
            NV_ENC_PIC_PARAMS picture{};
            picture.version = NV_ENC_PIC_PARAMS_VER;
            picture.inputBuffer = buffer.input;
            picture.outputBitstream = buffer.output;
            picture.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;
            picture.inputWidth = params_.encodeWidth;
            picture.inputHeight = params_.encodeHeight;
            picture.inputPitch = input.pitch;
            picture.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
            picture.inputTimeStamp = frame.rtp_timestamp();
            picture.frameIdx = frame_index_++;
            if (layer.IsKeyframe())
                picture.encodePicFlags = NV_ENC_PIC_FLAG_FORCEIDR | NV_ENC_PIC_FLAG_OUTPUT_SPSPPS;
            status = f.nvEncEncodePicture(session_.handle(), &picture);
            if (status != NV_ENC_SUCCESS)
                return fail("nvEncEncodePicture", status);
            NV_ENC_LOCK_BITSTREAM output{};
            output.version = NV_ENC_LOCK_BITSTREAM_VER;
            output.outputBitstream = buffer.output;
            status = f.nvEncLockBitstream(session_.handle(), &output);
            if (status != NV_ENC_SUCCESS)
                return fail("nvEncLockBitstream", status);
            const bool key = output.pictureType == NV_ENC_PIC_TYPE_IDR || output.pictureType == NV_ENC_PIC_TYPE_I;
            if (!output.bitstreamBufferPtr || !output.bitstreamSizeInBytes || output.hwEncodeStatus ||
                output.outputTimeStamp != picture.inputTimeStamp || output.temporalId != 0 ||
                (layer.IsKeyframe() && !key)) {
                f.nvEncUnlockBitstream(session_.handle(), buffer.output);
                return fail("Unexpected AV1 output", NV_ENC_ERR_GENERIC);
            }
            webrtc::EncodedImage encoded;
            encoded.SetEncodedData(
                webrtc::EncodedImageBuffer::Create(static_cast<const uint8_t*>(output.bitstreamBufferPtr),
                                                   output.bitstreamSizeInBytes));
            status = f.nvEncUnlockBitstream(session_.handle(), buffer.output);
            if (status != NV_ENC_SUCCESS)
                return fail("nvEncUnlockBitstream", status);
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
            encoded._frameType =
                key ? webrtc::VideoFrameType::kVideoFrameKey : webrtc::VideoFrameType::kVideoFrameDelta;
            encoded.qp_ = -1;
            encoded.timing_.flags = webrtc::VideoSendTiming::kInvalid;
            if (key)
                layer.Keyframe();
            webrtc::CodecSpecificInfo info;
            info.codecType = webrtc::kVideoCodecAV1;
            info.scalability_mode = webrtc::ScalabilityMode::kL1T1;
            info.generic_frame_info = controller_->OnEncodeDone(layer);
            if (key)
                info.template_structure = controller_->DependencyStructure();
            const auto result = callback_->OnEncodedImage(encoded, &info);
            return result.error == webrtc::EncodedImageCallback::Result::OK ? WEBRTC_VIDEO_CODEC_OK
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

    std::unique_ptr<webrtc::VideoEncoder> create_nvenc_encoder(std::shared_ptr<NvencApi> api, int device) {
        return std::make_unique<NvencEncoder>(std::move(api), device);
    }
} // namespace driscord::media::detail
