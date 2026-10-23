#include "media/video/codecs/nvenc_encoder.hpp"
#include "media/media_config.hpp"
#include "media/video/codecs/h264_bitstream.hpp"
#include "media/video/codecs/hardware_encoder.hpp"
#include "media/video/codecs/nvenc_api.hpp"

#if defined(_WIN32)
#include "media/video/gpu/d3d11_device_win.hpp"
#include "media/video/gpu/d3d11_frame_buffer_win.hpp"
#include <format>
#elif defined(__linux__)
#include "media/video/gpu/cuda_frames_linux.hpp"
#endif

#include "api/video/i420_buffer.h"
#include "third_party/libyuv/include/libyuv/convert.h"

#include <algorithm>
#include <array>
#include <chrono>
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
        using TraceClock = std::chrono::steady_clock;

        bool screen_trace_enabled() {
#if defined(_WIN32)
            wchar_t value[2]{};
            return GetEnvironmentVariableW(L"DRISCORD_SCREEN_TRACE", value, 2) == 1 && value[0] == L'1';
#else
            return false;
#endif
        }

        constexpr bool nvenc_rc_is_trusted() {
#if defined(_WIN32)
            return true;
#else
            return false;
#endif
        }

        struct CpuTiming {
            uint64_t calls = 0;
            int64_t total_us = 0;
            int64_t max_us = 0;

            void add(TraceClock::duration elapsed) {
                const auto us = std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
                ++calls;
                total_us += us;
                max_us = std::max(max_us, us);
            }

            int64_t average_us() const { return calls ? total_us / static_cast<int64_t>(calls) : 0; }
        };

        struct NvencTrace {
            const bool enabled = screen_trace_enabled();
            const bool trusted_rc = nvenc_rc_is_trusted();
            TraceClock::time_point reported = enabled ? TraceClock::now() : TraceClock::time_point{};
            TraceClock::time_point target_accounted = reported;
            uint32_t target_bps = 0;
            double configured_fps = 0;
            uint32_t vbv_bits = 0;
            double target_budget_bits = 0;
            uint64_t output_n = 0;
            uint64_t output_bytes = 0;
            uint64_t key_n = 0;
            CpuTiming frame;
            CpuTiming shared_nv12;
            CpuTiming map;
            CpuTiming picture;
            CpuTiming lock;
            CpuTiming unmap;

            TraceClock::time_point start() const { return enabled ? TraceClock::now() : TraceClock::time_point{}; }

            void record(CpuTiming& timing, TraceClock::time_point started) {
                if (enabled)
                    timing.add(TraceClock::now() - started);
            }

            void account_target(TraceClock::time_point now) {
                target_budget_bits += target_bps * std::chrono::duration<double>(now - target_accounted).count();
                target_accounted = now;
            }

            void accept_rates(uint32_t bitrate, double fps, uint32_t vbv) {
                if (!enabled)
                    return;
                account_target(TraceClock::now());
                target_bps = bitrate;
                configured_fps = fps;
                vbv_bits = vbv;
            }

            void stop_rates() {
                if (!enabled)
                    return;
                account_target(TraceClock::now());
                target_bps = 0;
                configured_fps = 0;
                vbv_bits = 0;
            }

            void output(const EncodedFrame& encoded) {
                if (!enabled)
                    return;
                ++output_n;
                output_bytes += encoded.data->size();
                if (encoded.key)
                    ++key_n;
            }

            void report(VideoCodec codec, bool native) {
                if (!enabled)
                    return;
                const auto now = TraceClock::now();
                if (now - reported < kScreenTraceInterval)
                    return;
                account_target(now);
                const double seconds = std::chrono::duration<double>(now - reported).count();
                const double output_bits = static_cast<double>(output_bytes) * 8;
                LOG_INFO() << "Screen trace NVENC codec=" << (codec == VideoCodec::Av1 ? "AV1" : "H264")
                           << " native=" << native << " window_ms="
                           << std::chrono::duration_cast<std::chrono::milliseconds>(now - reported).count()
                           << " frame_n=" << frame.calls << " frame_avg_us=" << frame.average_us()
                           << " frame_max_us=" << frame.max_us << " shared_nv12_n=" << shared_nv12.calls
                           << " shared_nv12_avg_us=" << shared_nv12.average_us()
                           << " shared_nv12_max_us=" << shared_nv12.max_us << " map_n=" << map.calls
                           << " map_avg_us=" << map.average_us() << " map_max_us=" << map.max_us
                           << " picture_n=" << picture.calls << " picture_avg_us=" << picture.average_us()
                           << " picture_max_us=" << picture.max_us << " lock_n=" << lock.calls
                           << " lock_avg_us=" << lock.average_us() << " lock_max_us=" << lock.max_us
                           << " unmap_n=" << unmap.calls << " unmap_avg_us=" << unmap.average_us()
                           << " unmap_max_us=" << unmap.max_us << " trusted_rc=" << trusted_rc
                           << " output_n=" << output_n << " output_bytes=" << output_bytes << " key_n=" << key_n
                           << " output_bps=" << output_bits / seconds << " target_bps=" << target_bps
                           << " target_avg_bps=" << target_budget_bits / seconds
                           << " target_budget_bits=" << target_budget_bits
                           << " rate_ratio=" << (target_budget_bits > 0 ? output_bits / target_budget_bits : 0)
                           << " configured_fps=" << configured_fps << " vbv_bits=" << vbv_bits;
                reported = now;
                target_budget_bits = 0;
                output_n = output_bytes = key_n = 0;
                frame = {};
                shared_nv12 = {};
                map = {};
                picture = {};
                lock = {};
                unmap = {};
            }
        };

        EncoderFault driver_error(std::string operation, int status) {
            return {std::move(operation) + " (" + std::to_string(status) + ")", status == NV_ENC_ERR_DEVICE_NOT_EXIST};
        }

        void* native_device(const std::shared_ptr<D3dDevice>& d3d) {
#if defined(_WIN32)
            return d3d ? d3d->device.Get() : nullptr;
#else
            (void) d3d;
            return nullptr;
#endif
        }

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

        bool native_frame(const webrtc::VideoFrameBuffer& buffer, const std::shared_ptr<D3dDevice>& d3d, int) {
            const auto* native = D3d11FrameBuffer::from(buffer);
            return native && d3d && native->device() == d3d->device.Get();
        }
#elif defined(__linux__)
        bool native_frame(const webrtc::VideoFrameBuffer& buffer, const std::shared_ptr<D3dDevice>&, int ordinal) {
            const auto* native = CudaFrameBuffer::from(buffer);
            return native && native->pool()->ordinal() == ordinal && native->whole();
        }
#else
        bool native_frame(const webrtc::VideoFrameBuffer&, const std::shared_ptr<D3dDevice>&, int) { return false; }
#endif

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

        void configure_av1(NV_ENC_CONFIG& config, const EncoderSettings& params) {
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

        void configure_h264(NV_ENC_CONFIG& config, const EncoderSettings& params) {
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

        void configure_codec(NV_ENC_CONFIG& config, const EncoderSettings& params) {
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

        class NvencBackend final : public EncoderBackend {
        public:
            NvencBackend(std::shared_ptr<NvencApi> api, int ordinal, std::shared_ptr<D3dDevice> d3d);
            ~NvencBackend() override;
            NvencBackend(const NvencBackend&) = delete;
            NvencBackend& operator=(const NvencBackend&) = delete;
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
            struct Buffer {
                NV_ENC_INPUT_PTR input{};
                NV_ENC_OUTPUT_PTR output{};
            };
            std::expected<EncodedFrame, EncoderFault>
            encode_i420(const webrtc::I420BufferInterface& i420, uint32_t rtp_timestamp, bool force_key);
            std::expected<EncodedFrame, EncoderFault>
            encode_native(const webrtc::VideoFrameBuffer& frame, uint32_t rtp_timestamp, bool force_key);
            std::expected<EncodedFrame, EncoderFault>
            encode_registered(NV_ENC_REGISTERED_PTR resource, uint32_t pitch, uint32_t rtp_timestamp, bool force_key);
            void set_rate_config(uint32_t bitrate, double fps);
            std::expected<EncodedFrame, EncoderFault> submit(NV_ENC_INPUT_PTR input,
                                                             NV_ENC_BUFFER_FORMAT format,
                                                             uint32_t pitch,
                                                             uint32_t rtp_timestamp,
                                                             bool force_key);

            std::shared_ptr<NvencApi> api_;
            const int ordinal_;
            std::shared_ptr<D3dDevice> d3d_;
            NvencSession session_;
            VideoCodec codec_{VideoCodec::Av1};
            bool native_{};
            NV_ENC_INITIALIZE_PARAMS params_{};
            NV_ENC_CONFIG config_{};
            std::array<Buffer, 4> buffers_{};
            uint32_t frame_index_{};
            NvencTrace trace_;
#if defined(_WIN32)
            struct SharedRegistration {
                NV_ENC_REGISTERED_PTR resource{};
                Microsoft::WRL::ComPtr<ID3D11Texture2D> texture;
                uint64_t allocation_revision = 0;
            };
            std::expected<void, EncoderFault> release_shared_registrations();
            std::array<SharedRegistration, kCaptureTextureSlots> shared_registered_{};
            uint64_t shared_pool_revision_ = 0;
            std::unique_ptr<D3d11EncoderInput> textures_;
            std::vector<NV_ENC_REGISTERED_PTR> registered_;
#elif defined(__linux__)
            struct SharedRegistration {
                NV_ENC_REGISTERED_PTR resource{};
                std::shared_ptr<CudaNv12Pool> pool;
            };
            std::expected<void, EncoderFault> release_shared_registrations();
            std::array<SharedRegistration, kCaptureTextureSlots> shared_registered_{};
            uint64_t shared_pool_revision_ = 0;
#endif
        };

        NvencBackend::NvencBackend(std::shared_ptr<NvencApi> api, int ordinal, std::shared_ptr<D3dDevice> d3d)
            : api_(std::move(api))
            , ordinal_(ordinal)
            , d3d_(std::move(d3d))
            , session_(api_) {}
        NvencBackend::~NvencBackend() { close(); }

        bool NvencBackend::deliver_later(EncodedOutput) { return false; }

        bool NvencBackend::native_input(const webrtc::VideoFrameBuffer& buffer) const {
            return native_frame(buffer, d3d_, ordinal_);
        }

        std::string NvencBackend::name() const { return "NVENC"; }

        bool NvencBackend::trusted_rate_control() const { return nvenc_rc_is_trusted(); }

        void NvencBackend::close() {
            trace_.stop_rates();
            {
                const NvencSession::Current current(session_);
#if defined(_WIN32) || defined(__linux__)
                (void) release_shared_registrations();
#endif
#if defined(_WIN32)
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
            }
            session_.close();
#if defined(_WIN32) || defined(__linux__)
            // A failed unregister must keep the texture alive until the
            // encoder session has released its remaining resource handles.
            shared_registered_ = {};
            shared_pool_revision_ = 0;
#endif
#if defined(_WIN32)
            textures_.reset();
#endif
        }

#if defined(_WIN32) || defined(__linux__)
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
#endif

        void NvencBackend::set_rate_config(uint32_t bitrate, double fps) {
            params_.frameRateNum = static_cast<uint32_t>(std::llround(fps * 1000));
            params_.frameRateDen = 1000;
            auto& rc = config_.rcParams;
            rc.averageBitRate = bitrate;
            rc.maxBitRate = bitrate;
            rc.vbvBufferSize = std::max(1U, static_cast<uint32_t>(bitrate / fps));
            rc.vbvInitialDelay = rc.vbvBufferSize;
        }

        std::expected<void, EncoderFault> NvencBackend::open(const EncoderSettings& open_params) {
            close();
            codec_ = open_params.codec;
            native_ = open_params.native;
            if (auto opened = session_.open(ordinal_, native_device(d3d_)); !opened) {
                auto fault = driver_error(opened.error().message, opened.error().status);
#if defined(_WIN32)
                if (d3d_) {
                    const HRESULT removed = d3d_->device->GetDeviceRemovedReason();
                    if (FAILED(removed)) {
                        fault.device_lost = true;
                        fault.message +=
                            std::format("; Direct3D 11 device removed (0x{:08X})", static_cast<uint32_t>(removed));
                    }
                }
#endif
                return std::unexpected(std::move(fault));
            }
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
                return std::unexpected(driver_error("nvEncInitializeEncoder", status));
            for (auto& buffer : buffers_) {
                if (!open_params.native) {
                    NV_ENC_CREATE_INPUT_BUFFER input{};
                    input.version = NV_ENC_CREATE_INPUT_BUFFER_VER;
                    input.width = open_params.width;
                    input.height = open_params.height;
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
            trace_.accept_rates(open_params.bitrate, open_params.fps, config_.rcParams.vbvBufferSize);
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
            trace_.accept_rates(bitrate, fps, config_.rcParams.vbvBufferSize);
            return RateChange::Applied;
        }

        std::expected<EncodedFrame, EncoderFault>
        NvencBackend::encode(const webrtc::VideoFrameBuffer& buffer, uint32_t rtp_timestamp, bool key) {
            const auto started = trace_.start();
            const NvencSession::Current current(session_);
            if (!current.entered())
                return std::unexpected(driver_error("cuCtxPushCurrent", NV_ENC_ERR_GENERIC));
            if (native_) {
                auto encoded = encode_native(buffer, rtp_timestamp, key);
                trace_.record(trace_.frame, started);
                if (encoded)
                    trace_.output(*encoded);
                trace_.report(codec_, native_);
                return encoded;
            }
            const auto* i420 = buffer.GetI420();
            if (!i420)
                return std::unexpected(driver_error("Not an I420 frame", NV_ENC_ERR_INVALID_PARAM));
            auto encoded = encode_i420(*i420, rtp_timestamp, key);
            trace_.record(trace_.frame, started);
            if (encoded)
                trace_.output(*encoded);
            trace_.report(codec_, native_);
            return encoded;
        }

        std::expected<EncodedFrame, EncoderFault>
        NvencBackend::encode_i420(const webrtc::I420BufferInterface& i420, uint32_t rtp_timestamp, bool force_key) {
            const auto& f = session_.functions();
            const auto& buffer = buffers_[frame_index_ % buffers_.size()];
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
                return std::unexpected(driver_error("nvEncUnlockInputBuffer", status));
            if (copied)
                return std::unexpected(driver_error("I420ToNV12", NV_ENC_ERR_INVALID_PARAM));
            return submit(buffer.input, NV_ENC_BUFFER_FORMAT_NV12, input.pitch, rtp_timestamp, force_key);
        }

        std::expected<EncodedFrame, EncoderFault>
        NvencBackend::encode_native(const webrtc::VideoFrameBuffer& frame, uint32_t rtp_timestamp, bool force_key) {
#if defined(_WIN32)
            const auto* native = D3d11FrameBuffer::from(frame);
            if (!native)
                return std::unexpected(driver_error("Not a Direct3D 11 frame", NV_ENC_ERR_INVALID_PARAM));
            const auto& f = session_.functions();
            if (shared_pool_revision_ != native->pool_revision()) {
                if (auto released = release_shared_registrations(); !released)
                    return std::unexpected(released.error());
                shared_pool_revision_ = native->pool_revision();
            }
            const auto shared_started = trace_.start();
            auto shared = native->shared_nv12();
            trace_.record(trace_.shared_nv12, shared_started);
            if (!shared)
                return std::unexpected(
                    driver_error("Shared BGRA to NV12 video processor", nvenc_status(shared.error(), d3d_)));
            NV_ENC_REGISTERED_PTR* resource = nullptr;
            ID3D11Texture2D* texture = nullptr;
            SharedRegistration* shared_registration = nullptr;
            if (*shared) {
                const auto& nv12 = **shared;
                if (nv12.slot_index >= shared_registered_.size())
                    return std::unexpected(driver_error("Invalid shared NV12 slot", NV_ENC_ERR_INVALID_PARAM));
                auto& registration = shared_registered_[nv12.slot_index];
                if (registration.resource && (registration.texture.Get() != nv12.texture.Get() ||
                                              registration.allocation_revision != nv12.allocation_revision)) {
                    const auto status = f.nvEncUnregisterResource(session_.handle(), registration.resource);
                    if (status != NV_ENC_SUCCESS)
                        return std::unexpected(driver_error("nvEncUnregisterResource", status));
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
                        return std::unexpected(driver_error("NV12 texture ring", nvenc_status(created.error(), d3d_)));
                    registered_.assign(kEncoderTextureRing, nullptr);
                }
                auto nv12 = textures_->convert(*native);
                if (!nv12)
                    return std::unexpected(
                        driver_error("BGRA to NV12 video processor", nvenc_status(nv12.error(), d3d_)));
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
                    return std::unexpected(driver_error("nvEncRegisterResource", registered));
                *resource = registration.registeredResource;
                if (shared_registration) {
                    shared_registration->texture = (**shared).texture;
                    shared_registration->allocation_revision = (**shared).allocation_revision;
                }
            }
            return encode_registered(*resource, params_.encodeWidth, rtp_timestamp, force_key);
#elif defined(__linux__)
            const auto* native = CudaFrameBuffer::from(frame);
            if (!native || !native->whole())
                return std::unexpected(driver_error("Not a whole CUDA NV12 frame", NV_ENC_ERR_INVALID_PARAM));
            const auto& pool = native->pool();
            const auto& slot = native->slot();
            if (pool->width() != static_cast<int>(params_.encodeWidth) ||
                pool->height() != static_cast<int>(params_.encodeHeight) || slot.index >= shared_registered_.size() ||
                slot.pitch % 4 || slot.pitch > std::numeric_limits<uint32_t>::max())
                return std::unexpected(driver_error("Invalid CUDA NV12 slot", NV_ENC_ERR_INVALID_PARAM));
            if (shared_pool_revision_ != pool->revision()) {
                if (auto released = release_shared_registrations(); !released)
                    return std::unexpected(released.error());
                shared_pool_revision_ = pool->revision();
            }
            auto& registration = shared_registered_[slot.index];
            if (!registration.resource) {
                NV_ENC_REGISTER_RESOURCE resource{};
                resource.version = NV_ENC_REGISTER_RESOURCE_VER;
                resource.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
                resource.width = params_.encodeWidth;
                resource.height = params_.encodeHeight;
                resource.pitch = static_cast<uint32_t>(slot.pitch);
                resource.resourceToRegister = reinterpret_cast<void*>(slot.nv12);
                resource.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
                resource.bufferUsage = NV_ENC_INPUT_IMAGE;
                const auto registered = session_.functions().nvEncRegisterResource(session_.handle(), &resource);
                if (registered != NV_ENC_SUCCESS)
                    return std::unexpected(driver_error("nvEncRegisterResource", registered));
                registration = {resource.registeredResource, pool};
            }
            return encode_registered(registration.resource,
                                     static_cast<uint32_t>(slot.pitch),
                                     rtp_timestamp,
                                     force_key);
#else
            (void) frame;
            (void) rtp_timestamp;
            (void) force_key;
            return std::unexpected(driver_error("Native frames need Windows or Linux", NV_ENC_ERR_UNSUPPORTED_PARAM));
#endif
        }

        std::expected<EncodedFrame, EncoderFault> NvencBackend::encode_registered(NV_ENC_REGISTERED_PTR resource,
                                                                                  uint32_t pitch,
                                                                                  uint32_t rtp_timestamp,
                                                                                  bool force_key) {
            const auto& f = session_.functions();
            NV_ENC_MAP_INPUT_RESOURCE mapping{};
            mapping.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
            mapping.registeredResource = resource;
            const auto started = trace_.start();
            const auto status = f.nvEncMapInputResource(session_.handle(), &mapping);
            trace_.record(trace_.map, started);
            if (status != NV_ENC_SUCCESS)
                return std::unexpected(driver_error("nvEncMapInputResource", status));
            struct Mapped {
                const NV_ENCODE_API_FUNCTION_LIST& functions;
                void* session;
                NV_ENC_INPUT_PTR input;
                NvencTrace& trace;
                ~Mapped() {
                    const auto started = trace.start();
                    functions.nvEncUnmapInputResource(session, input);
                    trace.record(trace.unmap, started);
                }
            } mapped{f, session_.handle(), mapping.mappedResource, trace_};
            return submit(mapping.mappedResource, mapping.mappedBufferFmt, pitch, rtp_timestamp, force_key);
        }

        std::expected<EncodedFrame, EncoderFault> NvencBackend::submit(NV_ENC_INPUT_PTR input,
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
            const auto picture_started = trace_.start();
            auto status = f.nvEncEncodePicture(session_.handle(), &picture);
            trace_.record(trace_.picture, picture_started);
            if (status != NV_ENC_SUCCESS)
                return std::unexpected(driver_error("nvEncEncodePicture", status));
            NV_ENC_LOCK_BITSTREAM output{};
            output.version = NV_ENC_LOCK_BITSTREAM_VER;
            output.outputBitstream = buffer.output;
            const auto lock_started = trace_.start();
            status = f.nvEncLockBitstream(session_.handle(), &output);
            trace_.record(trace_.lock, lock_started);
            if (status != NV_ENC_SUCCESS)
                return std::unexpected(driver_error("nvEncLockBitstream", status));
            const auto* bytes = static_cast<const uint8_t*>(output.bitstreamBufferPtr);
            bool key = output.pictureType == NV_ENC_PIC_TYPE_IDR || output.pictureType == NV_ENC_PIC_TYPE_I;
            if (bytes && output.bitstreamSizeInBytes && codec_ == VideoCodec::H264)
                key = h264_has_idr({bytes, output.bitstreamSizeInBytes});
            // hwEncodeStatus is a completion state, not an NVENCSTATUS error code.
            if (!bytes || !output.bitstreamSizeInBytes || output.outputTimeStamp != picture.inputTimeStamp ||
                output.temporalId != 0 || (force_key && !key)) {
                f.nvEncUnlockBitstream(session_.handle(), buffer.output);
                return std::unexpected(driver_error("Unexpected encoder output", NV_ENC_ERR_GENERIC));
            }
            EncodedFrame encoded{webrtc::EncodedImageBuffer::Create(bytes, output.bitstreamSizeInBytes), key};
            status = f.nvEncUnlockBitstream(session_.handle(), buffer.output);
            if (status != NV_ENC_SUCCESS)
                return std::unexpected(driver_error("nvEncUnlockBitstream", status));
            return encoded;
        }
    } // namespace

    std::unique_ptr<webrtc::VideoEncoder> create_nvenc_encoder(std::shared_ptr<NvencApi> api,
                                                               int device,
                                                               const webrtc::SdpVideoFormat& format,
                                                               std::shared_ptr<HardwareEncoding> hardware,
                                                               std::shared_ptr<D3dDevice> d3d) {
        return create_hardware_encoder(format, std::move(hardware), [api, device, d3d] {
            return std::make_shared<NvencBackend>(api, device, d3d);
        });
    }
} // namespace driscord::media::detail
