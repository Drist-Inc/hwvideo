#pragma once

#include "hwvideo/ffmpeg_api.hpp"
#include "hwvideo/health.hpp"
#include "hwvideo/types.hpp"

#include <chrono>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>

namespace hwvideo {

    struct EncodedInput {
        std::span<const uint8_t> data;
        // Caller-defined presentation/RTP timestamp preserved verbatim in DecodedCallback.
        uint32_t timestamp = 0;
        // Optional wall-clock timestamp in milliseconds (converted to microseconds when non-zero).
        int64_t ntp_time_ms = 0;
        bool keyframe = false;
        // Optional encoded picture dimensions (falls back to decoded AVFrame dimensions if 0).
        uint32_t encoded_width = 0;
        uint32_t encoded_height = 0;
        std::optional<VideoColor> color = std::nullopt;
    };

    enum class DecodeStatus : uint8_t
    {
        Ok,
        NeedKeyframe,
        NoOutput,
        InvalidInput,
        Uninitialized,
        FallbackSoftware,
    };

    using DecodedCallback = std::function<void(const GpuVideoFrameView& frame, int32_t decode_time_ms)>;

    class VideoDecoder {
    public:
        virtual ~VideoDecoder() = default;
        [[nodiscard]] virtual bool configure() = 0;
        virtual void set_callback(DecodedCallback callback) = 0;
        [[nodiscard]] virtual DecodeStatus decode(const EncodedInput& input) = 0;
        virtual void release() = 0;
        [[nodiscard]] virtual const char* name() const = 0;
        [[nodiscard]] virtual std::optional<DecoderFault> last_fault() const { return std::nullopt; }
    };

    using VideoDecoderFactory = std::function<std::unique_ptr<VideoDecoder>()>;

    struct ResilientDecoderConfig {
        std::chrono::milliseconds init_deadline = kHardwareInitDeadline;
        std::chrono::milliseconds frame_deadline = kHardwareFrameDeadline;
    };

    // Deadline-guarded, HardwareHealth-aware wrapper around synchronous VideoDecoder backends
    // (where decode() delivers any resulting frames via callback before returning, as FfmpegDecoder does).
    // Brings hardware decoding to the same unified fallback/circuit-breaker model as ResilientEncoder.
    class ResilientDecoder final {
    public:
        ResilientDecoder(VideoDecoderFactory factory, std::shared_ptr<HardwareHealth> health = nullptr);
        ~ResilientDecoder();
        ResilientDecoder(const ResilientDecoder&) = delete;
        ResilientDecoder& operator=(const ResilientDecoder&) = delete;

        [[nodiscard]] std::expected<void, DecoderFault> configure(const ResilientDecoderConfig& config = {});
        void set_callback(DecodedCallback callback);
        [[nodiscard]] DecodeStatus decode(const EncodedInput& input);
        void release();

        [[nodiscard]] std::string name() const;
        [[nodiscard]] bool failed() const;
        [[nodiscard]] std::optional<DecoderFault> last_fault() const;
        [[nodiscard]] const std::shared_ptr<HardwareHealth>& health() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
    class FfmpegFrames {
    public:
        virtual ~FfmpegFrames() = default;
        [[nodiscard]] virtual const char* name() const = 0;
        [[nodiscard]] virtual AVBufferRef* device(const FfmpegApi& api) = 0;
        [[nodiscard]] virtual AVPixelFormat format() const = 0;
        [[nodiscard]] virtual std::shared_ptr<const GpuFrame> take(const AVFrame& frame) = 0;
    };

    [[nodiscard]] const AVCodec* find_hardware_decoder(const FfmpegApi& api, VideoCodec codec, AVPixelFormat format);
#if defined(__linux__) && !defined(__ANDROID__)
#define HWVIDEO_HAS_NVDEC_HOST_READER 1
    // Serialize calls per reader. Do not reenter or change the current CUDA context in the callback.
    // The tightly packed planes are valid only until the callback returns.
    class NvdecHostReader final {
    public:
        using Consumer = bool (*)(void* destination, const uint8_t* y, const uint8_t* uv,
                                  int width, int first_row, int rows) noexcept;

        NvdecHostReader() = default;
        NvdecHostReader(const NvdecHostReader&) = delete;
        NvdecHostReader& operator=(const NvdecHostReader&) = delete;
        NvdecHostReader(NvdecHostReader&&) noexcept = default;
        NvdecHostReader& operator=(NvdecHostReader&&) noexcept = default;

        // On false discard any partial output. The original view is still available for read_back().
        [[nodiscard]] bool read_nv12(const GpuVideoFrameView& view, void* destination, Consumer consume);

    private:
        struct Staging;
        std::shared_ptr<Staging> staging_;
    };

#define HWVIDEO_HAS_NVDEC_ORDINAL 1
    // CUDA-only GPUs on hybrid laptops may have no DRM render node.
    [[nodiscard]] std::unique_ptr<FfmpegFrames> create_nvdec_frames(std::shared_ptr<const FfmpegApi> api, int ordinal);
#endif
    [[nodiscard]] std::unique_ptr<FfmpegFrames> create_decode_frames(std::shared_ptr<const FfmpegApi> api,
                                                                     int64_t render_adapter);
    [[nodiscard]] std::unique_ptr<VideoDecoder> create_ffmpeg_decoder(std::shared_ptr<const FfmpegApi> api,
                                                                      VideoCodec codec,
                                                                      std::unique_ptr<FfmpegFrames> frames);
#endif

    // Probes hardware decoding capabilities for `render_adapter`:
    // - Linux: DRM render node dev_t (0 = none -> returns {false, false}).
    // - Windows: DXGI adapter LUID (0 = first video-capable adapter).
    // - macOS: ignored (queries VideoToolbox system support).
    // - Android: always returns {false, false}.
    [[nodiscard]] DecodeSupport hardware_decode_support(int64_t render_adapter);

} // namespace hwvideo
