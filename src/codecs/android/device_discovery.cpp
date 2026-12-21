#include "hwvideo/backends.hpp"
#include "hwvideo/decoder.hpp"
#include "hwvideo/device_discovery.hpp"

namespace hwvideo {
    namespace detail {
        void append_platform_encoders(std::vector<VideoEncoderInfo>&, const NvencLoader&, bool) {}

        std::expected<HardwareDevice, std::string>
        probe_platform_device(const NvencLoader&, const std::string&, VideoEncodingMode) {
            return std::unexpected("Hardware video encoding is unavailable on Android");
        }
    } // namespace detail

    std::expected<HardwareDevice, std::string> probe_auto_for(const NvencLoader&, VideoCodec) {
        return std::unexpected("Hardware video encoding is unavailable on Android");
    }

    std::vector<VideoEncoderInfo> platform_h264_encoders() { return {}; }
    std::shared_ptr<EncoderBackend> create_platform_h264_backend(const std::string&) { return nullptr; }
    DecodeSupport hardware_decode_support(int64_t) { return {}; }

#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
    std::unique_ptr<FfmpegFrames> create_decode_frames(std::shared_ptr<const FfmpegApi>, int64_t) { return nullptr; }
#endif
} // namespace hwvideo
