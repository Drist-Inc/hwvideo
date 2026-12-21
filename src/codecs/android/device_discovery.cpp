#include "hwvideo/backends.hpp"
#include "hwvideo/device_discovery.hpp"

namespace hwvideo {
    namespace detail {
        void append_platform_encoders(std::vector<VideoEncoderInfo>&, const NvencLoader&, bool) {}

        std::expected<HardwareDevice, std::string>
        probe_platform_device(const NvencLoader&, const std::string&, VideoEncodingMode) {
            return std::unexpected("Hardware video encoding is unavailable on Android");
        }
    } // namespace detail

    std::expected<HardwareDevice, std::string> probe_auto(const NvencLoader&, bool) {
        return std::unexpected("Hardware video encoding is unavailable on Android");
    }

    std::vector<VideoEncoderInfo> platform_h264_encoders() { return {}; }
    std::shared_ptr<EncoderBackend> create_platform_h264_backend(const std::string&) { return nullptr; }
    DecodeSupport hardware_decode_support(int64_t) { return {}; }
} // namespace hwvideo
