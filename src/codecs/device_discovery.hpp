#pragma once

#include "media/video/codecs/hardware_encoding.hpp"

#include <string_view>

namespace driscord::media::detail {
    std::optional<VideoEncodingMode> encoding_mode(std::string_view id);
    std::vector<VideoEncoderInfo> default_encoders();
    std::string nvenc_label(const NvencDevice& device);
    std::vector<VideoEncoderInfo> discover(const NvencLoader& load, bool h264);
    std::expected<HardwareDevice, std::string> probe(const NvencLoader& load, const std::string& id);
    std::expected<HardwareDevice, std::string> probe_auto(const NvencLoader& load, bool h264);
#if !defined(__ANDROID__)
    std::expected<HardwareDevice, std::string> probe_nvenc_device(const NvencLoader& load, const std::string& id);
#endif

    void append_platform_encoders(std::vector<VideoEncoderInfo>& result, const NvencLoader& load, bool h264);
    std::expected<HardwareDevice, std::string>
    probe_platform_device(const NvencLoader& load, const std::string& id, VideoEncodingMode mode);
} // namespace driscord::media::detail
