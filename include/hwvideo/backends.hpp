#pragma once

#include "hwvideo/device_discovery.hpp"
#include "hwvideo/encoder.hpp"
#include "hwvideo/ffmpeg_api.hpp"
#include "hwvideo/nvenc_api.hpp"

#include <expected>
#include <memory>
#include <string>
#include <vector>

namespace hwvideo {

    struct D3dDevice;

    // Unified cross-platform factory: constructs the appropriate EncoderBackend for any
    // HardwareDevice returned by probe_device() / probe_auto() / probe_auto_for().
    [[nodiscard]] std::expected<std::shared_ptr<EncoderBackend>, std::string>
    create_encoder_backend(const HardwareDevice& device);

    [[nodiscard]] std::shared_ptr<EncoderBackend> create_nvenc_backend(std::shared_ptr<NvencApi> api,
                                                                       int device_ordinal,
                                                                       std::shared_ptr<D3dDevice> d3d = nullptr);

    // Synchronous host input. The writer may access the driver's planes only during the call.
    class NvencHostEncoder : public EncoderBackend {
    public:
        using Writer = bool (*)(const void* source, uint8_t* y, uint8_t* uv, int pitch, int width, int height) noexcept;

        // Open with native=false. A failed write unlocks the buffer without submitting a picture.
        [[nodiscard]] virtual std::expected<EncodedPacket, EncoderFault>
        encode_nv12(const void* source, Writer write, uint32_t timestamp, bool force_key) = 0;
    };

#if defined(__linux__) && !defined(__ANDROID__) && defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC
#define HWVIDEO_HAS_NVENC_HOST_ENCODER 1
    [[nodiscard]] std::shared_ptr<NvencHostEncoder>
    create_nvenc_host_encoder(std::shared_ptr<NvencApi> api, int device_ordinal);
#endif

    [[nodiscard]] std::vector<VideoEncoderInfo> platform_h264_encoders();
    [[nodiscard]] std::shared_ptr<EncoderBackend> create_platform_h264_backend(const std::string& id);

#if defined(__linux__) && !defined(__ANDROID__)
    [[nodiscard]] std::shared_ptr<EncoderBackend>
    create_vaapi_backend(const std::string& id, std::shared_ptr<const FfmpegApi> api = nullptr);
#endif

#if defined(_WIN32)
    [[nodiscard]] std::shared_ptr<EncoderBackend> create_mf_backend(std::shared_ptr<D3dDevice> d3d,
                                                                    std::string mft_name);
#endif

} // namespace hwvideo
