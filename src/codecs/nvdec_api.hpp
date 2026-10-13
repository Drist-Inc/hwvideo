#pragma once

#include "api/video/resolution.h"
#include "api/video_codecs/sdp_video_format.h"

#include <ffnvcodec/dynlink_cuda.h>
#include <ffnvcodec/dynlink_cuviddec.h>
#include <ffnvcodec/dynlink_nvcuvid.h>

#include <cstddef>
#include <memory>
#include <optional>

namespace driscord::media::detail {
    struct HardwareDevice;

    inline constexpr CUresult kCudaErrorNotSupported = static_cast<CUresult>(801);

    struct NvdecApi {
        using AllocateHost = CUresult(CUDAAPI*)(void**, size_t);
        using FreeHost = CUresult(CUDAAPI*)(void*);

        std::shared_ptr<void> cuda;
        std::shared_ptr<void> cuvid;
        tcuInit* init{};
        tcuDeviceGetCount* device_count{};
        tcuDeviceGet* device_get{};
        tcuDeviceGetLuid* device_luid{};
        tcuCtxCreate_v2* context_create{};
        tcuCtxPushCurrent_v2* context_push{};
        tcuCtxPopCurrent_v2* context_pop{};
        tcuCtxDestroy_v2* context_destroy{};
        tcuMemcpy2D_v2* copy{};
        AllocateHost host_allocate{};
        FreeHost host_free{};
        tcuvidGetDecoderCaps* caps{};
        tcuvidCreateVideoParser* parser_create{};
        tcuvidParseVideoData* parse{};
        tcuvidDestroyVideoParser* parser_destroy{};
        tcuvidCreateDecoder* decoder_create{};
        tcuvidDestroyDecoder* decoder_destroy{};
        tcuvidReconfigureDecoder* decoder_reconfigure{};
        tcuvidDecodePicture* decode{};
        tcuvidGetDecodeStatus* decode_status{};
        tcuvidMapVideoFrame64* map{};
        tcuvidUnmapVideoFrame64* unmap{};
    };

    [[nodiscard]] std::shared_ptr<NvdecApi> load_nvdec_api();
    [[nodiscard]] std::optional<cudaVideoCodec> nvdec_codec(const webrtc::SdpVideoFormat& format);
    [[nodiscard]] bool nvdec_adapter(const HardwareDevice& hardware);
    [[nodiscard]] std::optional<CUdevice> nvdec_device(const NvdecApi& api, const HardwareDevice& hardware);
    [[nodiscard]] CUVIDDECODECAPS nvdec_caps(const NvdecApi& api, cudaVideoCodec codec);
    [[nodiscard]] const char* nvdec_rejection(const CUVIDDECODECAPS& caps, int width = 0, int height = 0);
    [[nodiscard]] bool nvdec_decodes(const HardwareDevice& device,
                                     const webrtc::SdpVideoFormat& format,
                                     std::optional<webrtc::Resolution> resolution = std::nullopt);
} // namespace driscord::media::detail
