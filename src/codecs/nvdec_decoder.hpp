#pragma once

#include "api/video/resolution.h"
#include "api/video_codecs/sdp_video_format.h"
#include "api/video_codecs/video_decoder.h"

#include <ffnvcodec/dynlink_cuda.h>
#include <ffnvcodec/dynlink_cuviddec.h>
#include <ffnvcodec/dynlink_nvcuvid.h>

#include <cstddef>
#include <memory>
#include <optional>

namespace driscord::media::detail {
    struct HardwareDevice;
    class DecodeResolutionLimit;

    // nv-codec-headers exposes only a subset of CUresult, omitting this CUDA code.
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

    [[nodiscard]] std::optional<webrtc::Resolution> nvdec_source_resolution(const webrtc::VideoFrameBuffer& buffer);

    [[nodiscard]] bool nvdec_decodes(const HardwareDevice& device,
                                     const webrtc::SdpVideoFormat& format,
                                     std::optional<webrtc::Resolution> resolution = std::nullopt);
    [[nodiscard]] std::unique_ptr<webrtc::VideoDecoder>
    create_nvdec_decoder(const HardwareDevice& device,
                         const webrtc::SdpVideoFormat& format,
                         std::shared_ptr<const DecodeResolutionLimit> limit = {});
    [[nodiscard]] std::unique_ptr<webrtc::VideoDecoder>
    create_nvdec_decoder(std::shared_ptr<NvdecApi> api,
                         int device,
                         const webrtc::SdpVideoFormat& format,
                         std::shared_ptr<const DecodeResolutionLimit> limit = {});
} // namespace driscord::media::detail
