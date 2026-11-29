#pragma once

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/dict.h>
#include <libavutil/hwcontext.h>
#include <libavutil/opt.h>
}

#include <memory>

#define DRISCORD_FFMPEG_CODEC_FUNCTIONS(X)                                                                             \
    X(avcodec_version)                                                                                                 \
    X(avcodec_find_encoder_by_name)                                                                                    \
    X(avcodec_find_decoder_by_name)                                                                                    \
    X(avcodec_get_hw_config)                                                                                           \
    X(avcodec_get_hw_frames_parameters)                                                                                \
    X(avcodec_alloc_context3)                                                                                          \
    X(avcodec_free_context)                                                                                            \
    X(avcodec_open2)                                                                                                   \
    X(avcodec_send_frame)                                                                                              \
    X(avcodec_receive_packet)                                                                                          \
    X(avcodec_send_packet)                                                                                             \
    X(avcodec_receive_frame)                                                                                           \
    X(av_packet_alloc)                                                                                                 \
    X(av_packet_free)                                                                                                  \
    X(av_packet_unref)
#define DRISCORD_FFMPEG_UTIL_FUNCTIONS(X)                                                                              \
    X(avutil_version)                                                                                                  \
    X(av_dict_set)                                                                                                     \
    X(av_dict_free)                                                                                                    \
    X(av_frame_alloc)                                                                                                  \
    X(av_frame_free)                                                                                                   \
    X(av_frame_unref)                                                                                                  \
    X(av_frame_clone)                                                                                                  \
    X(av_frame_get_buffer)                                                                                             \
    X(av_buffer_ref)                                                                                                   \
    X(av_buffer_unref)                                                                                                 \
    X(av_hwdevice_ctx_create)                                                                                          \
    X(av_hwdevice_ctx_alloc)                                                                                           \
    X(av_hwdevice_ctx_init)                                                                                            \
    X(av_hwframe_ctx_alloc)                                                                                            \
    X(av_hwframe_ctx_init)                                                                                             \
    X(av_hwframe_get_buffer)                                                                                           \
    X(av_hwframe_map)                                                                                                  \
    X(av_hwframe_transfer_data)                                                                                        \
    X(av_opt_set_int)                                                                                                  \
    X(av_opt_set)

namespace driscord::media::detail {

    struct FfmpegApi {
        FfmpegApi() = default;
        ~FfmpegApi();
        FfmpegApi(const FfmpegApi&) = delete;
        FfmpegApi& operator=(const FfmpegApi&) = delete;

        void* codec = nullptr;
        void* util = nullptr;
#define DRISCORD_FFMPEG_DECLARE(name) decltype(&::name) name = nullptr;
        DRISCORD_FFMPEG_CODEC_FUNCTIONS(DRISCORD_FFMPEG_DECLARE)
        DRISCORD_FFMPEG_UTIL_FUNCTIONS(DRISCORD_FFMPEG_DECLARE)
#undef DRISCORD_FFMPEG_DECLARE
    };

    [[nodiscard]] std::shared_ptr<const FfmpegApi> load_ffmpeg_api();

} // namespace driscord::media::detail
