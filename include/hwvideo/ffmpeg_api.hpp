#pragma once

#include <memory>

#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/buffer.h>
#include <libavutil/dict.h>
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/opt.h>
#include <libavutil/pixfmt.h>
}

#if !defined(AV_FRAME_FLAG_CORRUPT)
#define AV_FRAME_FLAG_CORRUPT (1 << 0)
#endif

namespace hwvideo {

    struct FfmpegApi {
        std::shared_ptr<void> avutil;
        std::shared_ptr<void> avcodec;

        decltype(&::avcodec_version) avcodec_version = nullptr;
        decltype(&::avutil_version) avutil_version = nullptr;
        decltype(&::avcodec_find_decoder_by_name) avcodec_find_decoder_by_name = nullptr;
        decltype(&::avcodec_find_encoder_by_name) avcodec_find_encoder_by_name = nullptr;
        decltype(&::avcodec_get_hw_config) avcodec_get_hw_config = nullptr;
        decltype(&::avcodec_alloc_context3) avcodec_alloc_context3 = nullptr;
        decltype(&::avcodec_free_context) avcodec_free_context = nullptr;
        decltype(&::avcodec_open2) avcodec_open2 = nullptr;
        decltype(&::avcodec_send_packet) avcodec_send_packet = nullptr;
        decltype(&::avcodec_receive_frame) avcodec_receive_frame = nullptr;
        decltype(&::avcodec_send_frame) avcodec_send_frame = nullptr;
        decltype(&::avcodec_receive_packet) avcodec_receive_packet = nullptr;
        decltype(&::avcodec_get_hw_frames_parameters) avcodec_get_hw_frames_parameters = nullptr;
        decltype(&::av_packet_alloc) av_packet_alloc = nullptr;
        decltype(&::av_packet_free) av_packet_free = nullptr;
        decltype(&::av_packet_unref) av_packet_unref = nullptr;
        decltype(&::av_frame_alloc) av_frame_alloc = nullptr;
        decltype(&::av_frame_free) av_frame_free = nullptr;
        decltype(&::av_frame_unref) av_frame_unref = nullptr;
        decltype(&::av_frame_clone) av_frame_clone = nullptr;
        decltype(&::av_frame_get_buffer) av_frame_get_buffer = nullptr;
        decltype(&::av_buffer_create) av_buffer_create = nullptr;
        decltype(&::av_buffer_ref) av_buffer_ref = nullptr;
        decltype(&::av_buffer_unref) av_buffer_unref = nullptr;
        decltype(&::av_hwdevice_ctx_alloc) av_hwdevice_ctx_alloc = nullptr;
        decltype(&::av_hwdevice_ctx_init) av_hwdevice_ctx_init = nullptr;
        decltype(&::av_hwdevice_ctx_create) av_hwdevice_ctx_create = nullptr;
        decltype(&::av_hwframe_ctx_alloc) av_hwframe_ctx_alloc = nullptr;
        decltype(&::av_hwframe_ctx_init) av_hwframe_ctx_init = nullptr;
        decltype(&::av_hwframe_get_buffer) av_hwframe_get_buffer = nullptr;
        decltype(&::av_hwframe_map) av_hwframe_map = nullptr;
        decltype(&::av_hwframe_transfer_data) av_hwframe_transfer_data = nullptr;
        decltype(&::av_opt_set_int) av_opt_set_int = nullptr;
        decltype(&::av_dict_set) av_dict_set = nullptr;
        decltype(&::av_dict_free) av_dict_free = nullptr;
    };

    [[nodiscard]] std::shared_ptr<const FfmpegApi> load_ffmpeg_api();

} // namespace hwvideo
#else
namespace hwvideo {
    struct FfmpegApi {};
    [[nodiscard]] inline std::shared_ptr<const FfmpegApi> load_ffmpeg_api() { return nullptr; }
} // namespace hwvideo
#endif
