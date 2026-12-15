#pragma once

#include "media/types.hpp"
#include "media/video/gpu/frame_geometry.hpp"

#include "api/scoped_refptr.h"
#include "api/video/video_frame_buffer.h"

#include <CoreVideo/CoreVideo.h>
#include <VideoToolbox/VTPixelTransferSession.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>

namespace driscord::media::detail {

    class CvPixelFrameBuffer : public webrtc::VideoFrameBuffer {
    public:
        CvPixelFrameBuffer(CVPixelBufferRef retained, TextureView view);
        ~CvPixelFrameBuffer() override;

        [[nodiscard]] static const CvPixelFrameBuffer* from(const webrtc::VideoFrameBuffer& buffer);

        Type type() const override;
        int width() const override;
        int height() const override;
        webrtc::scoped_refptr<webrtc::I420BufferInterface> ToI420() override;
        webrtc::scoped_refptr<webrtc::VideoFrameBuffer> GetMappedFrameBuffer(std::span<Type> types) override;
        webrtc::scoped_refptr<webrtc::VideoFrameBuffer> CropAndScale(int offset_x,
                                                                     int offset_y,
                                                                     int crop_width,
                                                                     int crop_height,
                                                                     int scaled_width,
                                                                     int scaled_height) override;
        std::string storage_representation() const override;

        [[nodiscard]] CVPixelBufferRef pixel_buffer() const;
        [[nodiscard]] const TextureView& view() const;
        [[nodiscard]] bool whole() const;
        [[nodiscard]] GpuVideoFrameView gpu_view(int64_t timestamp_us) const;

    private:
        webrtc::scoped_refptr<webrtc::NV12BufferInterface> mapped_nv12();

        CVPixelBufferRef const buffer_;
        const TextureView view_;
        std::once_flag nv12_once_;
        webrtc::scoped_refptr<webrtc::NV12BufferInterface> nv12_;
    };

    class CvPreviewTransfer {
    public:
        CvPreviewTransfer() = default;
        ~CvPreviewTransfer();
        CvPreviewTransfer(const CvPreviewTransfer&) = delete;
        CvPreviewTransfer& operator=(const CvPreviewTransfer&) = delete;

        [[nodiscard]] bool read(const CvPixelFrameBuffer& frame, FrameSize size, std::span<uint8_t> bgra);

    private:
        VTPixelTransferSessionRef session_ = nullptr;
    };

    [[nodiscard]] std::shared_ptr<const GpuFrame> pixel_buffer_frame(CVPixelBufferRef buffer);

} // namespace driscord::media::detail
