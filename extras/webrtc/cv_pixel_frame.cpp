#include "media/video/gpu/macos/cv_pixel_frame.hpp"

#include "utils/log.hpp"

#include "api/make_ref_counted.h"
#include "api/video/i420_buffer.h"
#include "api/video/nv12_buffer.h"
#include "libyuv/convert.h"

#include <algorithm>
#include <atomic>
#include <string_view>
#include <utility>

namespace driscord::media::detail {
    namespace {
        constexpr std::string_view kStorage = "Driscord CVPixelBuffer";

        class LockedNv12 : public webrtc::NV12BufferInterface {
        public:
            explicit LockedNv12(CVPixelBufferRef locked)
                : buffer_(CVPixelBufferRetain(locked))
                , y_(static_cast<const uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(locked, 0)))
                , uv_(static_cast<const uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(locked, 1)))
                , y_stride_(static_cast<int>(CVPixelBufferGetBytesPerRowOfPlane(locked, 0)))
                , uv_stride_(static_cast<int>(CVPixelBufferGetBytesPerRowOfPlane(locked, 1)))
                , width_(static_cast<int>(CVPixelBufferGetWidth(locked)))
                , height_(static_cast<int>(CVPixelBufferGetHeight(locked))) {}

            int width() const override { return width_; }
            int height() const override { return height_; }
            int StrideY() const override { return y_stride_; }
            int StrideUV() const override { return uv_stride_; }
            const uint8_t* DataY() const override { return y_; }
            const uint8_t* DataUV() const override { return uv_; }

            webrtc::scoped_refptr<webrtc::I420BufferInterface> ToI420() override {
                auto i420 = webrtc::I420Buffer::Create(width_, height_);
                if (libyuv::NV12ToI420(y_,
                                       y_stride_,
                                       uv_,
                                       uv_stride_,
                                       i420->MutableDataY(),
                                       i420->StrideY(),
                                       i420->MutableDataU(),
                                       i420->StrideU(),
                                       i420->MutableDataV(),
                                       i420->StrideV(),
                                       width_,
                                       height_) != 0)
                    return nullptr;
                return i420;
            }

        protected:
            ~LockedNv12() override {
                CVPixelBufferUnlockBaseAddress(buffer_, kCVPixelBufferLock_ReadOnly);
                CVPixelBufferRelease(buffer_);
            }

        private:
            CVPixelBufferRef const buffer_;
            const uint8_t* const y_;
            const uint8_t* const uv_;
            const int y_stride_;
            const int uv_stride_;
            const int width_;
            const int height_;
        };

        void warn_once(const char* message) {
            static std::atomic_flag warned;
            if (!warned.test_and_set())
                LOG_WARNING() << "CVPixelBuffer frames: " << message;
        }

        webrtc::scoped_refptr<webrtc::NV12BufferInterface> lock_planes(CVPixelBufferRef buffer) {
            const OSType format = CVPixelBufferGetPixelFormatType(buffer);
            if ((format != kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange &&
                 format != kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) ||
                CVPixelBufferGetPlaneCount(buffer) != 2) {
                warn_once("not an NV12 buffer");
                return nullptr;
            }
            if (CVPixelBufferLockBaseAddress(buffer, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
                warn_once("cannot lock the planes");
                return nullptr;
            }
            if (!CVPixelBufferGetBaseAddressOfPlane(buffer, 0) || !CVPixelBufferGetBaseAddressOfPlane(buffer, 1)) {
                CVPixelBufferUnlockBaseAddress(buffer, kCVPixelBufferLock_ReadOnly);
                warn_once("the planes have no address");
                return nullptr;
            }
            return webrtc::make_ref_counted<LockedNv12>(buffer);
        }

        bool inside(const PixelRect& rect, int width, int height) {
            return rect.x >= 0 && rect.y >= 0 && rect.width > 0 && rect.height > 0 && rect.x <= width - rect.width &&
                   rect.y <= height - rect.height;
        }
    } // namespace

    CvPixelFrameBuffer::CvPixelFrameBuffer(CVPixelBufferRef retained, TextureView view)
        : buffer_(retained)
        , view_(view) {}

    CvPixelFrameBuffer::~CvPixelFrameBuffer() { CVPixelBufferRelease(buffer_); }

    const CvPixelFrameBuffer* CvPixelFrameBuffer::from(const webrtc::VideoFrameBuffer& buffer) {
        return buffer.type() == Type::kNative && buffer.storage_representation() == kStorage
                   ? static_cast<const CvPixelFrameBuffer*>(&buffer)
                   : nullptr;
    }

    webrtc::VideoFrameBuffer::Type CvPixelFrameBuffer::type() const { return Type::kNative; }

    int CvPixelFrameBuffer::width() const { return view_.width; }

    int CvPixelFrameBuffer::height() const { return view_.height; }

    std::string CvPixelFrameBuffer::storage_representation() const { return std::string(kStorage); }

    CVPixelBufferRef CvPixelFrameBuffer::pixel_buffer() const { return buffer_; }

    const TextureView& CvPixelFrameBuffer::view() const { return view_; }

    bool CvPixelFrameBuffer::whole() const {
        const auto width = static_cast<int>(CVPixelBufferGetWidth(buffer_));
        const auto height = static_cast<int>(CVPixelBufferGetHeight(buffer_));
        return view_ == TextureView{{0, 0, width, height}, width, height};
    }

    CvPreviewTransfer::~CvPreviewTransfer() {
        if (session_) {
            VTPixelTransferSessionInvalidate(session_);
            CFRelease(session_);
        }
    }

    bool CvPreviewTransfer::read(const CvPixelFrameBuffer& frame, FrameSize size, std::span<uint8_t> bgra) {
        if (!frame.whole() || size.width <= 0 || size.height <= 0 ||
            bgra.size() < static_cast<size_t>(size.width) * size.height * 4)
            return false;
        if (!session_ && VTPixelTransferSessionCreate(kCFAllocatorDefault, &session_) != noErr)
            return false;
        // Transfer directly into the preview pool without mapping the source IOSurface.
        CVPixelBufferRef output = nullptr;
        if (CVPixelBufferCreateWithBytes(kCFAllocatorDefault,
                                         size.width,
                                         size.height,
                                         kCVPixelFormatType_32BGRA,
                                         bgra.data(),
                                         static_cast<size_t>(size.width) * 4,
                                         nullptr,
                                         nullptr,
                                         nullptr,
                                         &output) != kCVReturnSuccess)
            return false;
        const auto status = VTPixelTransferSessionTransferImage(session_, frame.pixel_buffer(), output);
        CVPixelBufferRelease(output);
        return status == noErr;
    }

    GpuVideoFrameView CvPixelFrameBuffer::gpu_view(int64_t timestamp_us) const {
        const auto width = static_cast<int>(CVPixelBufferGetWidth(buffer_));
        const auto height = static_cast<int>(CVPixelBufferGetHeight(buffer_));
        return {
            .frame = pixel_buffer_frame(buffer_),
            .width = width,
            .height = height,
            .encoded_width = width,
            .encoded_height = height,
            .timestamp_us = timestamp_us,
            .color = VideoColor::Bt709Limited,
        };
    }

    webrtc::scoped_refptr<webrtc::NV12BufferInterface> CvPixelFrameBuffer::mapped_nv12() {
        std::call_once(nv12_once_, [this] {
            if (!inside(view_.source,
                        static_cast<int>(CVPixelBufferGetWidth(buffer_)),
                        static_cast<int>(CVPixelBufferGetHeight(buffer_))) ||
                view_.width <= 0 || view_.height <= 0)
                return;
            auto locked = lock_planes(buffer_);
            if (!locked || whole()) {
                nv12_ = std::move(locked);
                return;
            }
            auto scaled = webrtc::NV12Buffer::Create(view_.width, view_.height);
            scaled->CropAndScaleFrom(*locked, view_.source.x, view_.source.y, view_.source.width, view_.source.height);
            nv12_ = std::move(scaled);
        });
        return nv12_;
    }

    webrtc::scoped_refptr<webrtc::I420BufferInterface> CvPixelFrameBuffer::ToI420() {
        const auto nv12 = mapped_nv12();
        return nv12 ? nv12->ToI420() : nullptr;
    }

    webrtc::scoped_refptr<webrtc::VideoFrameBuffer> CvPixelFrameBuffer::GetMappedFrameBuffer(std::span<Type> types) {
        const auto accepts = [types](Type type) { return std::ranges::find(types, type) != types.end(); };
        if (accepts(Type::kNV12)) {
            if (auto nv12 = mapped_nv12())
                return nv12;
        }
        if (accepts(Type::kI420))
            return ToI420();
        return nullptr;
    }

    webrtc::scoped_refptr<webrtc::VideoFrameBuffer> CvPixelFrameBuffer::CropAndScale(int offset_x,
                                                                                     int offset_y,
                                                                                     int crop_width,
                                                                                     int crop_height,
                                                                                     int scaled_width,
                                                                                     int scaled_height) {
        const auto next =
            crop_and_scale(view_, {offset_x, offset_y, crop_width, crop_height}, scaled_width, scaled_height);
        if (!next)
            return nullptr;
        return webrtc::make_ref_counted<CvPixelFrameBuffer>(CVPixelBufferRetain(buffer_), *next);
    }

} // namespace driscord::media::detail
