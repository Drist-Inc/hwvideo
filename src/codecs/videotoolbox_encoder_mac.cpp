#include "media/video/codecs/h264_bitstream.hpp"
#include "media/video/codecs/platform_h264.hpp"
#include "media/video/codecs/platform_h264_session.hpp"
#include <CoreFoundation/CoreFoundation.h>
#include <CoreMedia/CoreMedia.h>
#include <CoreVideo/CoreVideo.h>
#include <VideoToolbox/VideoToolbox.h>
#include <charconv>
#include <cstring>
#include <mutex>
#include <optional>
#include <utility>

namespace driscord::media::detail {
    namespace {
        std::string text(CFStringRef value) {
            if (!value)
                return {};
            std::string result(static_cast<size_t>(
                                   CFStringGetMaximumSizeForEncoding(CFStringGetLength(value), kCFStringEncodingUTF8)) +
                                   1,
                               '\0');
            if (!CFStringGetCString(value, result.data(), static_cast<CFIndex>(result.size()), kCFStringEncodingUTF8))
                return {};
            result.resize(std::strlen(result.c_str()));
            return result;
        }
        struct Encoder {
            std::string id;
            std::string name;
            std::optional<int64_t> gpu;
        };
        std::string selection_id(const Encoder& encoder) {
            return "videotoolbox:" + encoder.id + (encoder.gpu ? "|" + std::to_string(*encoder.gpu) : "");
        }
        std::vector<Encoder> encoders() {
            CFArrayRef list = nullptr;
            if (VTCopyVideoEncoderList(nullptr, &list) != noErr || !list)
                return {};
            std::vector<Encoder> result;
            for (CFIndex i = 0; i < CFArrayGetCount(list); ++i) {
                auto entry = static_cast<CFDictionaryRef>(CFArrayGetValueAtIndex(list, i));
                auto hardware =
                    static_cast<CFBooleanRef>(CFDictionaryGetValue(entry, kVTVideoEncoderList_IsHardwareAccelerated));
                auto type = static_cast<CFNumberRef>(CFDictionaryGetValue(entry, kVTVideoEncoderList_CodecType));
                int32_t codec = 0;
                if (!hardware || !CFBooleanGetValue(hardware) || !type ||
                    !CFNumberGetValue(type, kCFNumberSInt32Type, &codec) ||
                    codec != static_cast<int32_t>(kCMVideoCodecType_H264))
                    continue;
                Encoder encoder{
                    text(static_cast<CFStringRef>(CFDictionaryGetValue(entry, kVTVideoEncoderList_EncoderID))),
                    text(static_cast<CFStringRef>(CFDictionaryGetValue(entry, kVTVideoEncoderList_DisplayName))),
                    std::nullopt};
                if (auto gpu =
                        static_cast<CFNumberRef>(CFDictionaryGetValue(entry, kVTVideoEncoderList_GPURegistryID))) {
                    int64_t value = 0;
                    if (CFNumberGetValue(gpu, kCFNumberSInt64Type, &value))
                        encoder.gpu = value;
                }
                if (!encoder.id.empty())
                    result.push_back(std::move(encoder));
            }
            CFRelease(list);
            return result;
        }
        class VideoToolboxSession final : public PlatformH264Session {
        public:
            explicit VideoToolboxSession(Encoder encoder);
            ~VideoToolboxSession() override;
            std::expected<void, std::string> open(const H264Settings& settings) override;
            std::expected<H264Output, std::string> encode(const webrtc::I420BufferInterface& frame, bool key) override;
            void close() override;
            std::string name() const override;

        private:
            static void
            output(void* context, void*, OSStatus status, VTEncodeInfoFlags flags, CMSampleBufferRef sample);
            void receive(CMSampleBufferRef sample);
            const Encoder encoder_;
            VTCompressionSessionRef session_ = nullptr;
            unsigned fps_ = 30;
            int64_t pts_ = 0;
            std::mutex mutex_;
            std::vector<uint8_t> bytes_;
            std::string error_;
        };
        VideoToolboxSession::VideoToolboxSession(Encoder encoder)
            : encoder_(std::move(encoder)) {}
        VideoToolboxSession::~VideoToolboxSession() { close(); }
        std::string VideoToolboxSession::name() const { return encoder_.name + " / VideoToolbox H.264"; }
        void VideoToolboxSession::close() {
            if (session_) {
                VTCompressionSessionInvalidate(session_);
                CFRelease(std::exchange(session_, nullptr));
            }
        }
        std::expected<void, std::string> VideoToolboxSession::open(const H264Settings& settings) {
            close();
            auto specification = CFDictionaryCreateMutable(kCFAllocatorDefault,
                                                           0,
                                                           &kCFTypeDictionaryKeyCallBacks,
                                                           &kCFTypeDictionaryValueCallBacks);
            auto id = CFStringCreateWithCString(kCFAllocatorDefault, encoder_.id.c_str(), kCFStringEncodingUTF8);
            CFDictionarySetValue(specification, kVTVideoEncoderSpecification_EncoderID, id);
            CFDictionarySetValue(specification,
                                 kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder,
                                 kCFBooleanTrue);
            CFRelease(id);
            if (encoder_.gpu) {
                auto gpu = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &*encoder_.gpu);
                CFDictionarySetValue(specification, kVTVideoEncoderSpecification_RequiredEncoderGPURegistryID, gpu);
                CFRelease(gpu);
            }
            auto attributes = CFDictionaryCreateMutable(kCFAllocatorDefault,
                                                        0,
                                                        &kCFTypeDictionaryKeyCallBacks,
                                                        &kCFTypeDictionaryValueCallBacks);
            const int32_t pixel_format = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
            auto format = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &pixel_format);
            CFDictionarySetValue(attributes, kCVPixelBufferPixelFormatTypeKey, format);
            CFRelease(format);
            auto surface = CFDictionaryCreate(kCFAllocatorDefault,
                                              nullptr,
                                              nullptr,
                                              0,
                                              &kCFTypeDictionaryKeyCallBacks,
                                              &kCFTypeDictionaryValueCallBacks);
            CFDictionarySetValue(attributes, kCVPixelBufferIOSurfacePropertiesKey, surface);
            CFRelease(surface);
            const auto created = VTCompressionSessionCreate(kCFAllocatorDefault,
                                                            settings.width,
                                                            settings.height,
                                                            kCMVideoCodecType_H264,
                                                            specification,
                                                            attributes,
                                                            nullptr,
                                                            &VideoToolboxSession::output,
                                                            this,
                                                            &session_);
            CFRelease(specification);
            CFRelease(attributes);
            if (created != noErr || !session_)
                return std::unexpected("Cannot create hardware VideoToolbox session: " + std::to_string(created));
            if (VTSessionSetProperty(session_, kVTCompressionPropertyKey_RealTime, kCFBooleanTrue) != noErr ||
                VTSessionSetProperty(session_, kVTCompressionPropertyKey_AllowFrameReordering, kCFBooleanFalse) !=
                    noErr ||
                VTSessionSetProperty(session_,
                                     kVTCompressionPropertyKey_ProfileLevel,
                                     settings.main_profile ? kVTProfileLevel_H264_Main_AutoLevel
                                                           : kVTProfileLevel_H264_Baseline_AutoLevel) != noErr)
                return std::unexpected("VideoToolbox rejected the low-latency H.264 configuration");
            const auto number = [this](CFStringRef key, int64_t value) {
                auto stored = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &value);
                const auto status = VTSessionSetProperty(session_, key, stored);
                CFRelease(stored);
                return status;
            };
            number(kVTCompressionPropertyKey_MaxFrameDelayCount, 0);
            if (number(kVTCompressionPropertyKey_ExpectedFrameRate, settings.fps) != noErr ||
                number(kVTCompressionPropertyKey_AverageBitRate, settings.bitrate) != noErr ||
                number(kVTCompressionPropertyKey_MaxKeyFrameInterval, settings.fps * 10) != noErr ||
                VTCompressionSessionPrepareToEncodeFrames(session_) != noErr)
                return std::unexpected("VideoToolbox rejected the encoding rates");
            CFTypeRef accelerated = nullptr;
            const auto checked = VTSessionCopyProperty(session_,
                                                       kVTCompressionPropertyKey_UsingHardwareAcceleratedVideoEncoder,
                                                       kCFAllocatorDefault,
                                                       &accelerated);
            const bool hardware = checked == noErr && accelerated && CFGetTypeID(accelerated) == CFBooleanGetTypeID() &&
                                  CFBooleanGetValue(static_cast<CFBooleanRef>(accelerated));
            if (accelerated)
                CFRelease(accelerated);
            if (!hardware)
                return std::unexpected("VideoToolbox selected a software encoder");
            fps_ = settings.fps;
            pts_ = 0;
            return {};
        }
        void VideoToolboxSession::output(void* context,
                                         void*,
                                         OSStatus status,
                                         VTEncodeInfoFlags flags,
                                         CMSampleBufferRef sample) {
            auto& self = *static_cast<VideoToolboxSession*>(context);
            std::scoped_lock lock(self.mutex_);
            if (status != noErr || (flags & kVTEncodeInfo_FrameDropped) || !sample ||
                !CMSampleBufferDataIsReady(sample)) {
                self.error_ = "VideoToolbox dropped or failed a frame: " + std::to_string(status);
                return;
            }
            self.receive(sample);
        }
        void VideoToolboxSession::receive(CMSampleBufferRef sample) {
            const auto description = CMSampleBufferGetFormatDescription(sample);
            size_t count = 0;
            int length_size = 0;
            const uint8_t* parameter = nullptr;
            size_t parameter_size = 0;
            if (CMVideoFormatDescriptionGetH264ParameterSetAtIndex(description,
                                                                   0,
                                                                   &parameter,
                                                                   &parameter_size,
                                                                   &count,
                                                                   &length_size) != noErr ||
                length_size < 1 || length_size > 4) {
                error_ = "Invalid VideoToolbox H.264 description";
                return;
            }
            const auto append = [this](const uint8_t* data, size_t size) {
                bytes_.insert(bytes_.end(), {0, 0, 0, 1});
                bytes_.insert(bytes_.end(), data, data + size);
            };
            for (size_t i = 0; i < count; ++i) {
                if (CMVideoFormatDescriptionGetH264ParameterSetAtIndex(description,
                                                                       i,
                                                                       &parameter,
                                                                       &parameter_size,
                                                                       nullptr,
                                                                       nullptr) != noErr) {
                    error_ = "Missing H.264 parameter set";
                    return;
                }
                append(parameter, parameter_size);
            }
            const auto block = CMSampleBufferGetDataBuffer(sample);
            if (!block) {
                error_ = "Missing VideoToolbox bitstream";
                return;
            }
            std::vector<uint8_t> data(CMBlockBufferGetDataLength(block));
            if (CMBlockBufferCopyDataBytes(block, 0, data.size(), data.data()) != noErr) {
                error_ = "Cannot read VideoToolbox bitstream";
                return;
            }
            size_t offset = 0;
            while (offset + static_cast<size_t>(length_size) <= data.size()) {
                uint32_t size = 0;
                for (int i = 0; i < length_size; ++i) size = (size << 8) | data[offset++];
                if (!size || size > data.size() - offset) {
                    error_ = "Invalid H.264 NAL length";
                    return;
                }
                append(data.data() + offset, size);
                offset += size;
            }
            if (offset != data.size())
                error_ = "Incomplete H.264 NAL unit";
        }
        std::expected<H264Output, std::string> VideoToolboxSession::encode(const webrtc::I420BufferInterface& frame,
                                                                           bool key) {
            {
                std::scoped_lock lock(mutex_);
                bytes_.clear();
                error_.clear();
            }
            CVPixelBufferRef input = nullptr;
            const auto pool = VTCompressionSessionGetPixelBufferPool(session_);
            if (!pool || CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &input) != kCVReturnSuccess)
                return std::unexpected("Cannot allocate VideoToolbox input");
            if (CVPixelBufferLockBaseAddress(input, 0) != kCVReturnSuccess) {
                CVPixelBufferRelease(input);
                return std::unexpected("Cannot lock VideoToolbox input");
            }
            auto* y_plane = static_cast<uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(input, 0));
            auto* uv_plane = static_cast<uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(input, 1));
            const auto y_stride = CVPixelBufferGetBytesPerRowOfPlane(input, 0),
                       uv_stride = CVPixelBufferGetBytesPerRowOfPlane(input, 1);
            for (int y = 0; y < frame.height(); ++y)
                std::memcpy(y_plane + y * y_stride, frame.DataY() + y * frame.StrideY(), frame.width());
            for (int y = 0; y < frame.ChromaHeight(); ++y) {
                auto* uv = uv_plane + y * uv_stride;
                const auto* u = frame.DataU() + y * frame.StrideU();
                const auto* v = frame.DataV() + y * frame.StrideV();
                for (int x = 0; x < frame.ChromaWidth(); ++x) {
                    uv[x * 2] = u[x];
                    uv[x * 2 + 1] = v[x];
                }
            }
            CVPixelBufferUnlockBaseAddress(input, 0);
            CFDictionaryRef properties = nullptr;
            if (key) {
                const void* keys[] = {kVTEncodeFrameOptionKey_ForceKeyFrame};
                const void* values[] = {kCFBooleanTrue};
                properties = CFDictionaryCreate(kCFAllocatorDefault,
                                                keys,
                                                values,
                                                1,
                                                &kCFTypeDictionaryKeyCallBacks,
                                                &kCFTypeDictionaryValueCallBacks);
            }
            const auto encoded = VTCompressionSessionEncodeFrame(session_,
                                                                 input,
                                                                 CMTimeMake(pts_++, fps_),
                                                                 CMTimeMake(1, fps_),
                                                                 properties,
                                                                 nullptr,
                                                                 nullptr);
            if (properties)
                CFRelease(properties);
            CVPixelBufferRelease(input);
            if (encoded != noErr || VTCompressionSessionCompleteFrames(session_, kCMTimeInvalid) != noErr)
                return std::unexpected("VideoToolbox encoding failed");
            std::scoped_lock lock(mutex_);
            if (!error_.empty())
                return std::unexpected(error_);
            if (bytes_.empty())
                return std::unexpected("VideoToolbox returned an empty frame");
            const bool idr = h264_has_idr(bytes_);
            if (key && !idr)
                return std::unexpected("VideoToolbox did not produce the requested IDR frame");
            return H264Output{webrtc::EncodedImageBuffer::Create(bytes_.data(), bytes_.size()), idr};
        }
    } // namespace
    std::shared_ptr<PlatformH264Session> create_platform_h264_session(const std::string& id) {
        for (auto& encoder : encoders()) {
            if (selection_id(encoder) == id)
                return std::make_shared<VideoToolboxSession>(std::move(encoder));
        }
        return nullptr;
    }
    std::vector<VideoEncoderInfo> platform_h264_encoders() {
        std::vector<VideoEncoderInfo> result;
        for (auto& encoder : encoders()) {
            auto session = std::make_shared<VideoToolboxSession>(encoder);
            if (session->open({128, 128, 1000000, 30, false}))
                result.push_back({selection_id(encoder), session->name()});
        }
        return result;
    }
} // namespace driscord::media::detail
