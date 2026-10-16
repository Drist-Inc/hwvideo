#include "media/media_config.hpp"
#include "media/video/codecs/h264_bitstream.hpp"
#include "media/video/codecs/platform_h264.hpp"
#include "media/video/gpu/cv_pixel_frame_mac.hpp"

#include "third_party/libyuv/include/libyuv/convert.h"

#include <CoreFoundation/CoreFoundation.h>
#include <CoreMedia/CoreMedia.h>
#include <CoreVideo/CoreVideo.h>
#include <VideoToolbox/VideoToolbox.h>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <optional>
#include <span>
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
        std::unexpected<EncoderFault> fault(std::string message) {
            return std::unexpected(EncoderFault{std::move(message), true});
        }

        std::expected<webrtc::scoped_refptr<webrtc::EncodedImageBuffer>, std::string>
        annex_b(CMSampleBufferRef sample) {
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
                length_size < 1 || length_size > 4)
                return std::unexpected("Invalid VideoToolbox H.264 description");
            std::vector<std::pair<const uint8_t*, size_t>> sets;
            size_t total = 0;
            for (size_t i = 0; i < count; ++i) {
                if (CMVideoFormatDescriptionGetH264ParameterSetAtIndex(description,
                                                                       i,
                                                                       &parameter,
                                                                       &parameter_size,
                                                                       nullptr,
                                                                       nullptr) != noErr)
                    return std::unexpected("Missing H.264 parameter set");
                sets.emplace_back(parameter, parameter_size);
                total += 4 + parameter_size;
            }
            const auto block = CMSampleBufferGetDataBuffer(sample);
            if (!block)
                return std::unexpected("Missing VideoToolbox bitstream");
            const size_t length = CMBlockBufferGetDataLength(block);
            char* pointer = nullptr;
            size_t contiguous = 0;
            std::vector<uint8_t> copy;
            const uint8_t* data = nullptr;
            if (CMBlockBufferGetDataPointer(block, 0, &contiguous, nullptr, &pointer) == noErr &&
                contiguous == length) {
                data = reinterpret_cast<const uint8_t*>(pointer);
            } else {
                copy.resize(length);
                if (CMBlockBufferCopyDataBytes(block, 0, length, copy.data()) != noErr)
                    return std::unexpected("Cannot read VideoToolbox bitstream");
                data = copy.data();
            }
            size_t offset = 0;
            while (offset + static_cast<size_t>(length_size) <= length) {
                uint32_t size = 0;
                for (int i = 0; i < length_size; ++i) size = (size << 8) | data[offset++];
                if (!size || size > length - offset)
                    return std::unexpected("Invalid H.264 NAL length");
                total += 4 + size;
                offset += size;
            }
            if (offset != length)
                return std::unexpected("Incomplete H.264 NAL unit");
            auto encoded = webrtc::EncodedImageBuffer::Create(total);
            uint8_t* out = encoded->data();
            const auto append = [&out](const uint8_t* source, size_t size) {
                *out++ = 0;
                *out++ = 0;
                *out++ = 0;
                *out++ = 1;
                std::memcpy(out, source, size);
                out += size;
            };
            for (const auto& [set, size] : sets) append(set, size);
            offset = 0;
            while (offset < length) {
                uint32_t size = 0;
                for (int i = 0; i < length_size; ++i) size = (size << 8) | data[offset++];
                append(data + offset, size);
                offset += size;
            }
            return encoded;
        }

        class VideoToolboxBackend final : public EncoderBackend {
        public:
            explicit VideoToolboxBackend(std::string id);
            ~VideoToolboxBackend() override;
            bool native_input(const webrtc::VideoFrameBuffer& buffer) const override;
            bool deliver_later(EncodedOutput output) override;
            std::expected<void, EncoderFault> open(const EncoderSettings& settings) override;
            std::expected<EncodedFrame, EncoderFault>
            encode(const webrtc::VideoFrameBuffer& buffer, uint32_t rtp_timestamp, bool key) override;
            std::expected<RateChange, EncoderFault> set_rates(uint32_t bitrate, double fps) override;
            void close() override;
            std::string name() const override;
            bool trusted_rate_control() const override;

        private:
            static void
            output(void* context, void* frame, OSStatus status, VTEncodeInfoFlags flags, CMSampleBufferRef sample);
            std::expected<void, EncoderFault>
            start(const Encoder& encoder, const EncoderSettings& settings, bool low_latency);
            OSStatus set_number(CFStringRef key, int64_t value);
            OSStatus apply_rates(uint32_t bitrate, unsigned fps);
            std::expected<CVPixelBufferRef, EncoderFault> input_buffer(const webrtc::VideoFrameBuffer& buffer);
            void set_colour(const EncoderColour& colour);
            const std::string id_;
            std::string name_;
            VTCompressionSessionRef session_ = nullptr;
            int width_ = 0;
            int height_ = 0;
            uint32_t bitrate_ = 0;
            unsigned fps_ = 30;
            std::mutex mutex_;
            std::condition_variable capacity_;
            EncodedOutput output_;
            int in_flight_ = 0;
            webrtc::scoped_refptr<webrtc::EncodedImageBufferInterface> encoded_;
            std::string error_;
        };
        VideoToolboxBackend::VideoToolboxBackend(std::string id)
            : id_(std::move(id))
            , name_(id_) {}
        VideoToolboxBackend::~VideoToolboxBackend() { close(); }
        bool VideoToolboxBackend::native_input(const webrtc::VideoFrameBuffer& buffer) const {
            const auto* frame = CvPixelFrameBuffer::from(buffer);
            return frame && frame->whole();
        }
        bool VideoToolboxBackend::deliver_later(EncodedOutput output) {
            std::scoped_lock lock(mutex_);
            output_ = std::move(output);
            return true;
        }
        std::string VideoToolboxBackend::name() const { return name_; }
        bool VideoToolboxBackend::trusted_rate_control() const { return true; }
        OSStatus VideoToolboxBackend::set_number(CFStringRef key, int64_t value) {
            auto stored = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &value);
            const auto status = VTSessionSetProperty(session_, key, stored);
            CFRelease(stored);
            return status;
        }
        OSStatus VideoToolboxBackend::apply_rates(uint32_t bitrate, unsigned fps) {
            if (const auto status = set_number(kVTCompressionPropertyKey_ExpectedFrameRate, fps); status != noErr)
                return status;
            if (const auto status = set_number(kVTCompressionPropertyKey_AverageBitRate, bitrate); status != noErr)
                return status;
            int64_t bytes = static_cast<int64_t>(bitrate * kVideoToolboxDataRateLimitFactor / 8);
            int64_t seconds = 1;
            auto limit = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &bytes);
            auto window = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &seconds);
            const void* values[] = {limit, window};
            auto limits = CFArrayCreate(kCFAllocatorDefault, values, 2, &kCFTypeArrayCallBacks);
            VTSessionSetProperty(session_, kVTCompressionPropertyKey_DataRateLimits, limits);
            CFRelease(limits);
            CFRelease(window);
            CFRelease(limit);
            return noErr;
        }
        std::expected<RateChange, EncoderFault> VideoToolboxBackend::set_rates(uint32_t bitrate, double fps) {
            const auto rounded = static_cast<unsigned>(std::max(1L, std::lround(fps)));
            if (!session_ || apply_rates(bitrate, rounded) != noErr)
                return RateChange::NeedsReopen;
            bitrate_ = bitrate;
            fps_ = rounded;
            return RateChange::Applied;
        }
        void VideoToolboxBackend::close() {
            if (session_) {
                VTCompressionSessionCompleteFrames(session_, kCMTimeInvalid);
                VTCompressionSessionInvalidate(session_);
                CFRelease(std::exchange(session_, nullptr));
            }
            std::scoped_lock lock(mutex_);
            in_flight_ = 0;
            capacity_.notify_all();
        }
        std::expected<void, EncoderFault>
        VideoToolboxBackend::start(const Encoder& encoder, const EncoderSettings& settings, bool low_latency) {
            auto specification = CFDictionaryCreateMutable(kCFAllocatorDefault,
                                                           0,
                                                           &kCFTypeDictionaryKeyCallBacks,
                                                           &kCFTypeDictionaryValueCallBacks);
            auto id = CFStringCreateWithCString(kCFAllocatorDefault, encoder.id.c_str(), kCFStringEncodingUTF8);
            CFDictionarySetValue(specification, kVTVideoEncoderSpecification_EncoderID, id);
            CFDictionarySetValue(specification,
                                 kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder,
                                 kCFBooleanTrue);
            if (low_latency)
                CFDictionarySetValue(specification,
                                     kVTVideoEncoderSpecification_EnableLowLatencyRateControl,
                                     kCFBooleanTrue);
            CFRelease(id);
            if (encoder.gpu) {
                auto gpu = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &*encoder.gpu);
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
                                                            &VideoToolboxBackend::output,
                                                            this,
                                                            &session_);
            CFRelease(specification);
            CFRelease(attributes);
            if (created != noErr || !session_)
                return fault("Cannot create hardware VideoToolbox session: " + std::to_string(created));
            if (VTSessionSetProperty(session_, kVTCompressionPropertyKey_RealTime, kCFBooleanTrue) != noErr ||
                VTSessionSetProperty(session_, kVTCompressionPropertyKey_AllowFrameReordering, kCFBooleanFalse) !=
                    noErr ||
                VTSessionSetProperty(session_,
                                     kVTCompressionPropertyKey_ProfileLevel,
                                     settings.h264_main ? kVTProfileLevel_H264_Main_AutoLevel
                                                        : kVTProfileLevel_H264_Baseline_AutoLevel) != noErr)
                return fault("VideoToolbox rejected the low-latency H.264 configuration");
            set_number(kVTCompressionPropertyKey_MaxFrameDelayCount, 0);
            VTSessionSetProperty(session_,
                                 kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality,
                                 kCFBooleanTrue);
            set_colour(settings.colour);
            const auto fps = static_cast<unsigned>(std::max(1L, std::lround(settings.fps)));
            if (apply_rates(settings.bitrate, fps) != noErr ||
                set_number(kVTCompressionPropertyKey_MaxKeyFrameInterval, fps * 10) != noErr ||
                VTCompressionSessionPrepareToEncodeFrames(session_) != noErr)
                return fault("VideoToolbox rejected the encoding rates");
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
                return fault("VideoToolbox selected a software encoder");
            name_ = encoder.name + " / VideoToolbox H.264" + (low_latency ? ", low latency" : "");
            width_ = settings.width;
            height_ = settings.height;
            bitrate_ = settings.bitrate;
            fps_ = fps;
            return {};
        }
        std::expected<void, EncoderFault> VideoToolboxBackend::open(const EncoderSettings& settings) {
            close();
            if (settings.codec != VideoCodec::H264)
                return fault("Selected encoder is unavailable");
            auto listed = encoders();
            const auto found = std::ranges::find(listed, id_, selection_id);
            if (found == listed.end())
                return fault("Selected encoder is unavailable");
            auto started = start(*found, settings, true);
            if (!started) {
                close();
                started = start(*found, settings, false);
            }
            if (!started)
                close();
            return started;
        }
        void VideoToolboxBackend::set_colour(const EncoderColour& colour) {
            const std::pair<CFStringRef, CFStringRef> properties[] = {
                {kVTCompressionPropertyKey_ColorPrimaries,
                 CVColorPrimariesGetStringForIntegerCodePoint(colour.primaries)},
                {kVTCompressionPropertyKey_TransferFunction,
                 CVTransferFunctionGetStringForIntegerCodePoint(colour.transfer)},
                {kVTCompressionPropertyKey_YCbCrMatrix, CVYCbCrMatrixGetStringForIntegerCodePoint(colour.matrix)},
            };
            for (const auto& [key, value] : properties) {
                if (value)
                    VTSessionSetProperty(session_, key, value);
            }
        }
        void VideoToolboxBackend::output(void* context,
                                         void* frame,
                                         OSStatus status,
                                         VTEncodeInfoFlags flags,
                                         CMSampleBufferRef sample) {
            auto& self = *static_cast<VideoToolboxBackend*>(context);
            const auto rtp_timestamp = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(frame));
            std::expected<EncodedFrame, EncoderFault> result = EncodedFrame{nullptr, false};
            if (status != noErr) {
                result = fault("VideoToolbox failed a frame: " + std::to_string(status));
            } else if (!(flags & kVTEncodeInfo_FrameDropped) && sample && CMSampleBufferDataIsReady(sample)) {
                auto encoded = annex_b(sample);
                if (!encoded) {
                    result = fault(encoded.error());
                } else {
                    const bool idr = h264_has_idr(std::span<const uint8_t>((*encoded)->data(), (*encoded)->size()));
                    result = EncodedFrame{std::move(*encoded), idr};
                }
            }
            EncodedOutput output;
            {
                std::scoped_lock lock(self.mutex_);
                self.in_flight_ = std::max(0, self.in_flight_ - 1);
                output = self.output_;
                if (!output) {
                    if (!result)
                        self.error_ = result.error().message;
                    else if (!result->data)
                        self.error_ = "VideoToolbox dropped a frame";
                    else
                        self.encoded_ = std::move(result->data);
                }
            }
            self.capacity_.notify_all();
            if (output)
                output(rtp_timestamp, std::move(result));
        }
        std::expected<CVPixelBufferRef, EncoderFault>
        VideoToolboxBackend::input_buffer(const webrtc::VideoFrameBuffer& buffer) {
            if (const auto* native = CvPixelFrameBuffer::from(buffer); native && native->whole())
                return CVPixelBufferRetain(native->pixel_buffer());
            const auto* frame = buffer.GetI420();
            if (!frame)
                return fault("VideoToolbox input does not match the session");
            CVPixelBufferRef input = nullptr;
            const auto pool = VTCompressionSessionGetPixelBufferPool(session_);
            if (!pool || CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &input) != kCVReturnSuccess)
                return fault("Cannot allocate VideoToolbox input");
            if (CVPixelBufferLockBaseAddress(input, 0) != kCVReturnSuccess) {
                CVPixelBufferRelease(input);
                return fault("Cannot lock VideoToolbox input");
            }
            const int converted =
                libyuv::I420ToNV12(frame->DataY(),
                                   frame->StrideY(),
                                   frame->DataU(),
                                   frame->StrideU(),
                                   frame->DataV(),
                                   frame->StrideV(),
                                   static_cast<uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(input, 0)),
                                   static_cast<int>(CVPixelBufferGetBytesPerRowOfPlane(input, 0)),
                                   static_cast<uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(input, 1)),
                                   static_cast<int>(CVPixelBufferGetBytesPerRowOfPlane(input, 1)),
                                   frame->width(),
                                   frame->height());
            CVPixelBufferUnlockBaseAddress(input, 0);
            if (converted) {
                CVPixelBufferRelease(input);
                return fault("NV12 conversion failed");
            }
            return input;
        }
        std::expected<EncodedFrame, EncoderFault>
        VideoToolboxBackend::encode(const webrtc::VideoFrameBuffer& buffer, uint32_t rtp_timestamp, bool key) {
            if (!session_ || buffer.width() != width_ || buffer.height() != height_)
                return fault("VideoToolbox input does not match the session");
            const auto input = input_buffer(buffer);
            if (!input)
                return std::unexpected(input.error());
            bool asynchronous = false;
            {
                std::unique_lock lock(mutex_);
                asynchronous = static_cast<bool>(output_);
                if (!capacity_.wait_for(lock, kHardwareFrameDeadline / 2, [this] {
                        return in_flight_ < kVideoToolboxFramesInFlight;
                    })) {
                    CVPixelBufferRelease(*input);
                    return fault("VideoToolbox stopped returning frames");
                }
                ++in_flight_;
                encoded_ = nullptr;
                error_.clear();
            }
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
            const auto now = std::chrono::duration_cast<std::chrono::microseconds>(
                                 std::chrono::steady_clock::now().time_since_epoch())
                                 .count();
            const auto encoded =
                VTCompressionSessionEncodeFrame(session_,
                                                *input,
                                                CMTimeMake(now, 1'000'000),
                                                CMTimeMake(1'000'000 / fps_, 1'000'000),
                                                properties,
                                                reinterpret_cast<void*>(static_cast<uintptr_t>(rtp_timestamp)),
                                                nullptr);
            if (properties)
                CFRelease(properties);
            CVPixelBufferRelease(*input);
            if (encoded != noErr) {
                std::scoped_lock lock(mutex_);
                in_flight_ = std::max(0, in_flight_ - 1);
                capacity_.notify_all();
                return fault("VideoToolbox encoding failed: " + std::to_string(encoded));
            }
            if (asynchronous)
                return EncodedFrame{nullptr, false};
            if (VTCompressionSessionCompleteFrames(session_, kCMTimeInvalid) != noErr)
                return fault("VideoToolbox encoding failed");
            std::scoped_lock lock(mutex_);
            if (!error_.empty())
                return fault(error_);
            if (!encoded_)
                return fault("VideoToolbox returned an empty frame");
            const bool idr = h264_has_idr(std::span<const uint8_t>(encoded_->data(), encoded_->size()));
            if (key && !idr)
                return fault("VideoToolbox did not produce the requested IDR frame");
            return EncodedFrame{std::move(encoded_), idr};
        }
    } // namespace
    std::shared_ptr<EncoderBackend> create_platform_h264_backend(const std::string& id) {
        return std::make_shared<VideoToolboxBackend>(id);
    }
    std::vector<VideoEncoderInfo> platform_h264_encoders() {
        std::vector<VideoEncoderInfo> result;
        for (const auto& encoder : encoders()) {
            VideoToolboxBackend backend(selection_id(encoder));
            if (backend.open({VideoCodec::H264, false, 128, 128, 1000000, 30, {}, false}))
                result.push_back({selection_id(encoder), backend.name(), true, {}});
        }
        return result;
    }
} // namespace driscord::media::detail
