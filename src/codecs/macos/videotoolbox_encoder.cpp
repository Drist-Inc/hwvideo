#include "hwvideo/backends.hpp"
#include "hwvideo/bitstream.hpp"
#include "hwvideo/frame_geometry.hpp"
#include "hwvideo/pixel_convert.hpp"
#include "hwvideo/types.hpp"

#include <CoreFoundation/CoreFoundation.h>
#include <CoreMedia/CoreMedia.h>
#include <CoreVideo/CoreVideo.h>
#include <VideoToolbox/VideoToolbox.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace hwvideo {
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

        // Strict whitelist for true hardware/session loss (consistent with NVENC, VA-API, MF).
        bool is_vt_device_lost(OSStatus status) noexcept {
            return status == kVTInvalidSessionErr || status == kVTVideoEncoderMalfunctionErr;
        }

        std::unexpected<EncoderFault> vt_fault(std::string message, OSStatus status) {
            auto text = std::move(message) + ": " + std::to_string(status);
            return std::unexpected(is_vt_device_lost(status) ? EncoderFault::device(std::move(text))
                                                             : EncoderFault::config(std::move(text)));
        }

        bool checked_add_nalu(size_t& total, size_t payload_size) noexcept {
            if (payload_size > kMaxBitstreamBytes || total > kMaxBitstreamBytes - 4 ||
                payload_size > kMaxBitstreamBytes - 4 - total)
                return false;
            total += 4 + payload_size;
            return true;
        }

        std::expected<std::vector<uint8_t>, std::string> annex_b(CMSampleBufferRef sample) {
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
                length_size < 1 || length_size > 4 || count > 64)
                return std::unexpected("Invalid VideoToolbox H.264 description");
            std::vector<std::pair<const uint8_t*, size_t>> sets;
            sets.reserve(count);
            size_t total = 0;
            for (size_t i = 0; i < count; ++i) {
                if (CMVideoFormatDescriptionGetH264ParameterSetAtIndex(description,
                                                                       i,
                                                                       &parameter,
                                                                       &parameter_size,
                                                                       nullptr,
                                                                       nullptr) != noErr ||
                    !parameter || !checked_add_nalu(total, parameter_size))
                    return std::unexpected("Invalid H.264 parameter set");
                sets.emplace_back(parameter, parameter_size);
            }
            const auto block = CMSampleBufferGetDataBuffer(sample);
            if (!block)
                return std::unexpected("Missing VideoToolbox bitstream");
            const size_t length = CMBlockBufferGetDataLength(block);
            if (length > kMaxBitstreamBytes)
                return std::unexpected("VideoToolbox bitstream exceeds size limit");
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
                if (!size || size > length - offset || !checked_add_nalu(total, size))
                    return std::unexpected("Invalid H.264 NAL length");
                offset += size;
            }
            if (offset != length)
                return std::unexpected("Incomplete H.264 NAL unit");
            std::vector<uint8_t> encoded(total);
            uint8_t* out = encoded.data();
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
            bool native_input(const FrameInput& frame) const override;
            bool deliver_later(EncodedOutput output) override;
            std::expected<void, EncoderFault> open(const EncoderSettings& settings) override;
            std::expected<EncodedPacket, EncoderFault>
            encode(const FrameInput& frame, uint32_t rtp_timestamp, bool key) override;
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
            std::expected<CVPixelBufferRef, EncoderFault> input_buffer(const FrameInput& frame);
            void set_colour(const EncoderColour& colour);

            const std::string id_;
            std::string name_;
            VTCompressionSessionRef session_ = nullptr;
            int width_ = 0;
            int height_ = 0;
            uint32_t bitrate_ = 0;
            unsigned fps_ = 30;
            mutable std::mutex mutex_;
            std::condition_variable capacity_;
            EncodedOutput output_;
            int in_flight_ = 0;
            std::vector<uint8_t> encoded_;
            std::optional<EncoderFault> sync_fault_;
        };

        VideoToolboxBackend::VideoToolboxBackend(std::string id)
            : id_(std::move(id))
            , name_(id_) {}

        VideoToolboxBackend::~VideoToolboxBackend() { close(); }

        bool VideoToolboxBackend::native_input(const FrameInput& frame) const {
            return frame.native.kind == NativeFrameKind::CvPixelBuffer && frame.native.handle != nullptr;
        }

        bool VideoToolboxBackend::deliver_later(EncodedOutput output) {
            std::scoped_lock lock(mutex_);
            output_ = std::move(output);
            return true;
        }

        std::string VideoToolboxBackend::name() const {
            std::scoped_lock lock(mutex_);
            return name_;
        }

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
            const int64_t bytes = std::max<int64_t>(
                1, static_cast<int64_t>(static_cast<double>(bitrate) * kVideoToolboxDataRateLimitFactor / 8.0));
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
            const auto rounded = static_cast<unsigned>(std::lround(clamp_encoder_fps(fps)));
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
            const int32_t pixel_format = settings.colour.full_range ? kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
                                                                    : kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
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
                return vt_fault("Cannot create hardware VideoToolbox session", created);
            if (VTSessionSetProperty(session_, kVTCompressionPropertyKey_RealTime, kCFBooleanTrue) != noErr ||
                VTSessionSetProperty(session_, kVTCompressionPropertyKey_AllowFrameReordering, kCFBooleanFalse) !=
                    noErr ||
                VTSessionSetProperty(session_,
                                     kVTCompressionPropertyKey_ProfileLevel,
                                     settings.h264_main ? kVTProfileLevel_H264_Main_AutoLevel
                                                        : kVTProfileLevel_H264_Baseline_AutoLevel) != noErr)
                return std::unexpected(EncoderFault::config("VideoToolbox rejected the low-latency H.264 configuration"));
            set_number(kVTCompressionPropertyKey_MaxFrameDelayCount, 0);
            VTSessionSetProperty(session_,
                                 kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality,
                                 kCFBooleanTrue);
            set_colour(settings.colour);
            const auto fps = static_cast<unsigned>(std::lround(clamp_encoder_fps(settings.fps)));
            if (apply_rates(settings.bitrate, fps) != noErr ||
                set_number(kVTCompressionPropertyKey_MaxKeyFrameInterval, static_cast<int64_t>(fps) * 10) != noErr ||
                VTCompressionSessionPrepareToEncodeFrames(session_) != noErr)
                return std::unexpected(EncoderFault::config("VideoToolbox rejected the encoding rates"));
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
                return std::unexpected(EncoderFault::config("VideoToolbox selected a software encoder"));
            {
                std::scoped_lock lock(mutex_);
                name_ = encoder.name + " / VideoToolbox H.264" + (low_latency ? ", low latency" : "");
            }
            width_ = settings.width;
            height_ = settings.height;
            bitrate_ = settings.bitrate;
            fps_ = fps;
            return {};
        }

        std::expected<void, EncoderFault> VideoToolboxBackend::open(const EncoderSettings& settings) {
            close();
            if (!valid_encoder_settings(settings))
                return std::unexpected(EncoderFault::config("Invalid VideoToolbox encoder settings"));
            if (settings.codec != VideoCodec::H264)
                return std::unexpected(EncoderFault::config("Selected encoder is unavailable"));
            auto listed = encoders();
            const auto found = std::ranges::find(listed, id_, selection_id);
            if (found == listed.end())
                return std::unexpected(EncoderFault::config("Selected encoder is unavailable"));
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
            std::expected<EncodedPacket, EncoderFault> result = EncodedPacket{{}, false};
            if (status != noErr) {
                result = vt_fault("VideoToolbox failed a frame", status);
            } else if (!(flags & kVTEncodeInfo_FrameDropped) && sample && CMSampleBufferDataIsReady(sample)) {
                auto encoded = annex_b(sample);
                if (!encoded) {
                    result = std::unexpected(EncoderFault::config(encoded.error()));
                } else {
                    const bool idr = h264_has_idr(*encoded);
                    result = EncodedPacket{std::move(*encoded), idr};
                }
            }
            EncodedOutput output;
            {
                std::scoped_lock lock(self.mutex_);
                self.in_flight_ = std::max(0, self.in_flight_ - 1);
                output = self.output_;
                if (!output) {
                    if (!result)
                        self.sync_fault_ = result.error();
                    else if (result->data.empty())
                        self.sync_fault_ = EncoderFault::config("VideoToolbox dropped a frame");
                    else
                        self.encoded_ = std::move(result->data);
                }
            }
            self.capacity_.notify_all();
            if (output)
                output(rtp_timestamp, std::move(result));
        }

        std::expected<CVPixelBufferRef, EncoderFault> VideoToolboxBackend::input_buffer(const FrameInput& frame) {
            if (frame.native.kind == NativeFrameKind::CvPixelBuffer && frame.native.handle) {
                return CVPixelBufferRetain(
                    static_cast<CVPixelBufferRef>(const_cast<void*>(frame.native.handle)));
            }
            const auto host_kind = select_host_frame(frame);
            if (host_kind == HostFrameKind::None || host_kind == HostFrameKind::Ambiguous || frame.width != width_ ||
                frame.height != height_)
                return std::unexpected(EncoderFault::config("VideoToolbox input does not match the session"));
            std::optional<ColorMatrix> bgra_matrix;
            if (host_kind == HostFrameKind::Bgra) {
                bgra_matrix = color_matrix_from_encoder_colour(frame.colour);
                if (!bgra_matrix)
                    return std::unexpected(EncoderFault::config("Unsupported color matrix for BGRA->NV12"));
            }
            CVPixelBufferRef input = nullptr;
            const auto pool = VTCompressionSessionGetPixelBufferPool(session_);
            if (!pool || CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &input) != kCVReturnSuccess)
                return std::unexpected(EncoderFault::config("Cannot allocate VideoToolbox input"));
            if (CVPixelBufferLockBaseAddress(input, 0) != kCVReturnSuccess) {
                CVPixelBufferRelease(input);
                return std::unexpected(EncoderFault::config("Cannot lock VideoToolbox input"));
            }
            auto* dst_y = static_cast<uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(input, 0));
            const int dst_y_stride = static_cast<int>(CVPixelBufferGetBytesPerRowOfPlane(input, 0));
            auto* dst_uv = static_cast<uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(input, 1));
            const int dst_uv_stride = static_cast<int>(CVPixelBufferGetBytesPerRowOfPlane(input, 1));
            bool converted = false;
            if (host_kind == HostFrameKind::Nv12) {
                converted = nv12_copy(*frame.nv12, dst_y, dst_y_stride, dst_uv, dst_uv_stride);
            } else if (host_kind == HostFrameKind::Bgra) {
                const auto& b = *frame.bgra;
                converted = rgb32_to_nv12(b.is_rgba ? PixelFormat::Rgba : PixelFormat::Bgra,
                                          *bgra_matrix,
                                          b.data,
                                          b.stride,
                                          dst_y,
                                          dst_y_stride,
                                          dst_uv,
                                          dst_uv_stride,
                                          b.width,
                                          b.height);
            } else {
                converted = i420_to_nv12(*frame.i420, dst_y, dst_y_stride, dst_uv, dst_uv_stride);
            }
            CVPixelBufferUnlockBaseAddress(input, 0);
            if (!converted) {
                CVPixelBufferRelease(input);
                return std::unexpected(EncoderFault::config("NV12 conversion failed"));
            }
            return input;
        }

        std::expected<EncodedPacket, EncoderFault>
        VideoToolboxBackend::encode(const FrameInput& frame, uint32_t rtp_timestamp, bool key) {
            if (!session_ || frame.width != width_ || frame.height != height_)
                return std::unexpected(EncoderFault::config("VideoToolbox input does not match the session"));
            const auto input = input_buffer(frame);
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
                    return std::unexpected(EncoderFault::timeout("VideoToolbox stopped returning frames"));
                }
                ++in_flight_;
                encoded_.clear();
                sync_fault_.reset();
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
                                                CMTimeMake(1'000'000 / std::max(1U, fps_), 1'000'000),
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
                return vt_fault("VideoToolbox encoding failed", encoded);
            }
            if (asynchronous)
                return EncodedPacket{{}, false};
            if (const auto completed = VTCompressionSessionCompleteFrames(session_, kCMTimeInvalid);
                completed != noErr)
                return vt_fault("VideoToolbox encoding failed", completed);
            std::scoped_lock lock(mutex_);
            if (sync_fault_)
                return std::unexpected(*sync_fault_);
            if (encoded_.empty())
                return std::unexpected(EncoderFault::config("VideoToolbox returned an empty frame"));
            const bool idr = h264_has_idr(encoded_);
            if (key && !idr)
                return std::unexpected(EncoderFault::config("VideoToolbox did not produce the requested IDR frame"));
            return EncodedPacket{std::move(encoded_), idr};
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

} // namespace hwvideo
