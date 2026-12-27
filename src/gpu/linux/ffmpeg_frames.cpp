#include "hwvideo/platform/linux_gpu.hpp"
#include "hwvideo/adapter_choice.hpp"
#include "hwvideo/log.hpp"
#include "internal/dynamic_library.hpp"

#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG && defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC
extern "C" {
#include <libavutil/hwcontext_cuda.h>
}
#endif

#include <sys/stat.h>
#include <sys/sysmacros.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <mutex>
#include <system_error>
#include <utility>

namespace hwvideo {
    namespace detail {
        namespace {
            std::optional<unsigned> read_hex(const std::filesystem::path& path) {
                std::string text;
                std::ifstream(path) >> text;
                char* end = nullptr;
                const auto value = std::strtoul(text.c_str(), &end, 16);
                if (text.empty() || *end)
                    return std::nullopt;
                return static_cast<unsigned>(value);
            }

            std::filesystem::path sysfs_device(int64_t node, const std::filesystem::path& root) {
                const auto number = static_cast<dev_t>(node);
                return root / "sys/dev/char" / (std::to_string(major(number)) + ":" + std::to_string(minor(number))) /
                       "device";
            }

            template<class Visit>
            void each_entry(const std::filesystem::path& directory, Visit visit) {
                std::error_code error;
                for (auto entry = std::filesystem::directory_iterator(directory, error);
                     !error && entry != std::filesystem::directory_iterator();
                     entry.increment(error)) {
                    if (visit(entry->path()))
                        return;
                }
            }

            std::optional<std::filesystem::path> render_node_in(const std::filesystem::path& drm) {
                std::optional<std::filesystem::path> found;
                each_entry(drm, [&](const std::filesystem::path& entry) {
                    if (!entry.filename().string().starts_with("renderD"))
                        return false;
                    found = std::filesystem::path("/dev/dri") / entry.filename();
                    return true;
                });
                return found;
            }

#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
            constexpr int kVaStatusSuccess = 0;
            constexpr int kVaProfileH264Main = 6;
            constexpr int kVaProfileH264High = 7;
            constexpr int kVaProfileH264ConstrainedBaseline = 13;
            constexpr int kVaProfileAv1Profile0 = 32;
            constexpr int kVaEntrypointVld = 1;

            struct VaapiDeviceContext {
                void* display;
                unsigned int driver_quirks;
            };

            struct LibVa {
                using MaxNumber = int (*)(void*);
                using QueryProfiles = int (*)(void*, int*, int*);
                using QueryEntrypoints = int (*)(void*, int, int*, int*);
                using VendorString = const char* (*) (void*);

                std::shared_ptr<void> library;
                MaxNumber max_profiles = nullptr;
                QueryProfiles query_profiles = nullptr;
                MaxNumber max_entrypoints = nullptr;
                QueryEntrypoints query_entrypoints = nullptr;
                VendorString vendor = nullptr;
            };

            std::optional<LibVa> load_libva() {
                LibVa va;
                va.library = internal::open_library("libva.so.2", internal::LibrarySearch::Default);
                if (!va.library)
                    return std::nullopt;
                va.max_profiles = internal::resolve_symbol<LibVa::MaxNumber>(va.library, "vaMaxNumProfiles");
                va.query_profiles = internal::resolve_symbol<LibVa::QueryProfiles>(va.library, "vaQueryConfigProfiles");
                va.max_entrypoints = internal::resolve_symbol<LibVa::MaxNumber>(va.library, "vaMaxNumEntrypoints");
                va.query_entrypoints =
                    internal::resolve_symbol<LibVa::QueryEntrypoints>(va.library, "vaQueryConfigEntrypoints");
                va.vendor = internal::resolve_symbol<LibVa::VendorString>(va.library, "vaQueryVendorString");
                if (!va.max_profiles || !va.query_profiles || !va.max_entrypoints || !va.query_entrypoints ||
                    !va.vendor)
                    return std::nullopt;
                return va;
            }

            bool va_decodes(const LibVa& va,
                            void* display,
                            const std::vector<int>& profiles,
                            std::initializer_list<int> wanted) {
                std::vector<int> entrypoints(static_cast<size_t>(std::max(va.max_entrypoints(display), 1)));
                for (const int profile : profiles) {
                    if (std::ranges::find(wanted, profile) == wanted.end())
                        continue;
                    int count = 0;
                    if (va.query_entrypoints(display, profile, entrypoints.data(), &count) != kVaStatusSuccess)
                        continue;
                    const auto listed = entrypoints.begin() + std::clamp(count, 0, static_cast<int>(entrypoints.size()));
                    if (std::find(entrypoints.begin(), listed, kVaEntrypointVld) != listed)
                        return true;
                }
                return false;
            }

            DecodeSupport vaapi_decode_support(const FfmpegApi& api, int64_t node) {
                const auto path = render_node_path(node);
                const auto va = load_libva();
                if (!path || !va) {
                    HWVIDEO_LOG_INFO() << "VA-API decoding unavailable: "
                                       << (path ? "libva.so.2 is missing" : "no render node");
                    return {};
                }
                auto* device = create_vaapi_device(api, path->string());
                if (!device) {
                    HWVIDEO_LOG_INFO() << "VA-API decoding unavailable: cannot open " << path->string();
                    return {};
                }
                auto* display =
                    static_cast<VaapiDeviceContext*>(reinterpret_cast<AVHWDeviceContext*>(device->data)->hwctx)
                        ->display;
                std::vector<int> profiles(static_cast<size_t>(std::max(va->max_profiles(display), 1)));
                int count = 0;
                if (va->query_profiles(display, profiles.data(), &count) != kVaStatusSuccess)
                    count = 0;
                profiles.resize(static_cast<size_t>(std::clamp(count, 0, static_cast<int>(profiles.size()))));
                const DecodeSupport support{
                    .av1 = find_hardware_decoder(api, VideoCodec::Av1, AV_PIX_FMT_VAAPI) &&
                           va_decodes(*va, display, profiles, {kVaProfileAv1Profile0}),
                    .h264 = find_hardware_decoder(api, VideoCodec::H264, AV_PIX_FMT_VAAPI) &&
                            va_decodes(*va,
                                       display,
                                       profiles,
                                       {kVaProfileH264Main, kVaProfileH264High, kVaProfileH264ConstrainedBaseline}),
                };
                const char* vendor = va->vendor(display);
                HWVIDEO_LOG_INFO() << "VA-API decoding on " << path->string() << " ("
                                   << (vendor ? vendor : "unknown driver") << "): AV1=" << support.av1
                                   << " H.264=" << support.h264;
                api.av_buffer_unref(&device);
                return support;
            }

            class VaapiFrames final : public FfmpegFrames {
            public:
                VaapiFrames(std::shared_ptr<const FfmpegApi> api, std::string node);
                [[nodiscard]] const char* name() const override;
                [[nodiscard]] AVBufferRef* device(const FfmpegApi& api) override;
                [[nodiscard]] AVPixelFormat format() const override;
                [[nodiscard]] std::shared_ptr<const GpuFrame> take(const AVFrame& frame) override;

            private:
                const std::shared_ptr<const FfmpegApi> api_;
                const std::string node_;
                bool export_failed_ = false;
            };

            VaapiFrames::VaapiFrames(std::shared_ptr<const FfmpegApi> api, std::string node)
                : api_(std::move(api))
                , node_(std::move(node)) {}

            const char* VaapiFrames::name() const { return "VAAPI"; }

            AVBufferRef* VaapiFrames::device(const FfmpegApi& api) { return create_vaapi_device(api, node_); }

            AVPixelFormat VaapiFrames::format() const { return AV_PIX_FMT_VAAPI; }

            std::shared_ptr<const GpuFrame> VaapiFrames::take(const AVFrame& frame) {
                AVFrame* drm = api_->av_frame_alloc();
                if (drm) {
                    drm->format = AV_PIX_FMT_DRM_PRIME;
                    if (const int mapped = api_->av_hwframe_map(drm, &frame, AV_HWFRAME_MAP_READ); mapped < 0) {
                        if (!export_failed_)
                            HWVIDEO_LOG_WARNING()
                                << "VAAPI DMA-BUF export failed: " << mapped << "; such frames are read back";
                        export_failed_ = true;
                        api_->av_frame_free(&drm);
                    }
                }
                AVFrame* source = api_->av_frame_clone(&frame);
                if (!source) {
                    api_->av_frame_free(&drm);
                    return nullptr;
                }
                return std::make_shared<VaapiFrame>(api_, source, drm);
            }

#if defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC
            std::optional<int> cuda_ordinal(const CudaDriver& driver, int64_t node) {
                const auto address = pci_address(node);
                int count = 0;
                if (!address || !driver.cu->cuDeviceGetPCIBusId || driver.cu->cuDeviceGetCount(&count) != CUDA_SUCCESS)
                    return std::nullopt;
                for (int ordinal = 0; ordinal < count; ++ordinal) {
                    CUdevice device{};
                    std::array<char, 32> bus{};
                    if (driver.cu->cuDeviceGet(&device, ordinal) == CUDA_SUCCESS &&
                        driver.cu->cuDeviceGetPCIBusId(bus.data(), static_cast<int>(bus.size()), device) ==
                            CUDA_SUCCESS &&
                        normalized_pci_address(bus.data()) == *address)
                        return ordinal;
                }
                return std::nullopt;
            }

            bool nvdec_decodes(const CudaDriver& driver, cudaVideoCodec codec) {
                CUVIDDECODECAPS caps{};
                caps.eCodecType = codec;
                caps.eChromaFormat = cudaVideoChromaFormat_420;
                return driver.cuvid->cuvidGetDecoderCaps(&caps) == CUDA_SUCCESS && caps.bIsSupported &&
                       (caps.nOutputFormatMask & (1u << cudaVideoSurfaceFormat_NV12)) && caps.nMaxWidth >= 1920 &&
                       caps.nMaxHeight >= 1080;
            }

            DecodeSupport cuda_decode_support(const FfmpegApi& api, int64_t node) {
                const auto driver = load_cuda_driver();
                const auto ordinal = driver ? cuda_ordinal(*driver, node) : std::nullopt;
                CUdevice device{};
                CUcontext context = nullptr;
                if (!ordinal || !driver->cuvid->cuvidGetDecoderCaps ||
                    driver->cu->cuDeviceGet(&device, *ordinal) != CUDA_SUCCESS ||
                    !retain_primary_context(*driver->cu, device, context)) {
                    HWVIDEO_LOG_INFO() << "NVDEC decoding unavailable: no CUDA device for the render node";
                    return {};
                }
                DecodeSupport support;
                {
                    CudaContextScope scope(*driver->cu, context);
                    if (scope.pushed()) {
                        support.av1 = find_hardware_decoder(api, VideoCodec::Av1, AV_PIX_FMT_CUDA) &&
                                      nvdec_decodes(*driver, cudaVideoCodec_AV1);
                        support.h264 = find_hardware_decoder(api, VideoCodec::H264, AV_PIX_FMT_CUDA) &&
                                       nvdec_decodes(*driver, cudaVideoCodec_H264);
                    }
                }
                driver->cu->cuDevicePrimaryCtxRelease(device);
                HWVIDEO_LOG_INFO() << "NVDEC decoding on CUDA device " << *ordinal << ": AV1=" << support.av1
                                   << " H.264=" << support.h264;
                return support;
            }

            class CudaFrames final : public FfmpegFrames {
            public:
                CudaFrames(std::shared_ptr<const FfmpegApi> api, std::shared_ptr<const CudaDriver> driver, int ordinal);
                [[nodiscard]] const char* name() const override;
                [[nodiscard]] AVBufferRef* device(const FfmpegApi& api) override;
                [[nodiscard]] AVPixelFormat format() const override;
                [[nodiscard]] std::shared_ptr<const GpuFrame> take(const AVFrame& frame) override;

            private:
                const std::shared_ptr<const FfmpegApi> api_;
                const std::shared_ptr<const CudaDriver> driver_;
                const int ordinal_;
                ReadbackBuffers readback_;
            };

            CudaFrames::CudaFrames(std::shared_ptr<const FfmpegApi> api,
                                   std::shared_ptr<const CudaDriver> driver,
                                   int ordinal)
                : api_(std::move(api))
                , driver_(std::move(driver))
                , ordinal_(ordinal) {}

            const char* CudaFrames::name() const { return "NVDEC"; }

            AVBufferRef* CudaFrames::device(const FfmpegApi& api) {
                AVBufferRef* reference = nullptr;
                if (api.av_hwdevice_ctx_create(&reference,
                                               AV_HWDEVICE_TYPE_CUDA,
                                               std::to_string(ordinal_).c_str(),
                                               nullptr,
                                               AV_CUDA_USE_PRIMARY_CONTEXT) < 0)
                    return nullptr;
                return reference;
            }

            AVPixelFormat CudaFrames::format() const { return AV_PIX_FMT_CUDA; }

            std::shared_ptr<const GpuFrame> CudaFrames::take(const AVFrame& frame) {
                const int width = even_dimension(frame.width);
                if (!width || !frame.data[0] || !frame.data[1] ||
                    frame.linesize[0] < width || frame.linesize[1] < width)
                    return nullptr;
                AVFrame* source = api_->av_frame_clone(&frame);
                if (!source)
                    return nullptr;
                return nvdec_frame(api_, driver_, source, readback_);
            }
#endif
#endif
        } // namespace

#if defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC
        CudaDriver::~CudaDriver() {
            cuvid_free_functions(&cuvid);
            cuda_free_functions(&cu);
        }

        std::shared_ptr<const CudaDriver> load_cuda_driver() {
            static std::mutex mutex;
            static std::weak_ptr<const CudaDriver> cached;
            std::scoped_lock lock(mutex);
            if (auto driver = cached.lock())
                return driver;
            auto driver = std::make_shared<CudaDriver>();
            if (cuda_load_functions(&driver->cu, nullptr) < 0 || cuvid_load_functions(&driver->cuvid, nullptr) < 0 ||
                driver->cu->cuInit(0) != CUDA_SUCCESS)
                return nullptr;
            // nv-codec-headers 12.2 omits these optional functions from CudaFunctions.
            driver->mem_host_alloc =
                reinterpret_cast<decltype(driver->mem_host_alloc)>(FFNV_SYM_FUNC(driver->cu->lib, "cuMemHostAlloc"));
            driver->mem_free_host =
                reinterpret_cast<decltype(driver->mem_free_host)>(FFNV_SYM_FUNC(driver->cu->lib, "cuMemFreeHost"));
            cached = driver;
            return driver;
        }

        bool retain_primary_context(const CudaFunctions& cu, CUdevice device, CUcontext& context) {
            if (cu.cuDevicePrimaryCtxSetFlags)
                cu.cuDevicePrimaryCtxSetFlags(device, CU_CTX_SCHED_BLOCKING_SYNC);
            return cu.cuDevicePrimaryCtxRetain(&context, device) == CUDA_SUCCESS;
        }

        CudaContextScope::CudaContextScope(const CudaFunctions& cu, CUcontext context)
            : cu_(cu)
            , pushed_(context && cu.cuCtxPushCurrent(context) == CUDA_SUCCESS) {}

        CudaContextScope::~CudaContextScope() {
            CUcontext popped{};
            if (pushed_)
                cu_.cuCtxPopCurrent(&popped);
        }

        bool CudaContextScope::pushed() const { return pushed_; }

        CudaFrame::CudaFrame(std::shared_ptr<const CudaDriver> driver,
                             CUcontext context,
                             std::array<CudaPlane, 2> planes,
                             std::shared_ptr<const void> owner,
                             const ReadbackBuffers& readback)
            : GpuFrame(GpuFrameBackend::Cuda)
            , driver_(std::move(driver))
            , context_(context)
            , planes_(planes)
            , owner_(std::move(owner))
            , readback_(readback) {}

        const void* CudaFrame::type_token() noexcept {
            static constexpr uint8_t kToken = 0;
            return &kToken;
        }

        const void* CudaFrame::backend_token() const noexcept { return type_token(); }

        std::optional<DecodedVideoFrameView> CudaFrame::read_back(const GpuVideoFrameView& view) const {
            const int width = view.texture_width();
            const int height = view.texture_height();
            if (width < 2 || height < 2 || width > kMaxFrameDimension || height > kMaxFrameDimension ||
                planes_[0].pitch < static_cast<size_t>(width) || planes_[1].pitch < static_cast<size_t>(width))
                return std::nullopt;
            const auto luma = static_cast<size_t>(width) * static_cast<size_t>(height);
            auto pixels = readback_.acquire(luma + luma / 2);
            const auto& cu = *driver_->cu;
            {
                CudaContextScope scope(cu, context_);
                if (!scope.pushed())
                    return std::nullopt;
                const auto& [y, uv] = planes_;
                const auto rows = static_cast<size_t>(height);
                // NVDEC normally returns one pitched NV12 allocation. Crops may leave a gap before UV.
                const bool contiguous = y.pitch == uv.pitch && uv.data > y.data &&
                                        (uv.data - y.data) / y.pitch == rows && (uv.data - y.data) % y.pitch == 0;
                for (size_t plane = 0; plane < (contiguous ? 1u : planes_.size()); ++plane) {
                    CUDA_MEMCPY2D copy{};
                    copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
                    copy.srcDevice = planes_[plane].data;
                    copy.srcPitch = planes_[plane].pitch;
                    copy.dstMemoryType = CU_MEMORYTYPE_HOST;
                    copy.dstHost = pixels.get() + (plane == 0 ? 0 : luma);
                    copy.dstPitch = static_cast<size_t>(width);
                    copy.WidthInBytes = static_cast<size_t>(width);
                    copy.Height = contiguous ? rows + rows / 2 : (plane == 0 ? rows : rows / 2);
                    if (cu.cuMemcpy2D(&copy) != CUDA_SUCCESS)
                        return std::nullopt;
                }
            }
            const auto* base = pixels.get();
            return DecodedVideoFrameView::from_nv12(
                view, base, base + luma, width, width, width, height, std::move(pixels));
        }

        CUcontext CudaFrame::context() const { return context_; }

        const std::array<CudaPlane, 2>& CudaFrame::planes() const { return planes_; }
#endif

#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
        VaapiFrame::VaapiFrame(std::shared_ptr<const FfmpegApi> api, AVFrame* source, AVFrame* drm)
            : GpuFrame(GpuFrameBackend::Vaapi)
            , api_(std::move(api))
            , source_(source)
            , drm_(drm) {
            const auto* frame = descriptor();
            for (int object = 0; frame && object < std::min(frame->nb_objects, static_cast<int>(AV_DRM_MAX_PLANES));
                 ++object) {
                if (frame->objects[object].fd < 0)
                    continue;
                struct stat status{};
                if (fstat(frame->objects[object].fd, &status) == 0)
                    identity_[static_cast<size_t>(object)] = status.st_ino;
            }
        }

        VaapiFrame::~VaapiFrame() {
            api_->av_frame_free(&drm_);
            api_->av_frame_free(&source_);
        }

        const void* VaapiFrame::type_token() noexcept {
            static constexpr uint8_t kToken = 0;
            return &kToken;
        }

        const void* VaapiFrame::backend_token() const noexcept { return type_token(); }

        std::optional<DecodedVideoFrameView> VaapiFrame::read_back(const GpuVideoFrameView& view) const {
            const int width = view.texture_width();
            const int height = view.texture_height();
            if (width < 2 || height < 2 || width > kMaxFrameDimension || height > kMaxFrameDimension)
                return std::nullopt;
            AVFrame* frame = api_->av_frame_alloc();
            if (!frame)
                return std::nullopt;
            std::shared_ptr<AVFrame> pixels(frame, [api = api_](AVFrame* owned) { api->av_frame_free(&owned); });
            frame->format = AV_PIX_FMT_NV12;
            frame->width = width;
            frame->height = height;
            if (api_->av_frame_get_buffer(frame, 0) < 0 || api_->av_hwframe_transfer_data(frame, source_, 0) < 0)
                return std::nullopt;
            return DecodedVideoFrameView::from_nv12(
                view, frame->data[0], frame->data[1], frame->linesize[0], frame->linesize[1], width, height, std::move(pixels));
        }

        const AVDRMFrameDescriptor* VaapiFrame::descriptor() const {
            return drm_ ? reinterpret_cast<const AVDRMFrameDescriptor*>(drm_->data[0]) : nullptr;
        }

        const DmaBufIdentity& VaapiFrame::identity() const { return identity_; }

#if defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC
        std::shared_ptr<const CudaFrame> nvdec_frame(std::shared_ptr<const FfmpegApi> api,
                                                     std::shared_ptr<const CudaDriver> driver,
                                                     AVFrame* source,
                                                     const ReadbackBuffers& readback) {
            CUcontext context = nullptr;
            if (source->hw_frames_ctx) {
                const auto* frames = reinterpret_cast<const AVHWFramesContext*>(source->hw_frames_ctx->data);
                context = static_cast<const AVCUDADeviceContext*>(frames->device_ctx->hwctx)->cuda_ctx;
            }
            const std::array<CudaPlane, 2> planes{{
                {reinterpret_cast<CUdeviceptr>(source->data[0]), static_cast<size_t>(source->linesize[0])},
                {reinterpret_cast<CUdeviceptr>(source->data[1]), static_cast<size_t>(source->linesize[1])},
            }};
            std::shared_ptr<const AVFrame> owner(source,
                                                 [api = std::move(api)](AVFrame* frame) { api->av_frame_free(&frame); });
            return std::make_shared<CudaFrame>(std::move(driver), context, planes, std::move(owner), readback);
        }

        std::unique_ptr<FfmpegFrames>
        create_cuda_frames(std::shared_ptr<const FfmpegApi> api, std::shared_ptr<const CudaDriver> driver, int ordinal) {
            return std::make_unique<CudaFrames>(std::move(api), std::move(driver), ordinal);
        }
#endif

        std::unique_ptr<FfmpegFrames> create_vaapi_frames(std::shared_ptr<const FfmpegApi> api, std::string node) {
            return std::make_unique<VaapiFrames>(std::move(api), std::move(node));
        }

        AVBufferRef*
        create_vaapi_device(const FfmpegApi& api, const std::string& node, const std::filesystem::path& root) {
            AVBufferRef* device = nullptr;
            if (api.av_hwdevice_ctx_create(&device, AV_HWDEVICE_TYPE_VAAPI, node.c_str(), nullptr, 0) >= 0)
                return device;

            // libva versions before Xe support look for xe_drv_video.so instead of iHD on this node.
            std::error_code error;
            const auto driver = root / "sys/class/drm" / std::filesystem::path(node).filename() / "device/driver";
            if (std::getenv("LIBVA_DRIVER_NAME") || std::filesystem::read_symlink(driver, error).filename() != "xe")
                return nullptr;

            AVDictionary* options = nullptr;
            const auto result =
                api.av_dict_set(&options, "driver", "iHD", 0) < 0
                    ? -1
                    : api.av_hwdevice_ctx_create(&device, AV_HWDEVICE_TYPE_VAAPI, node.c_str(), options, 0);
            api.av_dict_free(&options);
            return result >= 0 ? device : nullptr;
        }
#endif

        int64_t device_number(const std::filesystem::path& node) {
            struct stat status{};
            if (stat(node.c_str(), &status) != 0 || !S_ISCHR(status.st_mode))
                return 0;
            return static_cast<int64_t>(status.st_rdev);
        }

        std::optional<std::filesystem::path> render_node_path(int64_t node) {
            std::optional<std::filesystem::path> found;
            if (node == 0)
                return found;
            each_entry("/dev/dri", [&](const std::filesystem::path& entry) {
                if (!entry.filename().string().starts_with("renderD") || device_number(entry) != node)
                    return false;
                found = entry;
                return true;
            });
            return found;
        }

        std::optional<std::filesystem::path> render_node_of_device(int64_t device, const std::filesystem::path& root) {
            if (device == 0)
                return std::nullopt;
            return render_node_in(sysfs_device(device, root) / "drm");
        }

        std::optional<std::filesystem::path> render_node_of_pci(std::string_view address,
                                                                const std::filesystem::path& root) {
            const auto normalized = normalized_pci_address(address);
            if (normalized.empty())
                return std::nullopt;
            return render_node_in(root / "sys/bus/pci/devices" / normalized / "drm");
        }

        std::optional<std::filesystem::path>
        render_node_of_ids(unsigned vendor, unsigned device, const std::filesystem::path& root) {
            std::optional<std::filesystem::path> found;
            each_entry(root / "sys/class/drm", [&](const std::filesystem::path& entry) {
                const auto name = entry.filename().string();
                if (!name.starts_with("renderD") || read_hex(entry / "device/vendor") != vendor ||
                    read_hex(entry / "device/device") != device)
                    return false;
                found = std::filesystem::path("/dev/dri") / name;
                return true;
            });
            return found;
        }

        std::optional<std::string> pci_address(int64_t node, const std::filesystem::path& root) {
            if (node == 0)
                return std::nullopt;
            std::error_code error;
            const auto device = std::filesystem::canonical(sysfs_device(node, root), error);
            auto address = error ? std::string() : normalized_pci_address(device.filename().string());
            return address.empty() ? std::nullopt : std::optional(std::move(address));
        }

        std::string normalized_pci_address(std::string_view address) {
            const std::string text(address);
            unsigned domain = 0, bus = 0, slot = 0, function = 0;
            char end = 0;
            if (std::sscanf(text.c_str(), "%x:%x:%x.%x%c", &domain, &bus, &slot, &function, &end) != 4 ||
                domain > 0xFFFFu || bus > 0xFFu || slot > 0x1Fu || function > 0x7u)
                return {};
            std::array<char, 32> normalized{};
            std::snprintf(normalized.data(), normalized.size(), "%04x:%02x:%02x.%x", domain, bus, slot, function);
            return normalized.data();
        }

        LinuxDecodeBackend decode_backend(int64_t node, const std::filesystem::path& root) {
            if (node == 0)
                return LinuxDecodeBackend::None;
            const auto vendor = read_hex(sysfs_device(node, root) / "vendor");
            if (!vendor)
                return LinuxDecodeBackend::None;
            return *vendor == kNvidiaVendor ? LinuxDecodeBackend::Cuda : LinuxDecodeBackend::Vaapi;
        }
    } // namespace detail

#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
#if defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC && defined(__cpp_rtti)
    struct NvdecHostReader::Staging {
        static constexpr int kRows = 180;
        std::shared_ptr<const detail::CudaDriver> driver;
        CUcontext context;
        CUdevice device{};
        int width;
        void* data = nullptr;
        bool failed = false;

        Staging(std::shared_ptr<const detail::CudaDriver> api, CUcontext ctx, int w)
            : driver(std::move(api)), context(ctx), width(w) {
            const auto& cu = *driver->cu;
            if (!driver->mem_host_alloc || !driver->mem_free_host || !cu.cuCtxGetDevice ||
                !cu.cuDevicePrimaryCtxRetain || !cu.cuDevicePrimaryCtxRelease || !cu.cuMemcpy2DAsync ||
                !cu.cuStreamSynchronize)
                return;
            CUcontext primary = nullptr;
            if (cu.cuCtxGetDevice(&device) != CUDA_SUCCESS || cu.cuDevicePrimaryCtxRetain(&primary, device) != CUDA_SUCCESS)
                return;
            // Keep the allocation valid across frame releases, decoder resets and thread changes.
            const auto bytes = static_cast<size_t>(width) * kRows * 3;
            if (primary != context || driver->mem_host_alloc(&data, bytes, 0) != CUDA_SUCCESS || !data) {
                data = nullptr;
                cu.cuDevicePrimaryCtxRelease(device);
            }
        }

        ~Staging() {
            if (!data)
                return;
            const auto& cu = *driver->cu;
            {
                detail::CudaContextScope current(cu, context);
                if (driver->mem_free_host(data) != CUDA_SUCCESS)
                    HWVIDEO_LOG_WARNING() << "NVDEC failed to release host memory";
            }
            cu.cuDevicePrimaryCtxRelease(device);
        }
    };
#endif

    bool NvdecHostReader::read_nv12(const GpuVideoFrameView& view, void* destination, Consumer consume) {
#if defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC && defined(__cpp_rtti)
        const auto source = view.frame;
        const auto* frame = dynamic_cast<const detail::CudaFrame*>(source.get());
        const int width = view.width;
        const int height = view.height;
        if (!frame || !consume || !destination || !valid_frame_dimensions(width, height) ||
            !frame->driver_ || !frame->driver_->cu)
            return false;
        const auto& planes = frame->planes();
        for (const auto& plane : planes)
            if (!plane.data || plane.pitch < static_cast<size_t>(width))
                return false;
        const auto& cu = *frame->driver_->cu;
        detail::CudaContextScope current(cu, frame->context());
        if (!current.pushed())
            return false;
        if (!staging_ || staging_->driver != frame->driver_ || staging_->context != frame->context() || staging_->width != width) {
            staging_.reset();
            staging_ = std::make_shared<Staging>(frame->driver_, frame->context(), width);
        }
        const auto staging = staging_;
        if (!staging->data || staging->failed)
            return false;

        // While DMA fills one strip, the consumer reads the previous, already synchronized one.
        constexpr int rows = Staging::kRows;
        const size_t area = static_cast<size_t>(width) * rows;
        auto* next = static_cast<uint8_t*>(staging->data);
        auto* previous = next + area + area / 2;
        for (int row = 0; row < height; row += rows) {
            bool ok = true;
            for (int p = 0; p < 2; ++p) {
                CUDA_MEMCPY2D copy{};
                copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
                copy.srcDevice = planes[p].data;
                copy.srcPitch = planes[p].pitch;
                copy.srcY = row >> p;
                copy.dstMemoryType = CU_MEMORYTYPE_HOST;
                copy.dstHost = next + (p ? area : 0);
                copy.dstPitch = copy.WidthInBytes = static_cast<size_t>(width);
                copy.Height = std::min(rows, height - row) >> p;
                if (cu.cuMemcpy2DAsync(&copy, nullptr) != CUDA_SUCCESS) {
                    ok = false;
                    break;
                }
            }
            if (ok && row)
                ok = consume(destination, previous, previous + area, width, row - rows, rows);
            // Drain the first plane even on a failed second copy or a rejected strip.
            if (cu.cuStreamSynchronize(nullptr) != CUDA_SUCCESS) {
                staging->failed = true;
                HWVIDEO_LOG_WARNING() << "NVDEC host transfer failed to synchronize";
                return false;
            }
            if (!ok)
                return false;
            std::swap(previous, next);
        }
        const int last = (height - 1) / rows * rows;
        return consume(destination, previous, previous + area, width, last, height - last);
#else
        (void)view;
        (void)destination;
        (void)consume;
        return false;
#endif
    }

    std::unique_ptr<FfmpegFrames> create_nvdec_frames(std::shared_ptr<const FfmpegApi> api, int ordinal) {
#if defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC
        if (!api || ordinal < 0)
            return nullptr;
        auto driver = detail::load_cuda_driver();
        int count = 0;
        if (!driver || driver->cu->cuDeviceGetCount(&count) != CUDA_SUCCESS || ordinal >= count)
            return nullptr;
        return detail::create_cuda_frames(std::move(api), std::move(driver), ordinal);
#else
        (void) api;
        (void) ordinal;
        return nullptr;
#endif
    }

    std::unique_ptr<FfmpegFrames> create_decode_frames(std::shared_ptr<const FfmpegApi> api, int64_t render_adapter) {
        const auto backend = api ? detail::decode_backend(render_adapter) : detail::LinuxDecodeBackend::None;
        switch (backend) {
            case detail::LinuxDecodeBackend::None:
                return nullptr;
            case detail::LinuxDecodeBackend::Vaapi: {
                const auto node = detail::render_node_path(render_adapter);
                return node ? detail::create_vaapi_frames(std::move(api), node->string()) : nullptr;
            }
            case detail::LinuxDecodeBackend::Cuda: {
#if defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC
                auto driver = detail::load_cuda_driver();
                const auto ordinal = driver ? detail::cuda_ordinal(*driver, render_adapter) : std::nullopt;
                return ordinal ? detail::create_cuda_frames(std::move(api), std::move(driver), *ordinal) : nullptr;
#else
                return nullptr;
#endif
            }
        }
        HWVIDEO_LOG_ERROR() << "Linux hardware decoding: no backend " << static_cast<int>(backend);
        return nullptr;
    }
#endif

    DecodeSupport hardware_decode_support(int64_t render_adapter) {
#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
        const auto api = load_ffmpeg_api();
        if (!api) {
            HWVIDEO_LOG_INFO() << "Linux hardware decoding unavailable: FFmpeg " << LIBAVCODEC_VERSION_MAJOR << "/"
                               << LIBAVUTIL_VERSION_MAJOR << " libraries are missing or incompatible";
            return {};
        }
        const auto backend = detail::decode_backend(render_adapter);
        switch (backend) {
            case detail::LinuxDecodeBackend::None:
                HWVIDEO_LOG_INFO() << "Linux hardware decoding unavailable: the renderer has no DRM render node";
                return {};
            case detail::LinuxDecodeBackend::Vaapi:
                return detail::vaapi_decode_support(*api, render_adapter);
            case detail::LinuxDecodeBackend::Cuda:
#if defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC
                return detail::cuda_decode_support(*api, render_adapter);
#else
                HWVIDEO_LOG_INFO() << "NVDEC decoding unavailable: built without nv-codec-headers";
                return {};
#endif
        }
        HWVIDEO_LOG_ERROR() << "Linux hardware decoding: no backend " << static_cast<int>(backend);
        return {};
#else
        (void) render_adapter;
        return {};
#endif
    }

} // namespace hwvideo
