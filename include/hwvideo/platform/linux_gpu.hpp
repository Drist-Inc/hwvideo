#pragma once

#include "hwvideo/decoder.hpp"
#include "hwvideo/ffmpeg_api.hpp"
#include "hwvideo/frame_reader.hpp"
#include "hwvideo/readback_buffers.hpp"
#include "hwvideo/types.hpp"

#if defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC
#ifndef FFNV_LOG_FUNC
#define FFNV_LOG_FUNC(logctx, msg, ...) static_cast<void>(logctx)
#endif
#ifndef FFNV_DEBUG_LOG_FUNC
#define FFNV_DEBUG_LOG_FUNC(logctx, msg, ...) static_cast<void>(logctx)
#endif
#include <ffnvcodec/dynlink_loader.h>
#endif

#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
extern "C" {
#include <libavutil/hwcontext_drm.h>
}
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace hwvideo::detail {

    enum class LinuxDecodeBackend
    {
        None,
        Vaapi,
        Cuda,
    };

#if defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC
    struct CudaDriver {
        CudaDriver() = default;
        ~CudaDriver();
        CudaDriver(const CudaDriver&) = delete;
        CudaDriver& operator=(const CudaDriver&) = delete;

        CudaFunctions* cu = nullptr;
        CuvidFunctions* cuvid = nullptr;
        CUresult (CUDAAPI *mem_host_alloc)(void**, size_t, unsigned int) = nullptr;
        CUresult (CUDAAPI *mem_free_host)(void*) = nullptr;
    };

    [[nodiscard]] std::shared_ptr<const CudaDriver> load_cuda_driver();
    [[nodiscard]] bool retain_primary_context(const CudaFunctions& cu, CUdevice device, CUcontext& context);

    class CudaContextScope final {
    public:
        CudaContextScope(const CudaFunctions& cu, CUcontext context);
        ~CudaContextScope();
        CudaContextScope(const CudaContextScope&) = delete;
        CudaContextScope& operator=(const CudaContextScope&) = delete;

        [[nodiscard]] bool pushed() const;

    private:
        const CudaFunctions& cu_;
        const bool pushed_;
    };

    struct CudaPlane {
        CUdeviceptr data = 0;
        size_t pitch = 0;
    };

    class CudaFrame final : public GpuFrame {
    public:
        CudaFrame(std::shared_ptr<const CudaDriver> driver,
                  CUcontext context,
                  std::array<CudaPlane, 2> planes,
                  std::shared_ptr<const void> owner,
                  const ReadbackBuffers& readback);

        [[nodiscard]] const void* backend_token() const noexcept override;
        [[nodiscard]] std::optional<DecodedVideoFrameView> read_back(const GpuVideoFrameView& view) const override;
        [[nodiscard]] CUcontext context() const;
        [[nodiscard]] const std::array<CudaPlane, 2>& planes() const;

    private:
        friend struct ::hwvideo::GpuFrameReader::Impl;
        [[nodiscard]] static const void* type_token() noexcept;
#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
        friend class ::hwvideo::NvdecHostReader;
#endif
        const std::shared_ptr<const CudaDriver> driver_;
        const CUcontext context_;
        const std::array<CudaPlane, 2> planes_;
        const std::shared_ptr<const void> owner_;
        const ReadbackBuffers readback_;
    };
#endif

#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
    using DmaBufIdentity = std::array<uint64_t, AV_DRM_MAX_PLANES>;

    class VaapiFrame final : public GpuFrame {
    public:
        VaapiFrame(std::shared_ptr<const FfmpegApi> api, AVFrame* source, AVFrame* drm);
        ~VaapiFrame() override;

        [[nodiscard]] const void* backend_token() const noexcept override;
        [[nodiscard]] std::optional<DecodedVideoFrameView> read_back(const GpuVideoFrameView& view) const override;
        [[nodiscard]] const AVDRMFrameDescriptor* descriptor() const;
        [[nodiscard]] const DmaBufIdentity& identity() const;

    private:
        friend struct ::hwvideo::GpuFrameReader::Impl;
        [[nodiscard]] static const void* type_token() noexcept;
        const std::shared_ptr<const FfmpegApi> api_;
        AVFrame* source_;
        AVFrame* drm_;
        DmaBufIdentity identity_{};
    };

#if defined(HWVIDEO_HAVE_NVENC) && HWVIDEO_HAVE_NVENC
    [[nodiscard]] std::shared_ptr<const CudaFrame> nvdec_frame(std::shared_ptr<const FfmpegApi> api,
                                                               std::shared_ptr<const CudaDriver> driver,
                                                               AVFrame* source,
                                                               const ReadbackBuffers& readback);
    [[nodiscard]] std::unique_ptr<FfmpegFrames>
    create_cuda_frames(std::shared_ptr<const FfmpegApi> api, std::shared_ptr<const CudaDriver> driver, int ordinal);
#endif

    [[nodiscard]] std::unique_ptr<FfmpegFrames> create_vaapi_frames(std::shared_ptr<const FfmpegApi> api,
                                                                    std::string node);
    [[nodiscard]] AVBufferRef*
    create_vaapi_device(const FfmpegApi& api, const std::string& node, const std::filesystem::path& root = "/");

    [[nodiscard]] std::vector<int32_t>
    dma_buf_image_attributes(const AVDRMFrameDescriptor& frame, int layer, int width, int height);
    void append_dma_buf_plane(std::vector<int32_t>& attributes,
                              size_t plane,
                              int fd,
                              uint32_t offset,
                              uint32_t pitch,
                              uint64_t modifier);
#endif

    [[nodiscard]] bool has_extension(const char* list, std::string_view name);
    [[nodiscard]] int64_t device_number(const std::filesystem::path& node);
    [[nodiscard]] std::optional<std::filesystem::path> render_node_path(int64_t node);
    [[nodiscard]] std::optional<std::filesystem::path> render_node_of_device(int64_t device,
                                                                             const std::filesystem::path& root = "/");
    [[nodiscard]] std::optional<std::filesystem::path> render_node_of_pci(std::string_view address,
                                                                          const std::filesystem::path& root = "/");
    [[nodiscard]] std::optional<std::filesystem::path>
    render_node_of_ids(unsigned vendor, unsigned device, const std::filesystem::path& root = "/");
    [[nodiscard]] std::optional<std::string> pci_address(int64_t node, const std::filesystem::path& root = "/");
    [[nodiscard]] std::string normalized_pci_address(std::string_view address);
    [[nodiscard]] LinuxDecodeBackend decode_backend(int64_t node, const std::filesystem::path& root = "/");

} // namespace hwvideo::detail
