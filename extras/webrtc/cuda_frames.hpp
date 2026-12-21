#pragma once

#include "media/types.hpp"
#include "media/video/gpu/frame_geometry.hpp"
#include "media/video/gpu/readback_buffers.hpp"
#include "utils/metrics.hpp"

#include "api/scoped_refptr.h"
#include "api/video/i420_buffer.h"
#include "api/video/nv12_buffer.h"
#include "api/video/video_frame_buffer.h"
#include "common_video/include/video_frame_buffer_pool.h"

#include <ffnvcodec/dynlink_cuda.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace driscord::media::detail {

    struct CudaDriver;

    struct CudaNv12Slot {
        CUdeviceptr nv12 = 0;
        size_t pitch = 0;
        size_t index = 0;
    };

    class CudaNv12Pool final : public std::enable_shared_from_this<CudaNv12Pool> {
    public:
        [[nodiscard]] static std::expected<std::shared_ptr<CudaNv12Pool>, std::string>
        create(std::shared_ptr<const CudaDriver> driver, int ordinal, int width, int height, size_t slots);
        ~CudaNv12Pool();
        CudaNv12Pool(const CudaNv12Pool&) = delete;
        CudaNv12Pool& operator=(const CudaNv12Pool&) = delete;

        [[nodiscard]] std::shared_ptr<const CudaNv12Slot> acquire();
        struct Metrics {
            uint64_t allocations = 0;
            uint64_t no_free_slot = 0;
            size_t live_buffers = 0;
            size_t live_bytes_estimate = 0;
            size_t peak_buffers = 0;
            size_t peak_bytes_estimate = 0;
            size_t occupied_slots = 0;
            size_t peak_occupied_slots = 0;
        };
        [[nodiscard]] Metrics metrics();

        [[nodiscard]] const CudaDriver& driver() const;
        [[nodiscard]] CUcontext context() const;
        [[nodiscard]] int ordinal() const;
        [[nodiscard]] int width() const;
        [[nodiscard]] int height() const;
        [[nodiscard]] uint64_t revision() const;

    private:
        friend class CudaFrameBuffer;

        CudaNv12Pool(std::shared_ptr<const CudaDriver> driver, int ordinal, int width, int height);

        void log_metrics(bool final = false);
        Metrics metrics_;
        utils::MetricsClock::time_point metrics_reported_ = utils::MetricsClock::now();

        webrtc::scoped_refptr<webrtc::NV12BufferInterface> read_nv12(const CudaNv12Slot& slot, const TextureView& view);
        webrtc::scoped_refptr<webrtc::I420BufferInterface> to_i420(const webrtc::NV12BufferInterface& nv12);

        const std::shared_ptr<const CudaDriver> driver_;
        const int ordinal_;
        const int width_;
        const int height_;
        const uint64_t revision_;
        CUdevice device_ = 0;
        CUcontext context_ = nullptr;
        std::mutex mutex_;
        std::vector<CudaNv12Slot> slots_;
        std::unique_ptr<bool[]> busy_;
        size_t cursor_ = 0;
        std::mutex readback_mutex_;
        ReadbackBuffers gpu_view_readback_;
        webrtc::VideoFrameBufferPool downloads_;
        webrtc::VideoFrameBufferPool scaled_;
        webrtc::VideoFrameBufferPool i420_;
    };

    class CudaFrameBuffer : public webrtc::VideoFrameBuffer {
    public:
        CudaFrameBuffer(std::shared_ptr<CudaNv12Pool> pool, std::shared_ptr<const CudaNv12Slot> slot, TextureView view);

        [[nodiscard]] static const CudaFrameBuffer* from(const webrtc::VideoFrameBuffer& buffer);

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

        [[nodiscard]] const std::shared_ptr<CudaNv12Pool>& pool() const;
        [[nodiscard]] const CudaNv12Slot& slot() const;
        [[nodiscard]] const TextureView& view() const;
        [[nodiscard]] bool whole() const;
        [[nodiscard]] GpuVideoFrameView gpu_view(int64_t timestamp_us) const;

    private:
        webrtc::scoped_refptr<webrtc::NV12BufferInterface> mapped_nv12();

        const std::shared_ptr<CudaNv12Pool> pool_;
        const std::shared_ptr<const CudaNv12Slot> slot_;
        const TextureView view_;
        std::once_flag nv12_once_;
        webrtc::scoped_refptr<webrtc::NV12BufferInterface> nv12_;
        std::once_flag i420_once_;
        webrtc::scoped_refptr<webrtc::I420BufferInterface> i420_;
    };

    [[nodiscard]] std::optional<std::filesystem::path> cuda_render_node(const CudaDriver& driver, int ordinal);

} // namespace driscord::media::detail
