#pragma once

#include "media/types.hpp"
#include "media/video/gpu/d3d11_device_win.hpp"
#include "media/video/gpu/frame_geometry.hpp"

#include "api/scoped_refptr.h"
#include "api/video/i420_buffer.h"
#include "api/video/video_frame_buffer.h"
#include "common_video/include/video_frame_buffer_pool.h"

#include <d3d10.h>
#include <d3d11.h>
#include <d3d11_1.h>
#include <wrl/client.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace driscord::media::detail {

    class D3d11Converter final {
    public:
        explicit D3d11Converter(std::shared_ptr<D3dDevice> d3d);

        [[nodiscard]] static bool supported(const D3dDevice& d3d);
        [[nodiscard]] std::expected<void, HRESULT>
        convert(ID3D11Texture2D& source, const TextureView& view, ID3D11Texture2D& target);

    private:
        std::expected<void, HRESULT> prepare(int source_width, int source_height, int width, int height);
        std::expected<void, HRESULT> blt(ID3D11Texture2D& source, const TextureView& view, ID3D11Texture2D& target);
        std::expected<void, HRESULT> prepare_shader();
        std::expected<void, HRESULT> draw(ID3D11Texture2D& source, const TextureView& view, ID3D11Texture2D& target);

        std::shared_ptr<D3dDevice> d3d_;
        Microsoft::WRL::ComPtr<ID3D11DeviceContext> context_;
        Microsoft::WRL::ComPtr<ID3D10Multithread> multithread_;
        Microsoft::WRL::ComPtr<ID3D11VideoDevice> video_device_;
        Microsoft::WRL::ComPtr<ID3D11VideoContext> video_context_;
        Microsoft::WRL::ComPtr<ID3D11VideoProcessorEnumerator> enumerator_;
        Microsoft::WRL::ComPtr<ID3D11VideoProcessor> processor_;
        std::map<ID3D11Texture2D*, Microsoft::WRL::ComPtr<ID3D11VideoProcessorInputView>> inputs_;
        std::map<ID3D11Texture2D*, Microsoft::WRL::ComPtr<ID3D11VideoProcessorOutputView>> outputs_;
        int source_width_ = 0;
        int source_height_ = 0;
        int width_ = 0;
        int height_ = 0;
        Microsoft::WRL::ComPtr<ID3D11VertexShader> vertex_shader_;
        std::array<Microsoft::WRL::ComPtr<ID3D11PixelShader>, 2> pixel_shaders_;
        Microsoft::WRL::ComPtr<ID3D11SamplerState> sampler_;
        Microsoft::WRL::ComPtr<ID3D11RasterizerState> rasterizer_;
        Microsoft::WRL::ComPtr<ID3D11Buffer> constants_;
        std::map<ID3D11Texture2D*, Microsoft::WRL::ComPtr<ID3D11ShaderResourceView>> sources_;
        std::map<ID3D11Texture2D*, std::array<Microsoft::WRL::ComPtr<ID3D11RenderTargetView>, 2>> planes_;
        bool shader_failed_ = false;
    };

    struct D3d11Slot {
        D3d11Slot();
        ~D3d11Slot();
        D3d11Slot(const D3d11Slot&) = delete;
        D3d11Slot& operator=(const D3d11Slot&) = delete;

        Microsoft::WRL::ComPtr<ID3D11Texture2D> texture;

    private:
        friend class D3d11TexturePool;
        struct Nv12Cache;
        std::unique_ptr<Nv12Cache> nv12_;
        size_t index_ = 0;
    };

    struct D3d11SharedNv12 {
        uint64_t pool_revision = 0;
        size_t slot_index = 0;
        uint64_t allocation_revision = 0;
        Microsoft::WRL::ComPtr<ID3D11Texture2D> texture;
        std::shared_ptr<D3d11Slot> keep_alive;
    };

    class D3d11TexturePool final {
    public:
        D3d11TexturePool(std::shared_ptr<D3dDevice> d3d, int width, int height);

        [[nodiscard]] std::expected<void, HRESULT> create_slots(size_t count);
        [[nodiscard]] std::expected<void, HRESULT> create_external_slots(size_t count);
        [[nodiscard]] std::shared_ptr<D3d11Slot> acquire();
        [[nodiscard]] std::shared_ptr<D3d11Slot> acquire(Microsoft::WRL::ComPtr<ID3D11Texture2D> texture,
                                                         Microsoft::WRL::ComPtr<IUnknown> keep_alive);
        [[nodiscard]] const std::shared_ptr<D3dDevice>& d3d() const;

    private:
        friend class D3d11FrameBuffer;
        class MappedNv12;
        using I420Result = std::expected<webrtc::scoped_refptr<webrtc::I420BufferInterface>, HRESULT>;

        static webrtc::scoped_refptr<webrtc::NV12BufferInterface>
        map_nv12(const std::shared_ptr<D3d11TexturePool>& pool,
                 const std::shared_ptr<D3d11Slot>& slot,
                 const TextureView& view);
        std::expected<std::optional<D3d11SharedNv12>, HRESULT> shared_nv12(const std::shared_ptr<D3d11Slot>& slot,
                                                                           const TextureView& view);
        std::expected<Microsoft::WRL::ComPtr<ID3D11Texture2D>, HRESULT>
        stage_nv12(const std::shared_ptr<D3d11Slot>& slot, const TextureView& view);
        std::expected<Microsoft::WRL::ComPtr<ID3D11Texture2D>, HRESULT> take_staging(int width, int height);
        void recycle_staging(Microsoft::WRL::ComPtr<ID3D11Texture2D> staging);
        webrtc::scoped_refptr<webrtc::I420BufferInterface> to_i420(const webrtc::NV12BufferInterface& nv12);
        std::expected<void, HRESULT> prepare_readback(int width, int height);
        I420Result read_bgra(ID3D11Texture2D& texture, const TextureView& view);

        const std::shared_ptr<D3dDevice> d3d_;
        const uint64_t revision_;
        const int width_;
        const int height_;
        std::vector<std::shared_ptr<D3d11Slot>> slots_;
        size_t cursor_ = 0;
        std::mutex readback_mutex_;
        D3d11Converter readback_;
        Microsoft::WRL::ComPtr<ID3D11DeviceContext> context_;
        Microsoft::WRL::ComPtr<ID3D11Texture2D> readback_target_;
        Microsoft::WRL::ComPtr<ID3D11Texture2D> bgra_staging_;
        int readback_width_ = 0;
        int readback_height_ = 0;
        std::atomic<bool> video_processor_failed_{false};
        std::mutex recycle_mutex_;
        std::vector<Microsoft::WRL::ComPtr<ID3D11Texture2D>> idle_staging_;
        webrtc::VideoFrameBufferPool i420_buffers_;
    };

    class D3d11FrameBuffer : public webrtc::VideoFrameBuffer {
    public:
        D3d11FrameBuffer(std::shared_ptr<D3d11TexturePool> pool, std::shared_ptr<D3d11Slot> slot, TextureView view);

        [[nodiscard]] static const D3d11FrameBuffer* from(const webrtc::VideoFrameBuffer& buffer);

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

        [[nodiscard]] ID3D11Texture2D& texture() const;
        [[nodiscard]] const TextureView& view() const;
        [[nodiscard]] ID3D11Device* device() const;
        [[nodiscard]] uint64_t pool_revision() const;
        [[nodiscard]] std::expected<std::optional<D3d11SharedNv12>, HRESULT> shared_nv12() const;

    private:
        webrtc::scoped_refptr<webrtc::NV12BufferInterface> mapped_nv12();

        const std::shared_ptr<D3d11TexturePool> pool_;
        const std::shared_ptr<D3d11Slot> slot_;
        const TextureView view_;
        std::once_flag nv12_once_;
        webrtc::scoped_refptr<webrtc::NV12BufferInterface> nv12_;
        std::once_flag i420_once_;
        webrtc::scoped_refptr<webrtc::I420BufferInterface> i420_;
    };

    class D3d11EncoderInput final {
    public:
        struct Nv12 {
            size_t index = 0;
            ID3D11Texture2D* texture = nullptr;
        };

        D3d11EncoderInput(std::shared_ptr<D3dDevice> d3d, int width, int height);

        [[nodiscard]] std::expected<void, HRESULT> create();
        [[nodiscard]] std::expected<Nv12, HRESULT> convert(const D3d11FrameBuffer& frame);

    private:
        const std::shared_ptr<D3dDevice> d3d_;
        const int width_;
        const int height_;
        D3d11Converter converter_;
        Microsoft::WRL::ComPtr<ID3D11DeviceContext> context_;
        std::vector<Microsoft::WRL::ComPtr<ID3D11Texture2D>> ring_;
        size_t cursor_ = 0;
    };

    class D3d11PreviewReader final {
    public:
        enum class Mode
        {
            Remote,
            Bounded,
            FullResolution,
        };

        explicit D3d11PreviewReader(std::shared_ptr<D3dDevice> d3d);
        ~D3d11PreviewReader();
        D3d11PreviewReader(const D3d11PreviewReader&) = delete;
        D3d11PreviewReader& operator=(const D3d11PreviewReader&) = delete;

        [[nodiscard]] std::expected<std::optional<BgraVideoFrameView>, HRESULT>
        poll(const D3d11FrameBuffer& frame, int64_t timestamp_us, Mode mode = Mode::Bounded);
        [[nodiscard]] std::expected<std::optional<BgraVideoFrameView>, HRESULT> collect();
        [[nodiscard]] std::expected<std::optional<GpuVideoFrameView>, HRESULT>
        draw(const D3d11FrameBuffer& frame, int64_t timestamp_us, Mode mode);

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    [[nodiscard]] std::expected<Microsoft::WRL::ComPtr<ID3D11Texture2D>, HRESULT>
    create_nv12_texture(ID3D11Device& device,
                        int width,
                        int height,
                        D3D11_USAGE usage,
                        UINT bind,
                        UINT cpu_access,
                        UINT misc = 0);

} // namespace driscord::media::detail
