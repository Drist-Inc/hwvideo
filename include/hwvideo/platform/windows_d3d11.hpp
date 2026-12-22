#pragma once

#include "hwvideo/types.hpp"

#include <d3d11.h>
#include <wrl/client.h>

#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace hwvideo {

    struct D3dDevice {
        D3dDevice() = default;
        ~D3dDevice();
        D3dDevice(const D3dDevice&) = delete;
        D3dDevice& operator=(const D3dDevice&) = delete;

        Microsoft::WRL::ComPtr<ID3D11Device> device;
        uint32_t vendor = 0;
        LUID luid{};
        std::string name;
        std::string id;
        bool media_foundation_started = false;
    };

    namespace detail {
        class D3d11SharedFrames;

        void ensure_com_mta();
        std::string wide_to_utf8(const wchar_t* text);
        int64_t luid_value(const LUID& luid);
        std::vector<std::shared_ptr<D3dDevice>> enumerate_d3d_devices();
        [[nodiscard]] Microsoft::WRL::ComPtr<ID3D11Device> create_d3d_device(int64_t luid);
        [[nodiscard]] int64_t device_luid(ID3D11Device& device);
        [[nodiscard]] std::expected<Microsoft::WRL::ComPtr<ID3D11Texture2D>, HRESULT>
        create_nv12_texture(ID3D11Device& device,
                            int width,
                            int height,
                            D3D11_USAGE usage,
                            UINT bind_flags,
                            UINT cpu_access_flags,
                            UINT misc_flags = 0);
        [[nodiscard]] bool raise_gpu_priority(const D3dDevice& d3d);
        void restore_gpu_priority();

        [[nodiscard]] std::shared_ptr<D3d11SharedFrames> create_render_frames(ID3D11Device& device);
        [[nodiscard]] std::expected<std::shared_ptr<const GpuFrame>, HRESULT>
        render_frame(D3d11SharedFrames& frames,
                     int width,
                     int height,
                     const std::function<HRESULT(ID3D11Texture2D& target)>& draw);
    } // namespace detail

} // namespace hwvideo
