#include "gpu/windows/d3d11_device.hpp"
#include "hwvideo/log.hpp"

#include <d3d10.h>
#include <dxgi.h>
#include <mfapi.h>
#include <objbase.h>

#include <bit>
#include <format>
#include <iterator>
#include <map>
#include <utility>

namespace hwvideo {
    using Microsoft::WRL::ComPtr;

    namespace {
        constexpr uint32_t kMicrosoftVendor = 0x1414;
        constexpr uint32_t kIntelVendor = 0x8086;
        constexpr int kSchedulingClassNormal = 2;
        constexpr int kSchedulingClassHigh = 4;
        constexpr int kSchedulingClassRealtime = 5;
        constexpr INT kGpuThreadPriority = 5;

        using SetSchedulingClass = LONG(WINAPI*)(HANDLE, int);

        SetSchedulingClass scheduling_class_setter() {
            const HMODULE gdi = GetModuleHandleW(L"gdi32.dll");
            return gdi ? std::bit_cast<SetSchedulingClass>(
                             GetProcAddress(gdi, "D3DKMTSetProcessSchedulingPriorityClass"))
                       : nullptr;
        }

        struct ComGuard {
            ComGuard() { result = CoInitializeEx(nullptr, COINIT_MULTITHREADED); }
            ~ComGuard() {
                if (SUCCEEDED(result))
                    CoUninitialize();
            }
            HRESULT result = S_OK;
        };

        ComPtr<ID3D11Device> create_device(IDXGIAdapter1* adapter) {
            constexpr D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
            ComPtr<ID3D11Device> device;
            const HRESULT created =
                D3D11CreateDevice(adapter,
                                  D3D_DRIVER_TYPE_UNKNOWN,
                                  nullptr,
                                  D3D11_CREATE_DEVICE_VIDEO_SUPPORT | D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                                  levels,
                                  static_cast<UINT>(std::size(levels)),
                                  D3D11_SDK_VERSION,
                                  &device,
                                  nullptr,
                                  nullptr);
            if (FAILED(created))
                return {};
            ComPtr<ID3D10Multithread> multithread;
            if (SUCCEEDED(device.As(&multithread)))
                multithread->SetMultithreadProtected(TRUE);
            return device;
        }
    } // namespace

    D3dDevice::~D3dDevice() {
        if (device) {
            ComPtr<ID3D11DeviceContext> context;
            device->GetImmediateContext(&context);
            if (context) {
                context->ClearState();
                context->Flush();
            }
            device.Reset();
        }
        if (media_foundation_started)
            MFShutdown();
    }

    namespace detail {
        void ensure_com_mta() { static thread_local ComGuard guard; }

        std::string wide_to_utf8(const wchar_t* text) {
            const int size = WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
            if (size <= 1)
                return {};
            std::string result(static_cast<size_t>(size - 1), '\0');
            WideCharToMultiByte(CP_UTF8, 0, text, -1, result.data(), size, nullptr, nullptr);
            return result;
        }

        int64_t luid_value(const LUID& luid) {
            return static_cast<int64_t>((static_cast<uint64_t>(static_cast<uint32_t>(luid.HighPart)) << 32) |
                                        luid.LowPart);
        }

        std::expected<ComPtr<ID3D11Texture2D>, HRESULT> create_nv12_texture(ID3D11Device& device,
                                                                            int width,
                                                                            int height,
                                                                            D3D11_USAGE usage,
                                                                            UINT bind_flags,
                                                                            UINT cpu_access_flags,
                                                                            UINT misc_flags) {
            D3D11_TEXTURE2D_DESC desc{};
            desc.Width = static_cast<UINT>(width);
            desc.Height = static_cast<UINT>(height);
            desc.MipLevels = 1;
            desc.ArraySize = 1;
            desc.Format = DXGI_FORMAT_NV12;
            desc.SampleDesc.Count = 1;
            desc.Usage = usage;
            desc.BindFlags = bind_flags;
            desc.CPUAccessFlags = cpu_access_flags;
            desc.MiscFlags = misc_flags;
            ComPtr<ID3D11Texture2D> texture;
            const HRESULT status = device.CreateTexture2D(&desc, nullptr, &texture);
            if (FAILED(status))
                return std::unexpected(status);
            return texture;
        }

        std::vector<std::shared_ptr<D3dDevice>> enumerate_d3d_devices() {
            ComPtr<IDXGIFactory1> factory;
            if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))
                return {};
            std::vector<std::shared_ptr<D3dDevice>> devices;
            std::map<std::string, unsigned> instances;
            ComPtr<IDXGIAdapter1> adapter;
            for (UINT index = 0; SUCCEEDED(factory->EnumAdapters1(index, &adapter)); ++index) {
                DXGI_ADAPTER_DESC1 desc{};
                if (FAILED(adapter->GetDesc1(&desc)) || (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) ||
                    desc.VendorId == kMicrosoftVendor)
                    continue;
                auto device = create_device(adapter.Get());
                if (!device)
                    continue;
                auto d3d = std::make_shared<D3dDevice>();
                d3d->device = std::move(device);
                d3d->vendor = desc.VendorId;
                d3d->luid = desc.AdapterLuid;
                d3d->name = wide_to_utf8(desc.Description);
                const auto identity = "pci-" + std::to_string(desc.VendorId) + "-" + std::to_string(desc.DeviceId) +
                                      "-" + std::to_string(desc.SubSysId) + "-" + std::to_string(desc.Revision);
                d3d->id = identity + "-" + std::to_string(instances[identity]++);
                devices.push_back(std::move(d3d));
            }
            return devices;
        }

        ComPtr<ID3D11Device> create_d3d_device(int64_t luid) {
            ComPtr<IDXGIFactory1> factory;
            if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))
                return {};
            ComPtr<IDXGIAdapter1> adapter;
            for (UINT index = 0; SUCCEEDED(factory->EnumAdapters1(index, &adapter)); ++index) {
                DXGI_ADAPTER_DESC1 desc{};
                if (luid != 0 && (FAILED(adapter->GetDesc1(&desc)) || luid_value(desc.AdapterLuid) != luid))
                    continue;
                if (auto device = create_device(adapter.Get()))
                    return device;
            }
            return {};
        }

        int64_t device_luid(ID3D11Device& device) {
            ComPtr<IDXGIDevice> dxgi;
            ComPtr<IDXGIAdapter> adapter;
            DXGI_ADAPTER_DESC desc{};
            if (FAILED(device.QueryInterface(IID_PPV_ARGS(&dxgi))) || FAILED(dxgi->GetAdapter(&adapter)) ||
                FAILED(adapter->GetDesc(&desc)))
                return 0;
            return luid_value(desc.AdapterLuid);
        }

        bool raise_gpu_priority(const D3dDevice& d3d) {
            if (d3d.vendor == kIntelVendor)
                return false;
            const auto set = scheduling_class_setter();
            if (!set) {
                HWVIDEO_LOG_WARNING() << "GPU priority: D3DKMTSetProcessSchedulingPriorityClass is unavailable";
                return false;
            }
            const LONG realtime_process = set(GetCurrentProcess(), kSchedulingClassRealtime);
            int selected_class = kSchedulingClassRealtime;
            LONG process = realtime_process;
            if (realtime_process < 0) {
                selected_class = kSchedulingClassHigh;
                process = set(GetCurrentProcess(), selected_class);
            }
            ComPtr<IDXGIDevice> dxgi;
            HRESULT thread = d3d.device.As(&dxgi);
            INT applied = 0;
            if (SUCCEEDED(thread))
                thread = dxgi->SetGPUThreadPriority(kGpuThreadPriority);
            if (SUCCEEDED(thread))
                thread = dxgi->GetGPUThreadPriority(&applied);
            HWVIDEO_LOG_INFO() << std::format("GPU priority on {}: class {} ({:#010x}), thread priority {} ({:#010x})",
                                              d3d.name,
                                              selected_class,
                                              static_cast<uint32_t>(process),
                                              applied,
                                              static_cast<uint32_t>(thread));
            return process >= 0;
        }

        void restore_gpu_priority() {
            if (const auto set = scheduling_class_setter()) {
                const LONG process = set(GetCurrentProcess(), kSchedulingClassNormal);
                HWVIDEO_LOG_INFO() << std::format("GPU priority: process class NORMAL ({:#010x})",
                                                  static_cast<uint32_t>(process));
            }
        }
    } // namespace detail

} // namespace hwvideo
