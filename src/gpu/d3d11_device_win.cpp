#include "media/video/gpu/d3d11_device_win.hpp"

#include "rtc_base/logging.h"

#include <d3d10.h>
#include <dxgi.h>
#include <mfapi.h>
#include <mftransform.h>
#include <objbase.h>

#include <iterator>
#include <utility>
#include <vector>

namespace driscord::media::detail {
    using Microsoft::WRL::ComPtr;

    namespace {
        constexpr uint32_t kMicrosoftVendor = 0x1414;

        struct ComGuard {
            ComGuard() { result = CoInitializeEx(nullptr, COINIT_MULTITHREADED); }
            ~ComGuard() {
                if (SUCCEEDED(result))
                    CoUninitialize();
            }
            HRESULT result = S_OK;
        };

        struct MediaFoundationGuard {
            ~MediaFoundationGuard() {
                if (started)
                    MFShutdown();
            }
            bool started = false;
        };

        struct Probed {
            AdapterCandidate candidate;
            std::shared_ptr<D3dDevice> d3d;
            NvencDevice nvenc;
            std::string mft_name;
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

        std::string friendly_name(IMFActivate* activate) {
            wchar_t* name = nullptr;
            UINT32 length = 0;
            if (FAILED(activate->GetAllocatedString(MFT_FRIENDLY_NAME_Attribute, &name, &length)))
                return "hardware H.264 encoder";
            auto text = wide_to_utf8(name);
            CoTaskMemFree(name);
            return text;
        }
    } // namespace

    D3dDevice::~D3dDevice() {
        if (media_foundation_started)
            MFShutdown();
    }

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
        return static_cast<int64_t>((static_cast<uint64_t>(static_cast<uint32_t>(luid.HighPart)) << 32) | luid.LowPart);
    }

    ComPtr<IMFActivate> hardware_h264_activate(const LUID& luid) {
        MFT_REGISTER_TYPE_INFO input{MFMediaType_Video, MFVideoFormat_NV12};
        MFT_REGISTER_TYPE_INFO output{MFMediaType_Video, MFVideoFormat_H264};
        ComPtr<IMFAttributes> attributes;
        if (FAILED(MFCreateAttributes(&attributes, 1)) ||
            FAILED(attributes->SetUINT64(MFT_ENUM_ADAPTER_LUID, static_cast<UINT64>(luid_value(luid)))))
            return {};
        IMFActivate** activates = nullptr;
        UINT32 count = 0;
        const HRESULT enumerated = MFTEnum2(MFT_CATEGORY_VIDEO_ENCODER,
                                            MFT_ENUM_FLAG_HARDWARE | MFT_ENUM_FLAG_SORTANDFILTER,
                                            &input,
                                            &output,
                                            attributes.Get(),
                                            &activates,
                                            &count);
        if (FAILED(enumerated) || !activates)
            return {};
        ComPtr<IMFActivate> first;
        if (count > 0)
            first = activates[0];
        for (UINT32 i = 0; i < count; ++i) activates[i]->Release();
        CoTaskMemFree(activates);
        return first;
    }

    std::expected<HardwareAdapter, std::string> select_hardware_adapter(const std::shared_ptr<NvencApi>& nvenc) {
        ensure_com_mta();
        MediaFoundationGuard media_foundation;
        media_foundation.started = SUCCEEDED(MFStartup(MF_VERSION, MFSTARTUP_LITE));
        if (!media_foundation.started)
            return std::unexpected("Media Foundation unavailable");
        ComPtr<IDXGIFactory1> factory;
        if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))
            return std::unexpected("DXGI unavailable");
        std::vector<Probed> probed;
        ComPtr<IDXGIAdapter1> adapter;
        for (UINT index = 0; factory->EnumAdapters1(index, &adapter) != DXGI_ERROR_NOT_FOUND; ++index) {
            DXGI_ADAPTER_DESC1 desc{};
            if (FAILED(adapter->GetDesc1(&desc)) || (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) ||
                desc.VendorId == kMicrosoftVendor)
                continue;
            auto device = create_device(adapter.Get());
            if (!device)
                continue;
            Probed entry;
            entry.d3d = std::make_shared<D3dDevice>();
            entry.d3d->device = std::move(device);
            entry.d3d->vendor = desc.VendorId;
            entry.d3d->luid = desc.AdapterLuid;
            entry.d3d->name = wide_to_utf8(desc.Description);
            entry.candidate.vendor = desc.VendorId;
            entry.candidate.luid = luid_value(desc.AdapterLuid);
            if (desc.VendorId == kNvidiaVendor) {
                if (nvenc) {
                    if (auto found = find_nvenc_device(nvenc, entry.d3d->device.Get())) {
                        entry.nvenc = *found;
                        entry.candidate.nvenc_ok = true;
                    } else {
                        RTC_LOG(LS_INFO) << "NVENC on " << entry.d3d->name << ": " << found.error();
                    }
                }
            } else if (const auto activate = hardware_h264_activate(desc.AdapterLuid)) {
                entry.mft_name = friendly_name(activate.Get());
                entry.candidate.h264_mft_ok = true;
            }
            probed.push_back(std::move(entry));
        }
        std::vector<AdapterCandidate> candidates;
        for (const auto& entry : probed) candidates.push_back(entry.candidate);
        const auto choice = choose_adapter(candidates);
        if (!choice)
            return std::unexpected("No NVENC or hardware H.264 Media Foundation adapter");
        auto& chosen = probed[choice->index];
        chosen.d3d->media_foundation_started = std::exchange(media_foundation.started, false);
        RTC_LOG(LS_INFO) << "Hardware video encoding on " << chosen.d3d->name
                         << (choice->backend == HardwareBackend::Nvenc ? " (NVENC over Direct3D 11)"
                                                                       : " (Media Foundation H.264)");
        return HardwareAdapter{chosen.d3d, choice->backend, chosen.nvenc, chosen.mft_name};
    }

} // namespace driscord::media::detail
