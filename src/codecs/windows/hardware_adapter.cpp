#include "hwvideo/platform/windows_mf.hpp"
#include "hwvideo/log.hpp"
#include "internal/dynamic_library.hpp"

#include <mfapi.h>
#include <mftransform.h>
#include <objbase.h>

#include <sstream>
#include <utility>
#include <vector>

namespace hwvideo::detail {
    using Microsoft::WRL::ComPtr;

    namespace {
        // Explicit GUID and dynamic lookup for MFT_ENUM_ADAPTER_LUID / MFTEnum2 so builds
        // remain portable across both MSVC Windows SDK and MinGW-w64 headers.
        constexpr GUID kMftEnumAdapterLuid{
            0x1d39518c, 0xe220, 0x4da8, {0xa0, 0x7f, 0xba, 0x17, 0x25, 0x52, 0xd6, 0xb1}};

        using MftEnum2Fn = HRESULT(STDAPICALLTYPE*)(GUID,
                                                    UINT32,
                                                    const MFT_REGISTER_TYPE_INFO*,
                                                    const MFT_REGISTER_TYPE_INFO*,
                                                    IMFAttributes*,
                                                    IMFActivate***,
                                                    UINT32*);

        MftEnum2Fn resolve_mft_enum2() {
            return internal::resolve_loaded_symbol<MftEnum2Fn>(L"mfplat.dll", "MFTEnum2");
        }

        struct MediaFoundationGuard {
            ~MediaFoundationGuard() {
                if (started)
                    MFShutdown();
            }
            bool started = false;
        };
    } // namespace

    std::string activate_friendly_name(IMFActivate* activate, std::string fallback) {
        if (!activate)
            return fallback;
        wchar_t* name = nullptr;
        UINT32 length = 0;
        if (FAILED(activate->GetAllocatedString(MFT_FRIENDLY_NAME_Attribute, &name, &length)) || !name)
            return fallback;
        auto text = wide_to_utf8(name);
        CoTaskMemFree(name);
        return text.empty() ? fallback : text;
    }

    std::vector<ComPtr<IMFActivate>> hardware_h264_activates(const LUID& luid) {
        const auto mft_enum2 = resolve_mft_enum2();
        if (!mft_enum2)
            return {};
        MFT_REGISTER_TYPE_INFO input{MFMediaType_Video, MFVideoFormat_NV12};
        MFT_REGISTER_TYPE_INFO output{MFMediaType_Video, MFVideoFormat_H264};
        ComPtr<IMFAttributes> attributes;
        if (FAILED(MFCreateAttributes(&attributes, 1)) ||
            FAILED(attributes->SetBlob(kMftEnumAdapterLuid, reinterpret_cast<const UINT8*>(&luid), sizeof(luid))))
            return {};
        IMFActivate** activates = nullptr;
        UINT32 count = 0;
        const HRESULT enumerated = mft_enum2(MFT_CATEGORY_VIDEO_ENCODER,
                                             MFT_ENUM_FLAG_HARDWARE | MFT_ENUM_FLAG_SORTANDFILTER,
                                             &input,
                                             &output,
                                             attributes.Get(),
                                             &activates,
                                             &count);
        if (FAILED(enumerated) || !activates)
            return {};
        std::vector<ComPtr<IMFActivate>> result;
        for (UINT32 i = 0; i < count; ++i) {
            activates[i]->SetBlob(kMftEnumAdapterLuid, reinterpret_cast<const UINT8*>(&luid), sizeof(luid));
            result.emplace_back(activates[i]);
            activates[i]->Release();
        }
        CoTaskMemFree(activates);
        return result;
    }

    ComPtr<IMFActivate> hardware_h264_activate(const LUID& luid) {
        auto candidates = hardware_h264_activates(luid);
        return candidates.empty() ? nullptr : candidates.front();
    }

    std::expected<void, std::string> probe_hardware_h264(const LUID& luid) {
        ensure_com_mta();
        auto candidates = hardware_h264_activates(luid);
        if (candidates.empty())
            return std::unexpected("No hardware H.264 encoder registered for this GPU");
        HRESULT status = E_FAIL;
        for (const auto& candidate : candidates) {
            ComPtr<IMFTransform> transform;
            status = candidate->ActivateObject(IID_PPV_ARGS(&transform));
            transform.Reset();
            candidate->ShutdownObject();
            if (SUCCEEDED(status))
                return {};
        }
        std::ostringstream message;
        message << "GPU driver cannot activate the H.264 encoder (0x" << std::hex << static_cast<uint32_t>(status)
                << ")";
        return std::unexpected(message.str());
    }

    std::vector<HardwareAdapter> enumerate_hardware_adapters(const std::shared_ptr<NvencApi>& nvenc) {
        ensure_com_mta();
        MediaFoundationGuard media_foundation;
        media_foundation.started = SUCCEEDED(MFStartup(MF_VERSION, MFSTARTUP_LITE));
        std::vector<HardwareAdapter> probed;
        for (const auto& d3d : enumerate_d3d_devices()) {
            if (d3d->vendor == kNvidiaVendor && nvenc) {
                if (auto found = find_nvenc_device(nvenc, d3d->device.Get()))
                    probed.push_back({d3d, HardwareBackend::Nvenc, *found, {}});
                else
                    HWVIDEO_LOG_INFO() << "NVENC on " << d3d->name << ": " << found.error();
            }
            if (media_foundation.started) {
                if (const auto activate = hardware_h264_activate(d3d->luid)) {
                    d3d->media_foundation_started = SUCCEEDED(MFStartup(MF_VERSION, MFSTARTUP_LITE));
                    if (d3d->media_foundation_started)
                        probed.push_back(
                            {d3d, HardwareBackend::MediaFoundation, {}, activate_friendly_name(activate.Get())});
                }
            }
        }
        return probed;
    }

    std::expected<HardwareAdapter, std::string> select_hardware_adapter(const std::shared_ptr<NvencApi>& nvenc,
                                                                        std::optional<HardwareBackend> preferred,
                                                                        std::optional<int64_t> luid,
                                                                        std::optional<std::string_view> persistent_id) {
        auto probed = enumerate_hardware_adapters(nvenc);
        std::vector<AdapterCandidate> candidates;
        for (const auto& entry : probed) {
            const auto id = luid_value(entry.d3d->luid);
            const bool matches = (!luid || id == *luid) && (!persistent_id || entry.d3d->id == *persistent_id);
            candidates.push_back({entry.d3d->vendor,
                                  id,
                                  matches && entry.backend == HardwareBackend::Nvenc,
                                  matches && entry.backend == HardwareBackend::MediaFoundation});
        }
        const auto choice = choose_adapter(candidates, preferred);
        if (!choice)
            return std::unexpected("No NVENC or hardware H.264 Media Foundation adapter");
        auto& chosen = probed[choice->index];
        HWVIDEO_LOG_INFO() << "Hardware video encoding on " << chosen.d3d->name
                           << (choice->backend == HardwareBackend::Nvenc ? " (NVENC over Direct3D 11)"
                                                                         : " (Media Foundation H.264)")
                           << (chosen.mft_name.empty() ? "" : ": " + chosen.mft_name);
        return HardwareAdapter{chosen.d3d, choice->backend, chosen.nvenc, chosen.mft_name};
    }

} // namespace hwvideo::detail
