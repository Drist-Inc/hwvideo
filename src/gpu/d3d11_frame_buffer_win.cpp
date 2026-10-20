#include "media/video/gpu/d3d11_frame_buffer_win.hpp"

#include "media/media_config.hpp"
#include "media/video/gpu/d3d11_shared_frames_win.hpp"
#include "utils/log.hpp"

#include "api/make_ref_counted.h"
#include "rtc_base/logging.h"
#include "third_party/libyuv/include/libyuv/convert.h"
#include "third_party/libyuv/include/libyuv/convert_from_argb.h"

#include <d3dcompiler.h>
#include <mferror.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <format>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace driscord::media::detail {
    using Microsoft::WRL::ComPtr;

    namespace {
        constexpr DXGI_FORMAT kBgra = DXGI_FORMAT_B8G8R8A8_UNORM;
        constexpr DXGI_FORMAT kNv12 = DXGI_FORMAT_NV12;
        constexpr std::string_view kStorage = "D3D11";
        constexpr int kMaxTaps = 4;

        int even(int value) { return (value + 1) & ~1; }

        std::unexpected<HRESULT> failed(HRESULT status) { return std::unexpected(status); }

        std::string hex(HRESULT status) { return std::format("0x{:08X}", static_cast<unsigned long>(status)); }

        constexpr std::string_view kNv12Shader = R"(Texture2D source : register(t0);
SamplerState bilinear : register(s0);
cbuffer Box : register(b0) {
    float2 origin;
    float2 extent;
    float2 inverse_size;
    int2 taps;
};
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 corner = float2((id << 1) & 2, id & 2);
    return float4(corner * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}
float3 box(float2 position) {
    float2 start = origin + floor(position) * extent;
    float2 stride = extent / float2(taps);
    float3 sum = float3(0.0, 0.0, 0.0);
    for (int y = 0; y < taps.y; ++y)
        for (int x = 0; x < taps.x; ++x)
            sum += source.SampleLevel(bilinear, (start + (float2(x, y) + 0.5) * stride) * inverse_size, 0).rgb;
    return sum / float(taps.x * taps.y);
}
float luma(float4 position : SV_Position) : SV_Target {
    return 0.0625 + dot(box(position.xy), float3(0.1826, 0.6142, 0.0620));
}
float2 chroma(float4 position : SV_Position) : SV_Target {
    float3 rgb = box(position.xy);
    return float2(0.5 + dot(rgb, float3(-0.1006, -0.3386, 0.4392)), 0.5 + dot(rgb, float3(0.4392, -0.3989, -0.0403)));
}
)";

        struct BoxConstants {
            std::array<float, 2> origin;
            std::array<float, 2> extent;
            std::array<float, 2> inverse_size;
            std::array<int32_t, 2> taps;
        };

        struct Nv12ShaderCode {
            ComPtr<ID3DBlob> vertex;
            std::array<ComPtr<ID3DBlob>, 2> pixel;
        };

        const Nv12ShaderCode* nv12_shader_code() {
            static const std::optional<Nv12ShaderCode> code = []() -> std::optional<Nv12ShaderCode> {
                Nv12ShaderCode compiled;
                const auto compile = [](const char* entry, const char* target, ComPtr<ID3DBlob>& blob) {
                    ComPtr<ID3DBlob> errors;
                    const HRESULT status = D3DCompile(kNv12Shader.data(),
                                                      kNv12Shader.size(),
                                                      "driscord_nv12",
                                                      nullptr,
                                                      nullptr,
                                                      entry,
                                                      target,
                                                      D3DCOMPILE_OPTIMIZATION_LEVEL3,
                                                      0,
                                                      &blob,
                                                      &errors);
                    if (FAILED(status))
                        RTC_LOG(LS_WARNING)
                            << "D3D11 NV12 shader: " << entry << " " << hex(status) << " "
                            << (errors ? std::string(static_cast<const char*>(errors->GetBufferPointer()),
                                                     errors->GetBufferSize())
                                       : std::string());
                    return SUCCEEDED(status);
                };
                if (!compile("vs", "vs_4_0", compiled.vertex) || !compile("luma", "ps_4_0", compiled.pixel[0]) ||
                    !compile("chroma", "ps_4_0", compiled.pixel[1]))
                    return std::nullopt;
                return compiled;
            }();
            return code ? &*code : nullptr;
        }

        int box_taps(float extent) { return std::clamp(static_cast<int>(std::ceil(extent / 2.0f)), 1, kMaxTaps); }

        uint64_t next_pool_revision() {
            static std::atomic<uint64_t> revision{0};
            return revision.fetch_add(1, std::memory_order_relaxed) + 1;
        }

        struct ExternalLease {
            std::shared_ptr<D3d11Slot> slot;
            ComPtr<IUnknown> keep_alive;
        };

        std::expected<ComPtr<ID3D11Texture2D>, HRESULT>
        create_encoder_texture(ID3D11Device& device, int width, int height) {
            constexpr std::array<UINT, 2> binds{D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE,
                                                D3D11_BIND_RENDER_TARGET};
            for (const UINT bind : binds) {
                auto texture = create_nv12_texture(device, width, height, D3D11_USAGE_DEFAULT, bind, 0);
                if (texture)
                    return texture;
                if (bind == binds.back())
                    return failed(texture.error());
            }
            return failed(E_FAIL);
        }

        void set_colour_spaces(ID3D11VideoContext& context, ID3D11VideoProcessor& processor) {
            ComPtr<ID3D11VideoContext1> context1;
            if (SUCCEEDED(context.QueryInterface(IID_PPV_ARGS(&context1)))) {
                context1->VideoProcessorSetStreamColorSpace1(&processor, 0, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
                context1->VideoProcessorSetOutputColorSpace1(&processor, DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P709);
                return;
            }
            D3D11_VIDEO_PROCESSOR_COLOR_SPACE input{};
            input.YCbCr_Matrix = 1;
            input.Nominal_Range = D3D11_VIDEO_PROCESSOR_NOMINAL_RANGE_0_255;
            D3D11_VIDEO_PROCESSOR_COLOR_SPACE output{};
            output.YCbCr_Matrix = 1;
            output.Nominal_Range = D3D11_VIDEO_PROCESSOR_NOMINAL_RANGE_16_235;
            context.VideoProcessorSetStreamColorSpace(&processor, 0, &input);
            context.VideoProcessorSetOutputColorSpace(&processor, &output);
        }

        void set_rgb_colour_spaces(ID3D11VideoContext& context, ID3D11VideoProcessor& processor) {
            ComPtr<ID3D11VideoContext1> context1;
            if (SUCCEEDED(context.QueryInterface(IID_PPV_ARGS(&context1)))) {
                context1->VideoProcessorSetStreamColorSpace1(&processor, 0, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
                context1->VideoProcessorSetOutputColorSpace1(&processor, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
                return;
            }
            D3D11_VIDEO_PROCESSOR_COLOR_SPACE colour{};
            colour.YCbCr_Matrix = 1;
            colour.Nominal_Range = D3D11_VIDEO_PROCESSOR_NOMINAL_RANGE_0_255;
            context.VideoProcessorSetStreamColorSpace(&processor, 0, &colour);
            context.VideoProcessorSetOutputColorSpace(&processor, &colour);
        }

        std::expected<ComPtr<ID3D11VideoProcessorEnumerator>, HRESULT>
        create_enumerator(ID3D11VideoDevice& video_device,
                          int source_width,
                          int source_height,
                          int width,
                          int height,
                          DXGI_FORMAT output_format = kNv12) {
            D3D11_VIDEO_PROCESSOR_CONTENT_DESC content{};
            content.InputFrameFormat = D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE;
            content.InputFrameRate = {60, 1};
            content.InputWidth = static_cast<UINT>(source_width);
            content.InputHeight = static_cast<UINT>(source_height);
            content.OutputFrameRate = {60, 1};
            content.OutputWidth = static_cast<UINT>(width);
            content.OutputHeight = static_cast<UINT>(height);
            content.Usage = D3D11_VIDEO_USAGE_PLAYBACK_NORMAL;
            ComPtr<ID3D11VideoProcessorEnumerator> enumerator;
            const HRESULT status = video_device.CreateVideoProcessorEnumerator(&content, &enumerator);
            if (FAILED(status))
                return failed(status);
            UINT input = 0;
            UINT output = 0;
            enumerator->CheckVideoProcessorFormat(kBgra, &input);
            enumerator->CheckVideoProcessorFormat(output_format, &output);
            if (!(input & D3D11_VIDEO_PROCESSOR_FORMAT_SUPPORT_INPUT) ||
                !(output & D3D11_VIDEO_PROCESSOR_FORMAT_SUPPORT_OUTPUT))
                return failed(MF_E_UNSUPPORTED_D3D_TYPE);
            return enumerator;
        }
    } // namespace

    std::expected<ComPtr<ID3D11Texture2D>, HRESULT> create_nv12_texture(ID3D11Device& device,
                                                                        int width,
                                                                        int height,
                                                                        D3D11_USAGE usage,
                                                                        UINT bind,
                                                                        UINT cpu_access,
                                                                        UINT misc) {
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = static_cast<UINT>(even(width));
        desc.Height = static_cast<UINT>(even(height));
        desc.MipLevels = 1;
        desc.ArraySize = 1;
        desc.Format = kNv12;
        desc.SampleDesc.Count = 1;
        desc.Usage = usage;
        desc.BindFlags = bind;
        desc.CPUAccessFlags = cpu_access;
        desc.MiscFlags = misc;
        ComPtr<ID3D11Texture2D> texture;
        const HRESULT status = device.CreateTexture2D(&desc, nullptr, &texture);
        if (FAILED(status))
            return failed(status);
        return texture;
    }

    D3d11Converter::D3d11Converter(std::shared_ptr<D3dDevice> d3d)
        : d3d_(std::move(d3d)) {
        d3d_->device->GetImmediateContext(&context_);
        d3d_->device.As(&multithread_);
        d3d_->device.As(&video_device_);
        context_.As(&video_context_);
    }

    bool D3d11Converter::supported(const D3dDevice& d3d) {
        ComPtr<ID3D11VideoDevice> video_device;
        if (FAILED(d3d.device.As(&video_device)))
            return false;
        return create_enumerator(*video_device.Get(), 64, 64, 64, 64).has_value();
    }

    std::expected<void, HRESULT> D3d11Converter::prepare(int source_width, int source_height, int width, int height) {
        if (processor_ && source_width_ == source_width && source_height_ == source_height && width_ == width &&
            height_ == height)
            return {};
        processor_.Reset();
        enumerator_.Reset();
        inputs_.clear();
        outputs_.clear();
        if (!video_device_ || !video_context_)
            return failed(E_NOINTERFACE);
        auto enumerator = create_enumerator(*video_device_.Get(), source_width, source_height, width, height);
        if (!enumerator)
            return failed(enumerator.error());
        enumerator_ = std::move(*enumerator);
        const HRESULT status = video_device_->CreateVideoProcessor(enumerator_.Get(), 0, &processor_);
        if (FAILED(status))
            return failed(status);
        video_context_->VideoProcessorSetStreamFrameFormat(processor_.Get(), 0, D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE);
        video_context_->VideoProcessorSetStreamAutoProcessingMode(processor_.Get(), 0, FALSE);
        set_colour_spaces(*video_context_.Get(), *processor_.Get());
        source_width_ = source_width;
        source_height_ = source_height;
        width_ = width;
        height_ = height;
        return {};
    }

    std::expected<void, HRESULT>
    D3d11Converter::convert(ID3D11Texture2D& source, const TextureView& view, ID3D11Texture2D& target) {
        if (shader_failed_ || (view.source.width <= view.width && view.source.height <= view.height))
            return blt(source, view, target);
        auto drawn = draw(source, view, target);
        if (drawn)
            return drawn;
        shader_failed_ = true;
        RTC_LOG(LS_WARNING) << "D3D11 NV12 shader: " << hex(drawn.error())
                            << "; the video processor scales the frames instead";
        return blt(source, view, target);
    }

    std::expected<void, HRESULT> D3d11Converter::prepare_shader() {
        if (pixel_shaders_[1])
            return {};
        auto& device = *d3d_->device.Get();
        const auto* code = nv12_shader_code();
        if (!code || !multithread_)
            return failed(E_NOINTERFACE);
        HRESULT status = device.CreateVertexShader(code->vertex->GetBufferPointer(),
                                                   code->vertex->GetBufferSize(),
                                                   nullptr,
                                                   &vertex_shader_);
        if (FAILED(status))
            return failed(status);
        D3D11_SAMPLER_DESC sampler{};
        sampler.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sampler.AddressU = D3D11_TEXTURE_ADDRESS_CLAMP;
        sampler.AddressV = D3D11_TEXTURE_ADDRESS_CLAMP;
        sampler.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        sampler.MaxLOD = D3D11_FLOAT32_MAX;
        status = device.CreateSamplerState(&sampler, &sampler_);
        if (FAILED(status))
            return failed(status);
        D3D11_RASTERIZER_DESC rasterizer{};
        rasterizer.FillMode = D3D11_FILL_SOLID;
        rasterizer.CullMode = D3D11_CULL_NONE;
        rasterizer.DepthClipEnable = TRUE;
        status = device.CreateRasterizerState(&rasterizer, &rasterizer_);
        if (FAILED(status))
            return failed(status);
        D3D11_BUFFER_DESC constants{};
        constants.ByteWidth = sizeof(BoxConstants);
        constants.Usage = D3D11_USAGE_DEFAULT;
        constants.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        status = device.CreateBuffer(&constants, nullptr, &constants_);
        if (FAILED(status))
            return failed(status);
        for (size_t plane = 0; plane < pixel_shaders_.size(); ++plane) {
            status = device.CreatePixelShader(code->pixel[plane]->GetBufferPointer(),
                                              code->pixel[plane]->GetBufferSize(),
                                              nullptr,
                                              &pixel_shaders_[plane]);
            if (FAILED(status))
                return failed(status);
        }
        return {};
    }

    std::expected<void, HRESULT>
    D3d11Converter::draw(ID3D11Texture2D& source, const TextureView& view, ID3D11Texture2D& target) {
        if (auto prepared = prepare_shader(); !prepared)
            return prepared;
        auto input = sources_.find(&source);
        if (input == sources_.end()) {
            if (sources_.size() >= kCaptureTextureSlots)
                sources_.clear();
            ComPtr<ID3D11ShaderResourceView> created;
            const HRESULT status = d3d_->device->CreateShaderResourceView(&source, nullptr, &created);
            if (FAILED(status))
                return failed(status);
            input = sources_.emplace(&source, std::move(created)).first;
        }
        auto output = planes_.find(&target);
        if (output == planes_.end()) {
            if (planes_.size() >= kEncoderTextureRing)
                planes_.clear();
            std::array<ComPtr<ID3D11RenderTargetView>, 2> created;
            constexpr std::array<DXGI_FORMAT, 2> formats{DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8_UNORM};
            for (size_t plane = 0; plane < created.size(); ++plane) {
                D3D11_RENDER_TARGET_VIEW_DESC desc{};
                desc.Format = formats[plane];
                desc.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
                const HRESULT status = d3d_->device->CreateRenderTargetView(&target, &desc, &created[plane]);
                if (FAILED(status))
                    return failed(status);
            }
            output = planes_.emplace(&target, std::move(created)).first;
        }
        D3D11_TEXTURE2D_DESC desc{};
        source.GetDesc(&desc);
        const std::array<FrameSize, 2> sizes{FrameSize{view.width, view.height},
                                             FrameSize{even(view.width) / 2, even(view.height) / 2}};
        ID3D11ShaderResourceView* const unbound = nullptr;
        multithread_->Enter();
        context_->IASetInputLayout(nullptr);
        context_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        context_->VSSetShader(vertex_shader_.Get(), nullptr, 0);
        context_->PSSetConstantBuffers(0, 1, constants_.GetAddressOf());
        context_->PSSetSamplers(0, 1, sampler_.GetAddressOf());
        context_->PSSetShaderResources(0, 1, input->second.GetAddressOf());
        context_->RSSetState(rasterizer_.Get());
        context_->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
        context_->OMSetDepthStencilState(nullptr, 0);
        for (size_t plane = 0; plane < sizes.size(); ++plane) {
            const auto [width, height] = sizes[plane];
            const float extent_x = static_cast<float>(view.source.width) / static_cast<float>(width);
            const float extent_y = static_cast<float>(view.source.height) / static_cast<float>(height);
            const BoxConstants constants{
                .origin = {static_cast<float>(view.source.x), static_cast<float>(view.source.y)},
                .extent = {extent_x, extent_y},
                .inverse_size = {1.0f / static_cast<float>(desc.Width), 1.0f / static_cast<float>(desc.Height)},
                .taps = {box_taps(extent_x), box_taps(extent_y)}};
            const D3D11_VIEWPORT viewport{0.0f,
                                          0.0f,
                                          static_cast<float>(width),
                                          static_cast<float>(height),
                                          0.0f,
                                          1.0f};
            context_->UpdateSubresource(constants_.Get(), 0, nullptr, &constants, 0, 0);
            context_->PSSetShader(pixel_shaders_[plane].Get(), nullptr, 0);
            context_->RSSetViewports(1, &viewport);
            context_->OMSetRenderTargets(1, output->second[plane].GetAddressOf(), nullptr);
            context_->Draw(3, 0);
        }
        context_->PSSetShaderResources(0, 1, &unbound);
        context_->OMSetRenderTargets(0, nullptr, nullptr);
        multithread_->Leave();
        return {};
    }

    std::expected<void, HRESULT>
    D3d11Converter::blt(ID3D11Texture2D& source, const TextureView& view, ID3D11Texture2D& target) {
        D3D11_TEXTURE2D_DESC source_desc{};
        source.GetDesc(&source_desc);
        if (auto prepared = prepare(static_cast<int>(source_desc.Width),
                                    static_cast<int>(source_desc.Height),
                                    view.width,
                                    view.height);
            !prepared)
            return prepared;
        auto input = inputs_.find(&source);
        if (input == inputs_.end()) {
            if (inputs_.size() >= kCaptureTextureSlots)
                inputs_.clear();
            D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC desc{};
            desc.ViewDimension = D3D11_VPIV_DIMENSION_TEXTURE2D;
            ComPtr<ID3D11VideoProcessorInputView> created;
            const HRESULT status =
                video_device_->CreateVideoProcessorInputView(&source, enumerator_.Get(), &desc, &created);
            if (FAILED(status))
                return failed(status);
            input = inputs_.emplace(&source, std::move(created)).first;
        }
        auto output = outputs_.find(&target);
        if (output == outputs_.end()) {
            if (outputs_.size() >= kEncoderTextureRing)
                outputs_.clear();
            D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC desc{};
            desc.ViewDimension = D3D11_VPOV_DIMENSION_TEXTURE2D;
            ComPtr<ID3D11VideoProcessorOutputView> created;
            const HRESULT status =
                video_device_->CreateVideoProcessorOutputView(&target, enumerator_.Get(), &desc, &created);
            if (FAILED(status))
                return failed(status);
            output = outputs_.emplace(&target, std::move(created)).first;
        }
        const RECT from{view.source.x,
                        view.source.y,
                        view.source.x + view.source.width,
                        view.source.y + view.source.height};
        const RECT to{0, 0, view.width, view.height};
        video_context_->VideoProcessorSetStreamSourceRect(processor_.Get(), 0, TRUE, &from);
        video_context_->VideoProcessorSetStreamDestRect(processor_.Get(), 0, TRUE, &to);
        video_context_->VideoProcessorSetOutputTargetRect(processor_.Get(), TRUE, &to);
        D3D11_VIDEO_PROCESSOR_STREAM stream{};
        stream.Enable = TRUE;
        stream.pInputSurface = input->second.Get();
        const HRESULT status = video_context_->VideoProcessorBlt(processor_.Get(), output->second.Get(), 0, 1, &stream);
        if (FAILED(status))
            return failed(status);
        return {};
    }

    struct D3d11Slot::Nv12Cache {
        struct Entry {
            explicit Entry(const std::shared_ptr<D3dDevice>& d3d)
                : converter(d3d) {}

            TextureView view;
            ComPtr<ID3D11Texture2D> texture;
            uint64_t allocation_revision = 0;
            uint64_t converted_epoch = 0;
            D3d11Converter converter;
        };

        std::atomic<uint64_t> epoch{0};
        std::mutex mutex;
        std::array<std::unique_ptr<Entry>, kEncoderConversionViews> entries;
    };

    D3d11Slot::D3d11Slot()
        : nv12_(std::make_unique<Nv12Cache>()) {}

    D3d11Slot::~D3d11Slot() = default;

    D3d11TexturePool::D3d11TexturePool(std::shared_ptr<D3dDevice> d3d, int width, int height)
        : d3d_(std::move(d3d))
        , revision_(next_pool_revision())
        , width_(width)
        , height_(height)
        , readback_(d3d_) {
        d3d_->device->GetImmediateContext(&context_);
    }

    const std::shared_ptr<D3dDevice>& D3d11TexturePool::d3d() const { return d3d_; }

    std::expected<void, HRESULT> D3d11TexturePool::create_slots(size_t count) {
        if (count > kCaptureTextureSlots - slots_.size())
            return failed(E_INVALIDARG);
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = static_cast<UINT>(width_);
        desc.Height = static_cast<UINT>(height_);
        desc.MipLevels = 1;
        desc.ArraySize = 1;
        desc.Format = kBgra;
        desc.SampleDesc.Count = 1;
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        for (size_t i = 0; i < count; ++i) {
            auto slot = std::make_shared<D3d11Slot>();
            slot->index_ = slots_.size();
            const HRESULT status = d3d_->device->CreateTexture2D(&desc, nullptr, &slot->texture);
            if (FAILED(status))
                return failed(status);
            slots_.push_back(std::move(slot));
        }
        return {};
    }

    std::expected<void, HRESULT> D3d11TexturePool::create_external_slots(size_t count) {
        if (count > kCaptureTextureSlots - slots_.size())
            return failed(E_INVALIDARG);
        for (size_t i = 0; i < count; ++i) {
            auto slot = std::make_shared<D3d11Slot>();
            slot->index_ = slots_.size();
            slots_.push_back(std::move(slot));
        }
        return {};
    }

    std::shared_ptr<D3d11Slot> D3d11TexturePool::acquire(ComPtr<ID3D11Texture2D> texture, ComPtr<IUnknown> keep_alive) {
        if (!texture)
            return nullptr;
        D3D11_TEXTURE2D_DESC desc{};
        texture->GetDesc(&desc);
        if (desc.Width != static_cast<UINT>(width_) || desc.Height != static_cast<UINT>(height_) ||
            desc.Format != kBgra)
            return nullptr;
        auto slot = acquire();
        if (!slot)
            return nullptr;
        slot->texture = std::move(texture);
        auto lease = std::make_shared<ExternalLease>(ExternalLease{std::move(slot), std::move(keep_alive)});
        return std::shared_ptr<D3d11Slot>(lease, lease->slot.get());
    }

    std::shared_ptr<D3d11Slot> D3d11TexturePool::acquire() {
        std::array<bool, kCaptureTextureSlots> busy{};
        for (size_t i = 0; i < slots_.size(); ++i) busy[i] = slots_[i].use_count() > 1;
        const auto index = next_free_slot(std::span<const bool>(busy.data(), slots_.size()), cursor_);
        if (!index)
            return nullptr;
        cursor_ = (*index + 1) % slots_.size();
        auto& slot = slots_[*index];
        // The pool is the sole slot owner here. No conversion can still be using
        // the slot, so acquire never locks the cache while capture owns D3D locks.
        if (slot->nv12_->epoch.fetch_add(1, std::memory_order_relaxed) + 1 == 0)
            slot->nv12_->epoch.fetch_add(1, std::memory_order_relaxed);
        return slot;
    }

    std::expected<std::optional<D3d11SharedNv12>, HRESULT>
    D3d11TexturePool::shared_nv12(const std::shared_ptr<D3d11Slot>& slot, const TextureView& view) {
        if (!slot || slot->index_ >= slots_.size() || slots_[slot->index_] != slot || view.width <= 0 ||
            view.height <= 0 || view.source.x < 0 || view.source.y < 0 || view.source.width <= 0 ||
            view.source.height <= 0 || view.source.width > width_ || view.source.height > height_ ||
            view.source.x > width_ - view.source.width || view.source.y > height_ - view.source.height)
            return failed(E_INVALIDARG);

        auto& cache = *slot->nv12_;
        std::scoped_lock lock(cache.mutex);
        const uint64_t epoch = cache.epoch.load(std::memory_order_relaxed);
        if (epoch == 0)
            return failed(E_INVALIDARG);
        std::unique_ptr<D3d11Slot::Nv12Cache::Entry>* selected = nullptr;
        for (auto& entry : cache.entries) {
            if (entry && entry->view == view) {
                selected = &entry;
                break;
            }
        }
        if (!selected) {
            for (auto& entry : cache.entries) {
                if (!entry || entry->converted_epoch != epoch) {
                    selected = &entry;
                    break;
                }
            }
        }
        if (!selected)
            return std::nullopt;
        if (!*selected)
            *selected = std::make_unique<D3d11Slot::Nv12Cache::Entry>(d3d_);
        auto& entry = **selected;
        if (entry.converted_epoch != epoch || entry.view != view) {
            if (!entry.texture || entry.view.width != view.width || entry.view.height != view.height) {
                auto texture = create_encoder_texture(*d3d_->device.Get(), view.width, view.height);
                if (!texture)
                    return failed(texture.error());
                entry.texture = std::move(*texture);
                ++entry.allocation_revision;
            }
            entry.converted_epoch = 0;
            entry.view = view;
            if (auto converted = entry.converter.convert(*slot->texture.Get(), view, *entry.texture.Get()); !converted)
                return failed(converted.error());
            context_->Flush();
            entry.converted_epoch = epoch;
        }
        return D3d11SharedNv12{revision_, slot->index_, entry.allocation_revision, entry.texture, slot};
    }

    class D3d11TexturePool::MappedNv12 : public webrtc::NV12BufferInterface {
    public:
        MappedNv12(std::shared_ptr<D3d11TexturePool> pool,
                   ComPtr<ID3D11Texture2D> staging,
                   const D3D11_MAPPED_SUBRESOURCE& mapped,
                   int width,
                   int height)
            : pool_(std::move(pool))
            , staging_(std::move(staging))
            , y_(static_cast<const uint8_t*>(mapped.pData))
            , stride_(static_cast<int>(mapped.RowPitch))
            , width_(width)
            , height_(height) {}

        int width() const override { return width_; }
        int height() const override { return height_; }
        int StrideY() const override { return stride_; }
        int StrideUV() const override { return stride_; }
        const uint8_t* DataY() const override { return y_; }
        const uint8_t* DataUV() const override { return y_ + static_cast<size_t>(stride_) * even(height_); }
        webrtc::scoped_refptr<webrtc::I420BufferInterface> ToI420() override { return pool_->to_i420(*this); }

    protected:
        ~MappedNv12() override {
            pool_->context_->Unmap(staging_.Get(), 0);
            pool_->recycle_staging(std::move(staging_));
        }

    private:
        const std::shared_ptr<D3d11TexturePool> pool_;
        ComPtr<ID3D11Texture2D> staging_;
        const uint8_t* const y_;
        const int stride_;
        const int width_;
        const int height_;
    };

    webrtc::scoped_refptr<webrtc::NV12BufferInterface>
    D3d11TexturePool::map_nv12(const std::shared_ptr<D3d11TexturePool>& pool,
                               const std::shared_ptr<D3d11Slot>& slot,
                               const TextureView& view) {
        if (pool->video_processor_failed_.load(std::memory_order_relaxed))
            return nullptr;
        const auto fail = [&pool](HRESULT status) -> webrtc::scoped_refptr<webrtc::NV12BufferInterface> {
            if (!pool->video_processor_failed_.exchange(true))
                RTC_LOG(LS_WARNING) << "D3D11 readback: NV12 " << hex(status)
                                    << "; copying BGRA frames to the CPU instead";
            return nullptr;
        };
        auto staging = pool->stage_nv12(slot, view);
        if (!staging)
            return fail(staging.error());
        D3D11_MAPPED_SUBRESOURCE mapped{};
        const HRESULT status = pool->context_->Map(staging->Get(), 0, D3D11_MAP_READ, 0, &mapped);
        if (FAILED(status))
            return fail(status);
        return webrtc::make_ref_counted<MappedNv12>(pool, std::move(*staging), mapped, view.width, view.height);
    }

    std::expected<ComPtr<ID3D11Texture2D>, HRESULT> D3d11TexturePool::stage_nv12(const std::shared_ptr<D3d11Slot>& slot,
                                                                                 const TextureView& view) {
        auto shared = shared_nv12(slot, view);
        if (!shared)
            return failed(shared.error());
        auto staging = take_staging(view.width, view.height);
        if (!staging)
            return staging;
        if (*shared) {
            context_->CopyResource(staging->Get(), (*shared)->texture.Get());
            return staging;
        }
        std::scoped_lock lock(readback_mutex_);
        if (auto prepared = prepare_readback(view.width, view.height); !prepared)
            return failed(prepared.error());
        if (auto converted = readback_.convert(*slot->texture.Get(), view, *readback_target_.Get()); !converted)
            return failed(converted.error());
        context_->CopyResource(staging->Get(), readback_target_.Get());
        return staging;
    }

    std::expected<ComPtr<ID3D11Texture2D>, HRESULT> D3d11TexturePool::take_staging(int width, int height) {
        {
            std::scoped_lock lock(recycle_mutex_);
            const auto found =
                std::ranges::find_if(idle_staging_, [width, height](const ComPtr<ID3D11Texture2D>& texture) {
                    D3D11_TEXTURE2D_DESC desc{};
                    texture->GetDesc(&desc);
                    return desc.Width == static_cast<UINT>(even(width)) &&
                           desc.Height == static_cast<UINT>(even(height));
                });
            if (found != idle_staging_.end()) {
                auto staging = std::move(*found);
                idle_staging_.erase(found);
                return staging;
            }
            idle_staging_.clear();
        }
        return create_nv12_texture(*d3d_->device.Get(), width, height, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ);
    }

    void D3d11TexturePool::recycle_staging(ComPtr<ID3D11Texture2D> staging) {
        std::scoped_lock lock(recycle_mutex_);
        if (idle_staging_.size() < kCaptureTextureSlots)
            idle_staging_.push_back(std::move(staging));
    }

    webrtc::scoped_refptr<webrtc::I420BufferInterface>
    D3d11TexturePool::to_i420(const webrtc::NV12BufferInterface& nv12) {
        webrtc::scoped_refptr<webrtc::I420Buffer> i420;
        {
            std::scoped_lock lock(recycle_mutex_);
            i420 = i420_buffers_.CreateI420Buffer(nv12.width(), nv12.height());
        }
        if (!i420 || libyuv::NV12ToI420(nv12.DataY(),
                                        nv12.StrideY(),
                                        nv12.DataUV(),
                                        nv12.StrideUV(),
                                        i420->MutableDataY(),
                                        i420->StrideY(),
                                        i420->MutableDataU(),
                                        i420->StrideU(),
                                        i420->MutableDataV(),
                                        i420->StrideV(),
                                        nv12.width(),
                                        nv12.height()))
            return nullptr;
        return i420;
    }

    std::expected<void, HRESULT> D3d11TexturePool::prepare_readback(int width, int height) {
        if (readback_target_ && readback_width_ == width && readback_height_ == height)
            return {};
        readback_target_.Reset();
        auto target =
            create_nv12_texture(*d3d_->device.Get(), width, height, D3D11_USAGE_DEFAULT, D3D11_BIND_RENDER_TARGET, 0);
        if (!target)
            return failed(target.error());
        readback_target_ = std::move(*target);
        readback_width_ = width;
        readback_height_ = height;
        return {};
    }

    D3d11TexturePool::I420Result D3d11TexturePool::read_bgra(ID3D11Texture2D& texture, const TextureView& view) {
        std::scoped_lock lock(readback_mutex_);
        if (!bgra_staging_) {
            D3D11_TEXTURE2D_DESC desc{};
            texture.GetDesc(&desc);
            desc.Usage = D3D11_USAGE_STAGING;
            desc.BindFlags = 0;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            desc.MiscFlags = 0;
            const HRESULT status = d3d_->device->CreateTexture2D(&desc, nullptr, &bgra_staging_);
            if (FAILED(status))
                return failed(status);
        }
        const PixelRect& source = view.source;
        const D3D11_BOX region{static_cast<UINT>(source.x),
                               static_cast<UINT>(source.y),
                               0,
                               static_cast<UINT>(source.x + source.width),
                               static_cast<UINT>(source.y + source.height),
                               1};
        context_->CopySubresourceRegion(bgra_staging_.Get(), 0, 0, 0, 0, &texture, 0, &region);
        D3D11_MAPPED_SUBRESOURCE mapped{};
        const HRESULT status = context_->Map(bgra_staging_.Get(), 0, D3D11_MAP_READ, 0, &mapped);
        if (FAILED(status))
            return failed(status);
        auto cropped = webrtc::I420Buffer::Create(source.width, source.height);
        const int copied = libyuv::ARGBToI420Matrix(static_cast<const uint8_t*>(mapped.pData),
                                                    static_cast<int>(mapped.RowPitch),
                                                    cropped->MutableDataY(),
                                                    cropped->StrideY(),
                                                    cropped->MutableDataU(),
                                                    cropped->StrideU(),
                                                    cropped->MutableDataV(),
                                                    cropped->StrideV(),
                                                    &libyuv::kArgbH709Constants,
                                                    source.width,
                                                    source.height);
        context_->Unmap(bgra_staging_.Get(), 0);
        if (copied)
            return failed(E_FAIL);
        if (source.width == view.width && source.height == view.height)
            return cropped;
        auto scaled = webrtc::I420Buffer::Create(view.width, view.height);
        scaled->ScaleFrom(*cropped);
        return scaled;
    }

    D3d11FrameBuffer::D3d11FrameBuffer(std::shared_ptr<D3d11TexturePool> pool,
                                       std::shared_ptr<D3d11Slot> slot,
                                       TextureView view)
        : pool_(std::move(pool))
        , slot_(std::move(slot))
        , view_(view) {}

    const D3d11FrameBuffer* D3d11FrameBuffer::from(const webrtc::VideoFrameBuffer& buffer) {
        return buffer.type() == Type::kNative && buffer.storage_representation() == kStorage
                   ? static_cast<const D3d11FrameBuffer*>(&buffer)
                   : nullptr;
    }

    webrtc::VideoFrameBuffer::Type D3d11FrameBuffer::type() const { return Type::kNative; }

    int D3d11FrameBuffer::width() const { return view_.width; }

    int D3d11FrameBuffer::height() const { return view_.height; }

    ID3D11Texture2D& D3d11FrameBuffer::texture() const { return *slot_->texture.Get(); }

    const TextureView& D3d11FrameBuffer::view() const { return view_; }

    ID3D11Device* D3d11FrameBuffer::device() const { return pool_->d3d()->device.Get(); }

    uint64_t D3d11FrameBuffer::pool_revision() const { return pool_->revision_; }

    std::expected<std::optional<D3d11SharedNv12>, HRESULT> D3d11FrameBuffer::shared_nv12() const {
        return pool_->shared_nv12(slot_, view_);
    }

    std::string D3d11FrameBuffer::storage_representation() const { return std::string(kStorage); }

    webrtc::scoped_refptr<webrtc::NV12BufferInterface> D3d11FrameBuffer::mapped_nv12() {
        std::call_once(nv12_once_, [this] { nv12_ = D3d11TexturePool::map_nv12(pool_, slot_, view_); });
        return nv12_;
    }

    webrtc::scoped_refptr<webrtc::I420BufferInterface> D3d11FrameBuffer::ToI420() {
        std::call_once(i420_once_, [this] {
            if (auto nv12 = mapped_nv12()) {
                i420_ = nv12->ToI420();
                return;
            }
            auto i420 = pool_->read_bgra(*slot_->texture.Get(), view_);
            if (!i420) {
                RTC_LOG(LS_WARNING) << "D3D11 readback: BGRA copy " << hex(i420.error());
                return;
            }
            i420_ = std::move(*i420);
        });
        return i420_;
    }

    webrtc::scoped_refptr<webrtc::VideoFrameBuffer> D3d11FrameBuffer::GetMappedFrameBuffer(std::span<Type> types) {
        const auto accepts = [types](Type type) { return std::ranges::find(types, type) != types.end(); };
        if (accepts(Type::kNV12)) {
            if (auto nv12 = mapped_nv12())
                return nv12;
        }
        if (accepts(Type::kI420))
            return ToI420();
        return nullptr;
    }

    webrtc::scoped_refptr<webrtc::VideoFrameBuffer> D3d11FrameBuffer::CropAndScale(int offset_x,
                                                                                   int offset_y,
                                                                                   int crop_width,
                                                                                   int crop_height,
                                                                                   int scaled_width,
                                                                                   int scaled_height) {
        const auto next =
            crop_and_scale(view_, {offset_x, offset_y, crop_width, crop_height}, scaled_width, scaled_height);
        if (!next)
            return nullptr;
        return webrtc::make_ref_counted<D3d11FrameBuffer>(pool_, slot_, *next);
    }

    D3d11EncoderInput::D3d11EncoderInput(std::shared_ptr<D3dDevice> d3d, int width, int height)
        : d3d_(std::move(d3d))
        , width_(width)
        , height_(height)
        , converter_(d3d_) {
        d3d_->device->GetImmediateContext(&context_);
    }

    std::expected<void, HRESULT> D3d11EncoderInput::create() {
        ring_.clear();
        for (size_t i = 0; i < kEncoderTextureRing; ++i) {
            auto texture = create_encoder_texture(*d3d_->device.Get(), width_, height_);
            if (!texture)
                return failed(texture.error());
            ring_.push_back(std::move(*texture));
        }
        return {};
    }

    std::expected<D3d11EncoderInput::Nv12, HRESULT> D3d11EncoderInput::convert(const D3d11FrameBuffer& frame) {
        if (ring_.empty() || frame.view().width != width_ || frame.view().height != height_ ||
            frame.device() != d3d_->device.Get())
            return failed(E_INVALIDARG);
        const size_t index = cursor_;
        cursor_ = (cursor_ + 1) % ring_.size();
        if (auto converted = converter_.convert(frame.texture(), frame.view(), *ring_[index].Get()); !converted)
            return failed(converted.error());
        context_->Flush();
        return Nv12{index, ring_[index].Get()};
    }

    struct D3d11PreviewReader::Impl {
        enum class SlotState
        {
            Free,
            Pending
        };

        struct Slot {
            ComPtr<ID3D11Texture2D> staging;
            SlotState state = SlotState::Free;
            uint64_t sequence = 0;
            int64_t timestamp_us = 0;
        };

        explicit Impl(std::shared_ptr<D3dDevice> device);
        std::expected<void, HRESULT> configure(const D3d11FrameBuffer& frame, Mode mode, DXGI_FORMAT output_format);
        std::expected<void, HRESULT>
        prepare(const D3D11_TEXTURE2D_DESC& source, const FrameSize& size, DXGI_FORMAT output_format);
        std::expected<void, HRESULT> prepare_readback(const FrameSize& size);
        std::expected<std::optional<BgraVideoFrameView>, HRESULT> collect();
        std::expected<void, HRESULT> blt(const D3d11FrameBuffer& frame, ID3D11VideoProcessorOutputView& target);
        std::expected<void, HRESULT> enqueue(const D3d11FrameBuffer& frame, int64_t timestamp_us);
        std::expected<std::optional<GpuVideoFrameView>, HRESULT> draw(const D3d11FrameBuffer& frame,
                                                                      int64_t timestamp_us);

        const std::shared_ptr<D3dDevice> d3d;
        ComPtr<ID3D11DeviceContext> context;
        ComPtr<ID3D11VideoDevice> video_device;
        ComPtr<ID3D11VideoContext> video_context;
        ComPtr<ID3D11VideoProcessorEnumerator> enumerator;
        ComPtr<ID3D11VideoProcessor> processor;
        ComPtr<ID3D11Texture2D> target;
        ComPtr<ID3D11VideoProcessorOutputView> output;
        std::map<ID3D11Texture2D*, ComPtr<ID3D11VideoProcessorInputView>> inputs;
        std::array<Slot, kLocalPreviewStagingSlots> slots;
        std::shared_ptr<D3d11SharedFrames> frames;
        std::map<ID3D11Texture2D*, ComPtr<ID3D11VideoProcessorOutputView>> frame_outputs;
        DXGI_FORMAT format = kBgra;
        int source_width = 0;
        int source_height = 0;
        int width = 0;
        int height = 0;
        size_t cursor = 0;
        uint64_t sequence = 0;
    };

    D3d11PreviewReader::Impl::Impl(std::shared_ptr<D3dDevice> device)
        : d3d(std::move(device)) {
        if (d3d && d3d->device) {
            d3d->device->GetImmediateContext(&context);
            d3d->device.As(&video_device);
            context.As(&video_context);
        }
    }

    std::expected<void, HRESULT>
    D3d11PreviewReader::Impl::configure(const D3d11FrameBuffer& frame, Mode mode, DXGI_FORMAT output_format) {
        if (!d3d || frame.device() != d3d->device.Get() || frame.width() <= 0 || frame.height() <= 0)
            return failed(E_INVALIDARG);
        D3D11_TEXTURE2D_DESC source{};
        frame.texture().GetDesc(&source);
        const auto size = [&frame, mode]() -> FrameSize {
            switch (mode) {
                case Mode::Remote:
                    return fit_within(frame.width(), frame.height(), kRemotePreviewMaxWidth, kRemotePreviewMaxHeight);
                case Mode::Bounded:
                    return fit_within(frame.width(), frame.height(), kLocalPreviewMaxWidth, kLocalPreviewMaxHeight);
                case Mode::FullResolution:
                    return {frame.width(), frame.height()};
            }
            LOG_ERROR() << "D3d11PreviewReader: invalid preview mode " << static_cast<int>(mode);
            return {};
        }();
        if (size.width <= 0 || size.height <= 0)
            return failed(E_INVALIDARG);
        return prepare(source, size, output_format);
    }

    std::expected<void, HRESULT> D3d11PreviewReader::Impl::prepare(const D3D11_TEXTURE2D_DESC& source,
                                                                   const FrameSize& size,
                                                                   DXGI_FORMAT output_format) {
        const bool ready = output_format == kNv12 ? frames != nullptr : output && slots.front().staging;
        if (processor && ready && format == output_format && source_width == static_cast<int>(source.Width) &&
            source_height == static_cast<int>(source.Height) && width == size.width && height == size.height)
            return {};
        if (!video_device || !video_context)
            return failed(E_NOINTERFACE);
        processor.Reset();
        output.Reset();
        target.Reset();
        inputs.clear();
        frame_outputs.clear();
        slots = {};
        cursor = 0;
        auto fresh = create_enumerator(*video_device.Get(),
                                       static_cast<int>(source.Width),
                                       static_cast<int>(source.Height),
                                       size.width,
                                       size.height,
                                       output_format);
        if (!fresh)
            return failed(fresh.error());
        enumerator = std::move(*fresh);
        HRESULT status = video_device->CreateVideoProcessor(enumerator.Get(), 0, &processor);
        if (FAILED(status))
            return failed(status);
        video_context->VideoProcessorSetStreamFrameFormat(processor.Get(), 0, D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE);
        video_context->VideoProcessorSetStreamAutoProcessingMode(processor.Get(), 0, FALSE);
        if (output_format == kNv12) {
            set_colour_spaces(*video_context.Get(), *processor.Get());
            if (!frames)
                frames = create_render_frames(*d3d->device.Get());
            if (!frames) {
                processor.Reset();
                return failed(E_NOINTERFACE);
            }
        } else {
            set_rgb_colour_spaces(*video_context.Get(), *processor.Get());
            if (auto prepared = prepare_readback(size); !prepared)
                return prepared;
        }
        format = output_format;
        source_width = static_cast<int>(source.Width);
        source_height = static_cast<int>(source.Height);
        width = size.width;
        height = size.height;
        return {};
    }

    std::expected<void, HRESULT> D3d11PreviewReader::Impl::prepare_readback(const FrameSize& size) {
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = static_cast<UINT>(size.width);
        desc.Height = static_cast<UINT>(size.height);
        desc.MipLevels = 1;
        desc.ArraySize = 1;
        desc.Format = kBgra;
        desc.SampleDesc.Count = 1;
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = D3D11_BIND_RENDER_TARGET;
        HRESULT status = d3d->device->CreateTexture2D(&desc, nullptr, &target);
        if (FAILED(status))
            return failed(status);
        D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC view{};
        view.ViewDimension = D3D11_VPOV_DIMENSION_TEXTURE2D;
        status = video_device->CreateVideoProcessorOutputView(target.Get(), enumerator.Get(), &view, &output);
        if (FAILED(status))
            return failed(status);
        desc.Usage = D3D11_USAGE_STAGING;
        desc.BindFlags = 0;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        for (auto& slot : slots) {
            status = d3d->device->CreateTexture2D(&desc, nullptr, &slot.staging);
            if (FAILED(status)) {
                output.Reset();
                return failed(status);
            }
        }
        return {};
    }

    std::expected<std::optional<BgraVideoFrameView>, HRESULT> D3d11PreviewReader::Impl::collect() {
        std::array<size_t, kLocalPreviewStagingSlots> order{};
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::ranges::sort(order,
                          [this](size_t left, size_t right) { return slots[left].sequence > slots[right].sequence; });
        for (const size_t index : order) {
            auto& slot = slots[index];
            if (slot.state == SlotState::Free)
                continue;
            D3D11_MAPPED_SUBRESOURCE mapped{};
            const HRESULT status =
                context->Map(slot.staging.Get(), 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &mapped);
            if (status == DXGI_ERROR_WAS_STILL_DRAWING)
                continue;
            if (FAILED(status))
                return failed(status);
            struct Unmap {
                ID3D11DeviceContext& context;
                ID3D11Texture2D& texture;
                ~Unmap() { context.Unmap(&texture, 0); }
            } unmap{*context.Get(), *slot.staging.Get()};
            const int stride = width * 4;
            if (mapped.RowPitch < static_cast<UINT>(stride))
                return failed(E_UNEXPECTED);
            auto pixels = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(stride) * height);
            for (int row = 0; row < height; ++row)
                std::memcpy(pixels->data() + static_cast<size_t>(row) * stride,
                            static_cast<const uint8_t*>(mapped.pData) + static_cast<size_t>(row) * mapped.RowPitch,
                            static_cast<size_t>(stride));
            const uint64_t completed = slot.sequence;
            const int64_t timestamp_us = slot.timestamp_us;
            // These copies precede the mapped copy on the same immediate context,
            // so older staging slots are also finished and can be reused.
            for (auto& old : slots)
                if (old.sequence <= completed)
                    old.state = SlotState::Free;
            return BgraVideoFrameView{.data = pixels->data(),
                                      .stride = stride,
                                      .width = width,
                                      .height = height,
                                      .timestamp_us = timestamp_us,
                                      .keep_alive = std::move(pixels)};
        }
        return std::nullopt;
    }

    std::expected<void, HRESULT> D3d11PreviewReader::Impl::blt(const D3d11FrameBuffer& frame,
                                                               ID3D11VideoProcessorOutputView& target_view) {
        auto found = inputs.find(&frame.texture());
        if (found == inputs.end()) {
            if (inputs.size() >= kCaptureTextureSlots)
                inputs.clear();
            D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC desc{};
            desc.ViewDimension = D3D11_VPIV_DIMENSION_TEXTURE2D;
            ComPtr<ID3D11VideoProcessorInputView> input;
            const HRESULT status =
                video_device->CreateVideoProcessorInputView(&frame.texture(), enumerator.Get(), &desc, &input);
            if (FAILED(status))
                return failed(status);
            found = inputs.emplace(&frame.texture(), std::move(input)).first;
        }
        const auto& source = frame.view().source;
        const RECT from{source.x, source.y, source.x + source.width, source.y + source.height};
        const RECT to{0, 0, width, height};
        video_context->VideoProcessorSetStreamSourceRect(processor.Get(), 0, TRUE, &from);
        video_context->VideoProcessorSetStreamDestRect(processor.Get(), 0, TRUE, &to);
        video_context->VideoProcessorSetOutputTargetRect(processor.Get(), TRUE, &to);
        D3D11_VIDEO_PROCESSOR_STREAM stream{};
        stream.Enable = TRUE;
        stream.pInputSurface = found->second.Get();
        const HRESULT status = video_context->VideoProcessorBlt(processor.Get(), &target_view, 0, 1, &stream);
        if (FAILED(status))
            return failed(status);
        return {};
    }

    std::expected<void, HRESULT> D3d11PreviewReader::Impl::enqueue(const D3d11FrameBuffer& frame,
                                                                   int64_t timestamp_us) {
        std::array<bool, kLocalPreviewStagingSlots> busy{};
        for (size_t i = 0; i < slots.size(); ++i) busy[i] = slots[i].state == SlotState::Pending;
        const auto index = next_free_slot(busy, cursor);
        if (!index)
            return {};
        if (auto drawn = blt(frame, *output.Get()); !drawn)
            return drawn;
        auto& slot = slots[*index];
        context->CopyResource(slot.staging.Get(), target.Get());
        // Submit the copy even when dynacast has paused the hardware encoder.
        // Flush submits commands without waiting for the GPU to finish them.
        context->Flush();
        slot.state = SlotState::Pending;
        slot.sequence = ++sequence;
        slot.timestamp_us = timestamp_us;
        cursor = (*index + 1) % slots.size();
        return {};
    }

    std::expected<std::optional<GpuVideoFrameView>, HRESULT>
    D3d11PreviewReader::Impl::draw(const D3d11FrameBuffer& frame, int64_t timestamp_us) {
        auto rendered = render_frame(*frames, width, height, [&](ID3D11Texture2D& texture) -> HRESULT {
            auto found = frame_outputs.find(&texture);
            if (found == frame_outputs.end()) {
                D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC desc{};
                desc.ViewDimension = D3D11_VPOV_DIMENSION_TEXTURE2D;
                ComPtr<ID3D11VideoProcessorOutputView> view;
                const HRESULT status =
                    video_device->CreateVideoProcessorOutputView(&texture, enumerator.Get(), &desc, &view);
                if (FAILED(status))
                    return status;
                found = frame_outputs.emplace(&texture, std::move(view)).first;
            }
            const auto drawn = blt(frame, *found->second.Get());
            return drawn ? S_OK : drawn.error();
        });
        if (!rendered)
            return failed(rendered.error());
        if (!*rendered)
            return std::nullopt;
        return GpuVideoFrameView{.frame = std::move(*rendered),
                                 .width = width,
                                 .height = height,
                                 .encoded_width = width,
                                 .encoded_height = height,
                                 .timestamp_us = timestamp_us,
                                 .color = VideoColor::Bt709Limited};
    }

    D3d11PreviewReader::D3d11PreviewReader(std::shared_ptr<D3dDevice> d3d)
        : impl_(std::make_unique<Impl>(std::move(d3d))) {}

    D3d11PreviewReader::~D3d11PreviewReader() = default;

    std::expected<std::optional<BgraVideoFrameView>, HRESULT> D3d11PreviewReader::collect() { return impl_->collect(); }

    std::expected<std::optional<BgraVideoFrameView>, HRESULT>
    D3d11PreviewReader::poll(const D3d11FrameBuffer& frame, int64_t timestamp_us, Mode mode) {
        if (timestamp_us < 0)
            return failed(E_INVALIDARG);
        if (auto configured = impl_->configure(frame, mode, kBgra); !configured)
            return failed(configured.error());
        auto ready = impl_->collect();
        if (!ready)
            return ready;
        if (auto queued = impl_->enqueue(frame, timestamp_us); !queued)
            return failed(queued.error());
        return ready;
    }

    std::expected<std::optional<GpuVideoFrameView>, HRESULT>
    D3d11PreviewReader::draw(const D3d11FrameBuffer& frame, int64_t timestamp_us, Mode mode) {
        if (timestamp_us < 0)
            return failed(E_INVALIDARG);
        if (auto configured = impl_->configure(frame, mode, kNv12); !configured)
            return failed(configured.error());
        return impl_->draw(frame, timestamp_us);
    }

} // namespace driscord::media::detail
