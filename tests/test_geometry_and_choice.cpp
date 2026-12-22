#include "hwvideo/adapter_choice.hpp"
#include "hwvideo/encoder.hpp"
#include "hwvideo/frame_geometry.hpp"
#include "hwvideo/frame_reader.hpp"
#include "hwvideo/readback_buffers.hpp"
#include "hwvideo/types.hpp"
#include "test_check.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

using namespace hwvideo;

int main() {
    // 1. fit_within & fit_nv12_within
    HWVIDEO_CHECK((fit_within(1920, 1080, 1920, 1080) == FrameSize{1920, 1080}));
    HWVIDEO_CHECK((fit_within(3840, 2160, 1920, 1080) == FrameSize{1920, 1080}));
    HWVIDEO_CHECK((fit_within(0, 1080, 1920, 1080) == FrameSize{0, 0}));
    HWVIDEO_CHECK((fit_within(1920, 1080, 0, 1080) == FrameSize{0, 0}));

    const auto nv12_odd = fit_nv12_within(1921, 1081, 1921, 1081);
    HWVIDEO_CHECK(nv12_odd.width == 1920 && nv12_odd.height == 1080);
    HWVIDEO_CHECK(nv12_odd.width % 2 == 0 && nv12_odd.height % 2 == 0);
    HWVIDEO_CHECK((fit_nv12_within(100, 100, 1, 100) == FrameSize{0, 0}));
    const auto nv12_small = fit_nv12_within(3, 3, 2, 2);
    HWVIDEO_CHECK((nv12_small == FrameSize{2, 2}));
    HWVIDEO_CHECK((fit_nv12_within(1365, 767, 0, 0) == FrameSize{1364, 766}));
    HWVIDEO_CHECK((fit_nv12_within(1, 1, 0, 0) == FrameSize{2, 2}));
    HWVIDEO_CHECK((fit_nv12_within(0, 100, 0, 0) == FrameSize{0, 0}));
    HWVIDEO_CHECK(kCaptureTextureSlots >= 9);
    HWVIDEO_CHECK(kGpuReadTextures >= 32);

    // 2. GpuVideoFrameView::texture_width/height overflow & edge safety
    GpuVideoFrameView edge_view{};
    edge_view.width = 0;
    edge_view.height = -5;
    HWVIDEO_CHECK(edge_view.texture_width() == 0 && edge_view.texture_height() == 0);
    edge_view.width = 1921;
    edge_view.height = 1081;
    HWVIDEO_CHECK(edge_view.texture_width() == 1922 && edge_view.texture_height() == 1082);
    edge_view.width = std::numeric_limits<int>::max();
    edge_view.height = std::numeric_limits<int>::max();
    HWVIDEO_CHECK(edge_view.texture_width() == kMaxFrameDimension && edge_view.texture_height() == kMaxFrameDimension);

    // 3. valid_encoder_settings & NativeFrameHandle named constructors
    HWVIDEO_CHECK(valid_encoder_settings({VideoCodec::H264, false, 1920, 1080, 4'000'000, 60.0, {}, false}));
    HWVIDEO_CHECK(!valid_encoder_settings({VideoCodec::H264, false, 1921, 1080, 4'000'000, 60.0, {}, false}));
    HWVIDEO_CHECK(!valid_encoder_settings({VideoCodec::H264, false, kMaxFrameDimension + 2, 1080, 4'000'000, 60.0, {}, false}));
    HWVIDEO_CHECK(!valid_encoder_settings({VideoCodec::H264, false, 1920, 1080, 0, 60.0, {}, false}));
    HWVIDEO_CHECK(!valid_encoder_settings({VideoCodec::H264, false, 1920, 1080, 4'000'000, std::nan(""), {}, false}));
    HWVIDEO_CHECK(!valid_encoder_settings({VideoCodec::H264, false, 1920, 1080, 4'000'000, 1e9, {}, false}));

    int dummy_tex = 0;
    HWVIDEO_CHECK(NativeFrameHandle::from_d3d11_texture(&dummy_tex, 1, 2).valid());
    HWVIDEO_CHECK(!NativeFrameHandle::from_d3d11_texture(nullptr).valid());
    HWVIDEO_CHECK(NativeFrameHandle::from_cuda_nv12(0x1000, 1920, 0, 1, 0).valid());
    HWVIDEO_CHECK(!NativeFrameHandle::from_cuda_nv12(0x1000, 1922, 0).valid()); // pitch not 4-byte aligned
    HWVIDEO_CHECK(!NativeFrameHandle::from_cuda_nv12(0x1000, 1920, -1).valid());
    HWVIDEO_CHECK(NativeFrameHandle::from_cv_pixel_buffer(&dummy_tex).valid());
    HWVIDEO_CHECK(!NativeFrameHandle::from_cv_pixel_buffer(nullptr).valid());

    // 4. crop_and_scale
    const TextureView full{{0, 0, 1920, 1080}, 1920, 1080};
    const auto half = crop_and_scale(full, {480, 270, 960, 540}, 640, 360);
    HWVIDEO_CHECK(half.has_value());
    HWVIDEO_CHECK((half->source == PixelRect{480, 270, 960, 540}));
    HWVIDEO_CHECK(half->width == 640 && half->height == 360);

    const auto quarter = crop_and_scale(*half, {160, 90, 320, 180}, 320, 180);
    HWVIDEO_CHECK(quarter.has_value());
    HWVIDEO_CHECK((quarter->source == PixelRect{720, 405, 480, 270}));

    HWVIDEO_CHECK(!crop_and_scale(full, {-1, 0, 100, 100}, 100, 100));
    HWVIDEO_CHECK(!crop_and_scale(full, {1900, 0, 100, 100}, 100, 100));
    HWVIDEO_CHECK(!crop_and_scale(full, {0, 0, 0, 100}, 100, 100));
    HWVIDEO_CHECK(!crop_and_scale(full, {0, 0, 100, 100}, 0, 100));

    const TextureView near_max{{std::numeric_limits<int>::max() - 10, 0, 100, 100}, 100, 100};
    HWVIDEO_CHECK(!crop_and_scale(near_max, {50, 0, 50, 100}, 50, 100));

    // 5. next_free_slot
    const std::array<bool, 4> busy1{true, true, false, true};
    HWVIDEO_CHECK(next_free_slot(busy1, 0) == 2);
    HWVIDEO_CHECK(next_free_slot(busy1, 3) == 2);
    HWVIDEO_CHECK(next_free_slot(busy1, 10) == 2);

    const std::array<bool, 3> all_busy{true, true, true};
    HWVIDEO_CHECK(!next_free_slot(all_busy, 0).has_value());
    HWVIDEO_CHECK(!next_free_slot({}, 0).has_value());

    // 6. choose_adapter
    const std::vector<AdapterCandidate> adapters{
        {0x8086, 1, false, true},
        {kNvidiaVendor, 2, true, true},
        {0x1002, 3, false, true},
    };
    const auto auto_pick = choose_adapter(adapters);
    HWVIDEO_CHECK(auto_pick.has_value() && auto_pick->index == 1 && auto_pick->backend == HardwareBackend::Nvenc);

    const auto mf_pick = choose_adapter(adapters, HardwareBackend::MediaFoundation);
    HWVIDEO_CHECK(mf_pick.has_value() && mf_pick->index == 0 && mf_pick->backend == HardwareBackend::MediaFoundation);

    const std::vector<AdapterCandidate> nvidia_only{{kNvidiaVendor, 2, false, true}};
    HWVIDEO_CHECK(!choose_adapter(nvidia_only).has_value());
    const auto nvidia_mf = choose_adapter(nvidia_only, HardwareBackend::MediaFoundation);
    HWVIDEO_CHECK(nvidia_mf.has_value() && nvidia_mf->index == 0 &&
                  nvidia_mf->backend == HardwareBackend::MediaFoundation);

    // 7. i420_to_nv12 <-> nv12_to_i420 exact round-trip (with padded strides & odd size)
    for (const auto [w, h] : std::array<std::pair<int, int>, 2>{{{16, 12}, {15, 9}}}) {
        const int uv_w = (w + 1) / 2;
        const int uv_h = (h + 1) / 2;
        const int src_y_stride = w + 7;
        const int src_u_stride = uv_w + 3;
        const int src_v_stride = uv_w + 5;
        const int nv12_y_stride = w + 11;
        const int nv12_uv_stride = uv_w * 2 + 6;

        std::vector<uint8_t> src_y(static_cast<size_t>(src_y_stride * h), 0);
        std::vector<uint8_t> src_u(static_cast<size_t>(src_u_stride * uv_h), 0);
        std::vector<uint8_t> src_v(static_cast<size_t>(src_v_stride * uv_h), 0);
        for (int r = 0; r < h; ++r)
            for (int c = 0; c < w; ++c)
                src_y[static_cast<size_t>(r * src_y_stride + c)] = static_cast<uint8_t>((r * 31 + c * 7) & 0xFF);
        for (int r = 0; r < uv_h; ++r) {
            for (int c = 0; c < uv_w; ++c) {
                src_u[static_cast<size_t>(r * src_u_stride + c)] = static_cast<uint8_t>((r * 13 + c * 5 + 1) & 0xFF);
                src_v[static_cast<size_t>(r * src_v_stride + c)] = static_cast<uint8_t>((r * 19 + c * 3 + 99) & 0xFF);
            }
        }

        std::vector<uint8_t> nv12_y(static_cast<size_t>(nv12_y_stride * h), 0xCC);
        std::vector<uint8_t> nv12_uv(static_cast<size_t>(nv12_uv_stride * uv_h), 0xCC);
        HWVIDEO_CHECK(i420_to_nv12(src_y.data(),
                                   src_y_stride,
                                   src_u.data(),
                                   src_u_stride,
                                   src_v.data(),
                                   src_v_stride,
                                   nv12_y.data(),
                                   nv12_y_stride,
                                   nv12_uv.data(),
                                   nv12_uv_stride,
                                   w,
                                   h));

        std::vector<uint8_t> out_y(static_cast<size_t>(src_y_stride * h), 0);
        std::vector<uint8_t> out_u(static_cast<size_t>(src_u_stride * uv_h), 0);
        std::vector<uint8_t> out_v(static_cast<size_t>(src_v_stride * uv_h), 0);
        HWVIDEO_CHECK(nv12_to_i420(nv12_y.data(),
                                   nv12_y_stride,
                                   nv12_uv.data(),
                                   nv12_uv_stride,
                                   out_y.data(),
                                   src_y_stride,
                                   out_u.data(),
                                   src_u_stride,
                                   out_v.data(),
                                   src_v_stride,
                                   w,
                                   h));

        // Check the whole planes, including untouched row padding in both formats.
        HWVIDEO_CHECK(out_y == src_y);
        HWVIDEO_CHECK(out_u == src_u);
        HWVIDEO_CHECK(out_v == src_v);
        for (int r = 0; r < h; ++r)
            for (int c = w; c < nv12_y_stride; ++c)
                HWVIDEO_CHECK(nv12_y[static_cast<size_t>(r * nv12_y_stride + c)] == 0xCC);
        for (int r = 0; r < uv_h; ++r)
            for (int c = uv_w * 2; c < nv12_uv_stride; ++c)
                HWVIDEO_CHECK(nv12_uv[static_cast<size_t>(r * nv12_uv_stride + c)] == 0xCC);
    }

    // Reject bad strides, null pointers, and oversized dimensions (overflow defense)
    std::array<uint8_t, 64> dummy{};
    HWVIDEO_CHECK(!i420_to_nv12(nullptr, 8, dummy.data(), 4, dummy.data(), 4, dummy.data(), 8, dummy.data(), 8, 8, 8));
    HWVIDEO_CHECK(!i420_to_nv12(dummy.data(), 4, dummy.data(), 4, dummy.data(), 4, dummy.data(), 8, dummy.data(), 8, 8, 8));
    HWVIDEO_CHECK(!i420_to_nv12(dummy.data(),
                                std::numeric_limits<int>::max(),
                                dummy.data(),
                                std::numeric_limits<int>::max(),
                                dummy.data(),
                                std::numeric_limits<int>::max(),
                                dummy.data(),
                                std::numeric_limits<int>::max(),
                                dummy.data(),
                                std::numeric_limits<int>::max(),
                                std::numeric_limits<int>::max(),
                                2));
    HWVIDEO_CHECK(!nv12_to_i420(dummy.data(),
                                kMaxFrameDimension + 2,
                                dummy.data(),
                                kMaxFrameDimension + 2,
                                dummy.data(),
                                kMaxFrameDimension + 2,
                                dummy.data(),
                                kMaxFrameDimension + 2,
                                dummy.data(),
                                kMaxFrameDimension + 2,
                                kMaxFrameDimension + 2,
                                2));

    // 8. ReadbackBuffers reuse, generation change, and multi-thread safety
    ReadbackBuffers pool;
    const uint8_t* first_ptr = nullptr;
    {
        auto b1 = pool.acquire(1024);
        b1[0] = 0x5A;
        first_ptr = b1.get();
    }
    {
        auto b2 = pool.acquire(1024);
        HWVIDEO_CHECK(b2.get() == first_ptr);
    }
    {
        auto stale = pool.acquire(1024);
        auto current = pool.acquire(2048);
        HWVIDEO_CHECK(stale && current);
        const auto* current_ptr = current.get();
        current.reset();
        stale.reset();
        // A late return after a resolution change must not serve a smaller allocation.
        HWVIDEO_CHECK(pool.acquire(2048).get() == current_ptr);
    }
    pool.clear();

    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&pool, t] {
            for (int i = 0; i < 64; ++i) {
                const size_t sz = (i % 2 == 0) ? 512 : 1024;
                auto buf = pool.acquire(sz);
                buf[0] = static_cast<uint8_t>(t);
                buf[sz - 1] = static_cast<uint8_t>(i);
            }
        });
    }
    for (auto& th : threads) th.join();

    // 9. Unified helper invariants (FaultKind, FPS clamping, from_nv12, I420FrameView overload, PlaneTextures)
    {
        const auto cfg = HardwareFault::config("cfg");
        const auto dev = HardwareFault::device("dev");
        const auto to = HardwareFault::timeout("to");
        HWVIDEO_CHECK(cfg.kind == FaultKind::Config && !cfg.device_lost);
        HWVIDEO_CHECK(dev.kind == FaultKind::DeviceLost && dev.device_lost);
        HWVIDEO_CHECK(to.kind == FaultKind::Timeout && !to.device_lost);

        HWVIDEO_CHECK(even_dimension(-1) == 0);
        HWVIDEO_CHECK(even_dimension(17) == 18);
        HWVIDEO_CHECK(even_dimension(std::numeric_limits<int>::max()) == kMaxFrameDimension);
        HWVIDEO_CHECK(clamp_encoder_fps(std::numeric_limits<double>::quiet_NaN()) == kMinEncoderFps);
        HWVIDEO_CHECK(clamp_encoder_fps(0.1) == kMinEncoderFps);
        HWVIDEO_CHECK(clamp_encoder_fps(9999.0) == kMaxEncoderFps);
        HWVIDEO_CHECK(fps_to_millihz(29.97) == 29970);

        GpuVideoFrameView gpu_view{};
        gpu_view.width = 16;
        gpu_view.height = 12;
        gpu_view.encoded_width = 16;
        gpu_view.encoded_height = 12;
        gpu_view.timestamp = 12345;
        gpu_view.timestamp_us = 67890;
        gpu_view.color = VideoColor::Bt2020Full;
        const auto decoded =
            DecodedVideoFrameView::from_nv12(gpu_view, dummy.data(), dummy.data() + 16, 16, 16, 16, 12, nullptr);
        HWVIDEO_CHECK(decoded.format == DecodedVideoFormat::Nv12);
        HWVIDEO_CHECK(decoded.timestamp == 12345 && decoded.timestamp_us == 67890);
        HWVIDEO_CHECK(decoded.color == VideoColor::Bt2020Full);
        HWVIDEO_CHECK(decoded.chroma_width() == 8 && decoded.chroma_height() == 6);

        const PlaneTextures pt{111, 222};
        HWVIDEO_CHECK(pt[0] == 111 && pt[1] == 222 && pt[2] == 0);

        std::array<uint8_t, 16> y_in{};
        std::array<uint8_t, 4> u_in{1, 2, 3, 4};
        std::array<uint8_t, 4> v_in{5, 6, 7, 8};
        std::array<uint8_t, 16> y_out{};
        std::array<uint8_t, 8> uv_out{};
        I420FrameView i420{y_in.data(), u_in.data(), v_in.data(), 4, 2, 2, 4, 4, nullptr};
        HWVIDEO_CHECK(i420_to_nv12(i420, y_out.data(), 4, uv_out.data(), 4));
        HWVIDEO_CHECK(uv_out[0] == 1 && uv_out[1] == 5 && uv_out[6] == 4 && uv_out[7] == 8);
    }

    std::cout << "test_geometry_and_choice: PASS\n";
    return 0;
}
