#include "hwvideo/frame_geometry.hpp"
#include "hwvideo/pixel_convert.hpp"
#include "simd/pixel_convert_internal.hpp"
#include "test_check.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>

namespace {
    using namespace hwvideo;
    using namespace hwvideo::detail;
    using Clock = std::chrono::steady_clock;

    constexpr int kRounds = 11;

    struct Stats {
        double p50_us = 0.0;
        double p99_us = 0.0;
    };

    template<class Fn>
    Stats measure_us(Fn&& fn, int warmup, int iters) {
        for (int i = 0; i < warmup; ++i)
            fn();
        std::vector<double> samples;
        samples.reserve(static_cast<size_t>(iters));
        for (int i = 0; i < iters; ++i) {
            const auto t0 = Clock::now();
            fn();
            const auto t1 = Clock::now();
            samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::ranges::sort(samples);
        const size_t p50_idx = samples.size() / 2;
        const size_t p99_idx = std::min(samples.size() - 1, (samples.size() * 99) / 100);
        return Stats{samples[p50_idx], samples[p99_idx]};
    }

    // Hardware streaming read+write roofline probe (memcpy baseline at working-set size).
    double measure_memcpy_gbps(size_t bytes) {
        std::vector<uint8_t> a(bytes, 0x5A);
        std::vector<uint8_t> b(bytes, 0x00);
        const auto s = measure_us([&] { std::memcpy(b.data(), a.data(), bytes); }, 3, 21);
        volatile uint8_t sink = b[bytes / 2];
        (void)sink;
        // Effective R+W bytes = 2 * bytes
        return (2.0 * static_cast<double>(bytes)) / (s.p50_us * 1e3); // GB/s
    }

    // Legacy 2-pass unfused baseline: Scalar BGRA -> I420 -> Scalar I420 -> NV12.
    void unfused_bgra_to_i420_to_nv12_scalar(const uint8_t* src,
                                              int src_stride,
                                              uint8_t* tmp_y,
                                              uint8_t* tmp_u,
                                              uint8_t* tmp_v,
                                              uint8_t* dst_y,
                                              uint8_t* dst_uv,
                                              int width,
                                              int height) noexcept {
        const ChannelCoeffs c = make_channel_coeffs(PixelFormat::Bgra, ColorMatrix::Bt709Limited);
        const int uv_w = width / 2;
        for (int y = 0; y < height; y += 2) {
            const uint8_t* s0 = src + static_cast<size_t>(y) * static_cast<size_t>(src_stride);
            const uint8_t* s1 = s0 + static_cast<size_t>(src_stride);
            uint8_t* ty0 = tmp_y + static_cast<size_t>(y) * static_cast<size_t>(width);
            uint8_t* ty1 = ty0 + static_cast<size_t>(width);
            uint8_t* tu = tmp_u + static_cast<size_t>(y / 2) * static_cast<size_t>(uv_w);
            uint8_t* tv = tmp_v + static_cast<size_t>(y / 2) * static_cast<size_t>(uv_w);
            for (int x = 0; x < width; x += 2) {
                const uint8_t* p00 = s0 + static_cast<size_t>(x) * 4u;
                const uint8_t* p01 = p00 + 4u;
                const uint8_t* p10 = s1 + static_cast<size_t>(x) * 4u;
                const uint8_t* p11 = p10 + 4u;
                ty0[x] = clamp_u8(((c.y_c0 * p00[0] + c.y_c1 * p00[1] + c.y_c2 * p00[2] + 128) >> 8) + c.y_bias,
                                  c.y_min, c.y_max);
                ty0[x + 1] = clamp_u8(((c.y_c0 * p01[0] + c.y_c1 * p01[1] + c.y_c2 * p01[2] + 128) >> 8) + c.y_bias,
                                      c.y_min, c.y_max);
                ty1[x] = clamp_u8(((c.y_c0 * p10[0] + c.y_c1 * p10[1] + c.y_c2 * p10[2] + 128) >> 8) + c.y_bias,
                                  c.y_min, c.y_max);
                ty1[x + 1] = clamp_u8(((c.y_c0 * p11[0] + c.y_c1 * p11[1] + c.y_c2 * p11[2] + 128) >> 8) + c.y_bias,
                                      c.y_min, c.y_max);
                const int32_t c0 = (static_cast<int32_t>(p00[0]) + p01[0] + p10[0] + p11[0] + 2) >> 2;
                const int32_t c1 = (static_cast<int32_t>(p00[1]) + p01[1] + p10[1] + p11[1] + 2) >> 2;
                const int32_t c2 = (static_cast<int32_t>(p00[2]) + p01[2] + p10[2] + p11[2] + 2) >> 2;
                tu[x / 2] = clamp_u8(((c.u_c0 * c0 + c.u_c1 * c1 + c.u_c2 * c2 + 128) >> 8) + 128, c.uv_min, c.uv_max);
                tv[x / 2] = clamp_u8(((c.v_c0 * c0 + c.v_c1 * c1 + c.v_c2 * c2 + 128) >> 8) + 128, c.uv_min, c.uv_max);
            }
        }
        (void)i420_to_nv12_with_backend(SimdBackend::Scalar, tmp_y, width, tmp_u, uv_w, tmp_v, uv_w, dst_y, width,
                                        dst_uv, width, width, height);
    }

    double bench_convert(int width, int height, double roofline_gbps) {
        const size_t src_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
        const size_t y_bytes = static_cast<size_t>(width) * static_cast<size_t>(height);
        const size_t uv_bytes = y_bytes / 2u;
        std::vector<uint8_t> src(src_bytes);
        for (size_t i = 0; i < src_bytes; ++i)
            src[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);

        std::vector<uint8_t> tmp_y(y_bytes), tmp_u(uv_bytes / 2u), tmp_v(uv_bytes / 2u);
        std::vector<uint8_t> y_unfused(y_bytes), uv_unfused(uv_bytes);
        std::vector<uint8_t> y_scalar(y_bytes), uv_scalar(uv_bytes);
        std::vector<uint8_t> y_simd(y_bytes), uv_simd(uv_bytes);

        const int iters = (width >= 3840) ? 15 : 41;
        const auto s_unfused = measure_us(
            [&] {
                unfused_bgra_to_i420_to_nv12_scalar(src.data(), width * 4, tmp_y.data(), tmp_u.data(), tmp_v.data(),
                                                    y_unfused.data(), uv_unfused.data(), width, height);
            },
            2, iters);
        const auto s_scalar = measure_us(
            [&] {
                HWVIDEO_CHECK(rgb32_to_nv12_with_backend(SimdBackend::Scalar, PixelFormat::Bgra,
                                                         ColorMatrix::Bt709Limited, src.data(), width * 4,
                                                         y_scalar.data(), width, uv_scalar.data(), width, width,
                                                         height));
            },
            2, iters);
        const auto s_simd = measure_us(
            [&] {
                HWVIDEO_CHECK(rgb32_to_nv12(PixelFormat::Bgra, ColorMatrix::Bt709Limited, src.data(), width * 4,
                                            y_simd.data(), width, uv_simd.data(), width, width, height));
            },
            2, iters);

        HWVIDEO_CHECK(y_unfused == y_simd);
        HWVIDEO_CHECK(uv_unfused == uv_simd);
        HWVIDEO_CHECK(y_scalar == y_simd);
        HWVIDEO_CHECK(uv_scalar == uv_simd);

        const double total_io_bytes = static_cast<double>(src_bytes + y_bytes + uv_bytes);
        const double gbps_simd = total_io_bytes / (s_simd.p50_us * 1e3);
        const double speedup_vs_unfused = s_unfused.p50_us / s_simd.p50_us;
        const double speedup_vs_scalar = s_scalar.p50_us / s_simd.p50_us;

        std::cout << std::fixed << std::setprecision(1) << "BGRA->NV12 " << width << "x" << height
                  << " | unfused(2-pass): " << s_unfused.p50_us << " us (p99 " << s_unfused.p99_us << ")"
                  << " | fused-scalar: " << s_scalar.p50_us << " us"
                  << " | fused-" << simd_backend_name(active_simd_backend()) << ": " << s_simd.p50_us << " us (p99 "
                  << s_simd.p99_us << ")"
                  << " | " << gbps_simd << " GB/s (" << (100.0 * gbps_simd / roofline_gbps) << "% roofline)"
                  << " | speedup: " << std::setprecision(2) << speedup_vs_unfused << "x vs unfused, "
                  << speedup_vs_scalar << "x vs scalar\n";
        return speedup_vs_unfused;
    }

    double bench_downscale_4k_to_1080p(double roofline_gbps) {
        constexpr int kSw = 3840;
        constexpr int kSh = 2160;
        constexpr int kDw = 1920;
        constexpr int kDh = 1080;
        const size_t src_bytes = static_cast<size_t>(kSw) * kSh * 4u;
        const size_t y_bytes = static_cast<size_t>(kDw) * kDh;
        const size_t uv_bytes = y_bytes / 2u;
        std::vector<uint8_t> src(src_bytes);
        for (size_t i = 0; i < src_bytes; ++i)
            src[i] = static_cast<uint8_t>((i * 41u + 7u) & 0xFFu);

        std::vector<uint8_t> y_scalar(y_bytes), uv_scalar(uv_bytes);
        std::vector<uint8_t> y_simd(y_bytes), uv_simd(uv_bytes);

        const auto s_scalar = measure_us(
            [&] {
                HWVIDEO_CHECK(rgb32_to_nv12_downscale_2x_with_backend(
                    SimdBackend::Scalar, PixelFormat::Bgra, ColorMatrix::Bt709Limited, src.data(), kSw * 4,
                    y_scalar.data(), kDw, uv_scalar.data(), kDw, kDw, kDh));
            },
            2, 15);
        const auto s_simd = measure_us(
            [&] {
                HWVIDEO_CHECK(rgb32_to_nv12_downscale_2x(PixelFormat::Bgra, ColorMatrix::Bt709Limited, src.data(),
                                                         kSw * 4, y_simd.data(), kDw, uv_simd.data(), kDw, kDw, kDh));
            },
            2, 15);

        HWVIDEO_CHECK(y_scalar == y_simd);
        HWVIDEO_CHECK(uv_scalar == uv_simd);

        const double total_io_bytes = static_cast<double>(src_bytes + y_bytes + uv_bytes);
        const double gbps_simd = total_io_bytes / (s_simd.p50_us * 1e3);
        const double speedup = s_scalar.p50_us / s_simd.p50_us;
        std::cout << std::fixed << std::setprecision(1) << "4K->1080p Fused Downscale+NV12"
                  << " | scalar: " << s_scalar.p50_us << " us (p99 " << s_scalar.p99_us << ")"
                  << " | " << simd_backend_name(active_simd_backend()) << ": " << s_simd.p50_us << " us (p99 "
                  << s_simd.p99_us << ")"
                  << " | " << gbps_simd << " GB/s (" << (100.0 * gbps_simd / roofline_gbps) << "% roofline)"
                  << " | speedup: " << std::setprecision(2) << speedup << "x\n";
        return speedup;
    }

    double bench_i420_to_nv12(int width, int height) {
        const size_t y_bytes = static_cast<size_t>(width) * static_cast<size_t>(height);
        const size_t uv_bytes = y_bytes / 2u;
        const int uv_w = width / 2;
        std::vector<uint8_t> sy(y_bytes, 0x80), su(uv_bytes / 2u, 0x40), sv(uv_bytes / 2u, 0xC0);
        std::vector<uint8_t> dy1(y_bytes), duv1(uv_bytes), dy2(y_bytes), duv2(uv_bytes);

        const int iters = (width >= 3840) ? 21 : 51;
        const auto s_scalar = measure_us(
            [&] {
                HWVIDEO_CHECK(i420_to_nv12_with_backend(SimdBackend::Scalar, sy.data(), width, su.data(), uv_w,
                                                        sv.data(), uv_w, dy1.data(), width, duv1.data(), width, width,
                                                        height));
            },
            2, iters);
        const auto s_simd = measure_us(
            [&] {
                HWVIDEO_CHECK(i420_to_nv12(sy.data(), width, su.data(), uv_w, sv.data(), uv_w, dy2.data(), width,
                                           duv2.data(), width, width, height));
            },
            2, iters);
        HWVIDEO_CHECK(dy1 == dy2 && duv1 == duv2);
        const double speedup = s_scalar.p50_us / s_simd.p50_us;
        std::cout << std::fixed << std::setprecision(1) << "I420->NV12 " << width << "x" << height
                  << " | scalar: " << s_scalar.p50_us << " us"
                  << " | " << simd_backend_name(active_simd_backend()) << ": " << s_simd.p50_us << " us"
                  << " | speedup: " << std::setprecision(2) << speedup << "x\n";
        return speedup;
    }
} // namespace

int main(int argc, char** argv) {
    const bool gate = (argc == 2 && std::string_view(argv[1]) == "--assert-speedup");
    if (argc != 1 && !gate)
        return 2;

    std::cout << "=== hwvideo Fused SIMD Benchmark (active: " << simd_backend_name(active_simd_backend()) << ") ===\n";
    const double roof_1080p = measure_memcpy_gbps(1920u * 1080u * 4u);
    const double roof_4k = measure_memcpy_gbps(3840u * 2160u * 4u);
    std::cout << std::fixed << std::setprecision(1) << "Roofline memcpy: 1080p(8.3MB)=" << roof_1080p
              << " GB/s, 4K(33.2MB)=" << roof_4k << " GB/s\n";

    const double sp_1080p = bench_convert(1920, 1080, roof_1080p);
    const double sp_4k = bench_convert(3840, 2160, roof_4k);
    const double sp_down = bench_downscale_4k_to_1080p(roof_4k);
    (void)bench_i420_to_nv12(1920, 1080);
    (void)bench_i420_to_nv12(3840, 2160);

    if (gate && active_simd_backend() != SimdBackend::Scalar) {
        HWVIDEO_CHECK(sp_1080p >= 2.0);
        HWVIDEO_CHECK(sp_4k >= 1.5);
        HWVIDEO_CHECK(sp_down >= 2.0);
    }
    return 0;
}
