#include "hwvideo/encoder.hpp"
#include "hwvideo/ffmpeg_api.hpp"
#include "hwvideo/frame_geometry.hpp"
#include "hwvideo/pixel_convert.hpp"
#include "simd/pixel_convert_internal.hpp"
#include "test_check.hpp"

#if defined(__linux__) && defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
extern "C" {
#include <libavutil/hwcontext_drm.h>
}
#endif

#include <algorithm>
#include <array>
#include <barrier>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <span>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {
    using namespace hwvideo;
    using namespace hwvideo::detail;

    void fill_pattern(std::span<uint8_t> data, uint32_t seed = 0x12345678u) {
        uint32_t state = seed;
        for (size_t i = 0; i < data.size(); ++i) {
            state = state * 1664525u + 1013904223u;
            data[i] = static_cast<uint8_t>(state >> 24);
        }
    }

    std::vector<SimdBackend> available_backends() {
        std::vector<SimdBackend> out;
        for (SimdBackend b : {SimdBackend::Scalar,
                              SimdBackend::Sse2,
                              SimdBackend::Sse41,
                              SimdBackend::Avx2,
                              SimdBackend::Avx512,
                              SimdBackend::Neon}) {
            if (simd_backend_available(b))
                out.push_back(b);
        }
        return out;
    }

    void test_cold_start_rtcd() {
        std::array<SimdBackend, 8> seen{};
        std::barrier start(8);
        std::array<std::thread, 8> workers;
        for (size_t i = 0; i < workers.size(); ++i) {
            workers[i] = std::thread([&, i] {
                start.arrive_and_wait();
                seen[i] = active_simd_backend();
            });
        }
        for (auto& w : workers)
            w.join();
        for (auto b : seen)
            HWVIDEO_CHECK(b == active_simd_backend());
        HWVIDEO_CHECK(simd_backend_available(active_simd_backend()));
        std::cout << "hwvideo active SIMD backend: " << simd_backend_name(active_simd_backend()) << "\n";
    }

    void test_neutral_gray_and_extremes() {
        // Every ColorMatrix must map R==G==B to exact U=128, V=128 across all available backends.
        constexpr int kW = 64;
        constexpr int kH = 4;
        std::vector<uint8_t> src(static_cast<size_t>(kW) * kH * 4u);
        std::vector<uint8_t> y_buf(static_cast<size_t>(kW) * kH);
        std::vector<uint8_t> uv_buf(static_cast<size_t>(kW) * (kH / 2));

        for (int gray : {0, 16, 128, 235, 255}) {
            for (size_t i = 0; i < src.size(); i += 4) {
                src[i] = static_cast<uint8_t>(gray);
                src[i + 1] = static_cast<uint8_t>(gray);
                src[i + 2] = static_cast<uint8_t>(gray);
                src[i + 3] = 255;
            }
            for (auto backend : available_backends()) {
                for (auto fmt : {PixelFormat::Bgra, PixelFormat::Rgba}) {
                    for (auto mat : {ColorMatrix::Bt601Limited, ColorMatrix::Bt709Limited, ColorMatrix::Bt601Full,
                                     ColorMatrix::Bt709Full}) {
                        HWVIDEO_CHECK(rgb32_to_nv12_with_backend(backend, fmt, mat, src.data(), kW * 4, y_buf.data(),
                                                                 kW, uv_buf.data(), kW, kW, kH));
                        for (size_t i = 0; i < uv_buf.size(); ++i)
                            HWVIDEO_CHECK(uv_buf[i] == 128);
                        if (gray == 0) {
                            const uint8_t expected_y =
                                (mat == ColorMatrix::Bt601Limited || mat == ColorMatrix::Bt709Limited) ? 16 : 0;
                            for (uint8_t yv : y_buf)
                                HWVIDEO_CHECK(yv == expected_y);
                        } else if (gray == 255) {
                            const uint8_t expected_y =
                                (mat == ColorMatrix::Bt601Limited || mat == ColorMatrix::Bt709Limited) ? 235 : 255;
                            for (uint8_t yv : y_buf)
                                HWVIDEO_CHECK(yv == expected_y);
                        }
                    }
                }
            }
        }
    }

    void test_differential_all_backends() {
        const auto backends = available_backends();
        struct Shape {
            int w;
            int h;
            int src_pad;
            int y_pad;
            int uv_pad;
        };
        const Shape shapes[] = {
            {2, 2, 0, 0, 0},
            {4, 2, 3, 1, 3},
            {6, 4, 7, 5, 1},
            {16, 16, 13, 7, 9},
            {18, 10, 5, 3, 5},
            {30, 8, 17, 11, 13},
            {32, 6, 0, 0, 0},
            {34, 6, 29, 15, 7},
            {66, 4, 3, 1, 1},
            {1366, 768, 19, 13, 11},
            {1918, 1078, 7, 5, 3},
            {1920, 1080, 0, 0, 0},
        };

        for (const auto& s : shapes) {
            const int src_stride = s.w * 4 + s.src_pad;
            const int y_stride = s.w + s.y_pad;
            const int uv_stride = s.w + s.uv_pad;
            std::vector<uint8_t> src(static_cast<size_t>(src_stride) * static_cast<size_t>(s.h) + 32u);
            fill_pattern(src, static_cast<uint32_t>(s.w * 31 + s.h * 17));

            // Use misaligned pointer offset (+1 or +3) on smaller shapes to stress unaligned load/store.
            const size_t src_off = (s.w <= 66) ? 3u : 0u;
            const uint8_t* src_ptr = src.data() + src_off;

            for (auto fmt : {PixelFormat::Bgra, PixelFormat::Rgba}) {
                for (auto mat : {ColorMatrix::Bt601Limited, ColorMatrix::Bt709Limited, ColorMatrix::Bt601Full,
                                 ColorMatrix::Bt709Full}) {
                    // Only run all 4 matrices on smaller shapes + 1366x768; BT.709/BT.601 on 1080p to stay fast.
                    if (s.w >= 1918 && (mat == ColorMatrix::Bt601Full || mat == ColorMatrix::Bt709Full))
                        continue;

                    std::vector<uint8_t> ref_y(static_cast<size_t>(y_stride) * static_cast<size_t>(s.h), 0xA5);
                    std::vector<uint8_t> ref_uv(static_cast<size_t>(uv_stride) * static_cast<size_t>(s.h / 2), 0xA5);
                    HWVIDEO_CHECK(rgb32_to_nv12_with_backend(SimdBackend::Scalar, fmt, mat, src_ptr, src_stride,
                                                             ref_y.data(), y_stride, ref_uv.data(), uv_stride, s.w,
                                                             s.h));

                    for (auto backend : backends) {
                        if (backend == SimdBackend::Scalar)
                            continue;
                        std::vector<uint8_t> y_out(ref_y.size(), 0xA5);
                        std::vector<uint8_t> uv_out(ref_uv.size(), 0xA5);
                        HWVIDEO_CHECK(rgb32_to_nv12_with_backend(backend, fmt, mat, src_ptr, src_stride, y_out.data(),
                                                                 y_stride, uv_out.data(), uv_stride, s.w, s.h));
                        HWVIDEO_CHECK(y_out == ref_y);
                        HWVIDEO_CHECK(uv_out == ref_uv);
                    }
                }
            }
        }
    }

    void test_differential_downscale_2x() {
        const auto backends = available_backends();
        struct Shape {
            int dw;
            int dh;
            int pad;
        };
        const Shape shapes[] = {
            {2, 2, 0},
            {6, 4, 7},
            {16, 16, 13},
            {18, 10, 5},
            {34, 8, 11},
            {682, 384, 9},
            {960, 540, 0},
            {1920, 1080, 0}, // 4K (3840x2160) -> 1080p!
        };

        for (const auto& s : shapes) {
            const int sw = s.dw * 2;
            const int sh = s.dh * 2;
            const int src_stride = sw * 4 + s.pad;
            const int y_stride = s.dw + s.pad;
            const int uv_stride = s.dw + s.pad;

            std::vector<uint8_t> src(static_cast<size_t>(src_stride) * static_cast<size_t>(sh));
            fill_pattern(src, static_cast<uint32_t>(s.dw * 97 + s.dh * 13));

            for (auto fmt : {PixelFormat::Bgra, PixelFormat::Rgba}) {
                for (auto mat : {ColorMatrix::Bt709Limited, ColorMatrix::Bt601Limited}) {
                    if (s.dw == 1920 && fmt == PixelFormat::Rgba && mat == ColorMatrix::Bt601Limited)
                        continue;
                    std::vector<uint8_t> ref_y(static_cast<size_t>(y_stride) * static_cast<size_t>(s.dh), 0xA5);
                    std::vector<uint8_t> ref_uv(static_cast<size_t>(uv_stride) * static_cast<size_t>(s.dh / 2), 0xA5);
                    HWVIDEO_CHECK(rgb32_to_nv12_downscale_2x_with_backend(
                        SimdBackend::Scalar, fmt, mat, src.data(), src_stride, ref_y.data(), y_stride, ref_uv.data(),
                        uv_stride, s.dw, s.dh));

                    for (auto backend : backends) {
                        if (backend == SimdBackend::Scalar)
                            continue;
                        std::vector<uint8_t> y_out(ref_y.size(), 0xA5);
                        std::vector<uint8_t> uv_out(ref_uv.size(), 0xA5);
                        HWVIDEO_CHECK(rgb32_to_nv12_downscale_2x_with_backend(
                            backend, fmt, mat, src.data(), src_stride, y_out.data(), y_stride, uv_out.data(), uv_stride,
                            s.dw, s.dh));
                        HWVIDEO_CHECK(y_out == ref_y);
                        HWVIDEO_CHECK(uv_out == ref_uv);
                    }
                }
            }
        }
    }

    void test_differential_i420_nv12() {
        const uint8_t y[]{1, 2, 0xff, 3, 4};
        const uint8_t uv[]{5, 6};
        const Nv12FrameView frame{y, uv, 3, 2, 2, 2, {}};
        std::array<uint8_t, 9> packed{};
        HWVIDEO_CHECK(nv12_copy(frame, packed.data(), 3, packed.data() + 6, 3));
        HWVIDEO_CHECK((packed == std::array<uint8_t, 9>{1, 2, 0, 3, 4, 0, 5, 6, 0}));
        HWVIDEO_CHECK(nv12_copy(frame, packed.data(), 2, packed.data() + 4, 2));
        HWVIDEO_CHECK((packed == std::array<uint8_t, 9>{1, 2, 3, 4, 5, 6, 5, 6, 0}));

        const auto backends = available_backends();
        for (int w : {2, 4, 14, 16, 18, 30, 32, 34, 62, 64, 66, 130, 1366, 1920}) {
            const int h = (w <= 130) ? 4 : 8;
            const int uv_w = w / 2;
            const int uv_h = h / 2;
            std::vector<uint8_t> sy(static_cast<size_t>(w) * h);
            std::vector<uint8_t> su(static_cast<size_t>(uv_w) * uv_h);
            std::vector<uint8_t> sv(static_cast<size_t>(uv_w) * uv_h);
            fill_pattern(sy, 11);
            fill_pattern(su, 22);
            fill_pattern(sv, 33);

            std::vector<uint8_t> ref_y(sy.size(), 0xA5);
            std::vector<uint8_t> ref_uv(static_cast<size_t>(w) * uv_h, 0xA5);
            HWVIDEO_CHECK(i420_to_nv12_with_backend(SimdBackend::Scalar, sy.data(), w, su.data(), uv_w, sv.data(), uv_w,
                                                    ref_y.data(), w, ref_uv.data(), w, w, h));

            for (auto backend : backends) {
                std::vector<uint8_t> y_out(sy.size(), 0xA5);
                std::vector<uint8_t> uv_out(ref_uv.size(), 0xA5);
                HWVIDEO_CHECK(i420_to_nv12_with_backend(backend, sy.data(), w, su.data(), uv_w, sv.data(), uv_w,
                                                        y_out.data(), w, uv_out.data(), w, w, h));
                HWVIDEO_CHECK(y_out == ref_y);
                HWVIDEO_CHECK(uv_out == ref_uv);

                std::vector<uint8_t> dy(sy.size(), 0xA5);
                std::vector<uint8_t> du(su.size(), 0xA5);
                std::vector<uint8_t> dv(sv.size(), 0xA5);
                HWVIDEO_CHECK(nv12_to_i420_with_backend(backend, y_out.data(), w, uv_out.data(), w, dy.data(), w,
                                                        du.data(), uv_w, dv.data(), uv_w, w, h));
                HWVIDEO_CHECK(dy == sy);
                HWVIDEO_CHECK(du == su);
                HWVIDEO_CHECK(dv == sv);
            }
        }
    }

    void test_bilinear_and_validation() {
        // Test arbitrary downscale: 1366x768 -> 1280x720, plus 1:1 and 2:1 delegation.
        constexpr int kSw = 1366;
        constexpr int kSh = 768;
        constexpr int kDw = 1280;
        constexpr int kDh = 720;
        std::vector<uint8_t> src(static_cast<size_t>(kSw) * kSh * 4u, 128);
        std::vector<uint8_t> y_out(static_cast<size_t>(kDw) * kDh, 0xA5);
        std::vector<uint8_t> uv_out(static_cast<size_t>(kDw) * (kDh / 2), 0xA5);
        HWVIDEO_CHECK(rgb32_to_nv12_bilinear(PixelFormat::Bgra, ColorMatrix::Bt709Limited, src.data(), kSw * 4, kSw,
                                             kSh, y_out.data(), kDw, uv_out.data(), kDw, kDw, kDh));
        // Uniform gray 128 -> exact U=128, V=128 everywhere.
        for (uint8_t v : uv_out)
            HWVIDEO_CHECK(v == 128);

        // Sharp horizontal gradient bilinear accuracy test (P1-6: 5120 -> 3440 has no accumulated drift)
        {
            constexpr int kGradSw = 5120;
            constexpr int kGradSh = 4;
            constexpr int kGradDw = 3440;
            constexpr int kGradDh = 4;
            std::vector<uint8_t> gsrc(static_cast<size_t>(kGradSw) * kGradSh * 4u);
            for (int y = 0; y < kGradSh; ++y) {
                for (int x = 0; x < kGradSw; ++x) {
                    const uint8_t val = static_cast<uint8_t>((x * 255) / (kGradSw - 1));
                    uint8_t* p = gsrc.data() + (static_cast<size_t>(y) * kGradSw + static_cast<size_t>(x)) * 4u;
                    p[0] = val;
                    p[1] = val;
                    p[2] = val;
                    p[3] = 255;
                }
            }
            std::vector<uint8_t> gy(static_cast<size_t>(kGradDw) * kGradDh);
            std::vector<uint8_t> guv(static_cast<size_t>(kGradDw) * (kGradDh / 2));
            HWVIDEO_CHECK(rgb32_to_nv12_bilinear(PixelFormat::Bgra, ColorMatrix::Bt709Full, gsrc.data(), kGradSw * 4,
                                                 kGradSw, kGradSh, gy.data(), kGradDw, guv.data(), kGradDw, kGradDw,
                                                 kGradDh));
            // Check right edge (dx = 3438) against exact floating-point position: must be within <= 1 code level!
            const double ideal_x = ((3438.5 * kGradSw) / kGradDw) - 0.5;
            const int expected_val = static_cast<int>((ideal_x * 255.0) / (kGradSw - 1) + 0.5);
            const int actual_val = gy[3438];
            HWVIDEO_CHECK(std::abs(actual_val - expected_val) <= 1);
        }

        // P1-5: BT.2020 must NOT silently map to BT.709
        HWVIDEO_CHECK(!color_matrix_from_video_color(VideoColor::Bt2020Limited).has_value());
        HWVIDEO_CHECK(!color_matrix_from_video_color(VideoColor::Bt2020Full).has_value());
        HWVIDEO_CHECK(color_matrix_from_video_color(VideoColor::Bt709Limited) == ColorMatrix::Bt709Limited);
        HWVIDEO_CHECK(!color_matrix_from_encoder_colour(EncoderColour{.matrix = 9}).has_value());
        HWVIDEO_CHECK(color_matrix_from_encoder_colour(EncoderColour{.matrix = 1}) == ColorMatrix::Bt709Limited);
        HWVIDEO_CHECK(color_matrix_from_encoder_colour(EncoderColour{.matrix = 6, .full_range = true}) ==
                      ColorMatrix::Bt601Full);

        // Invalid input guards
        HWVIDEO_CHECK(!rgb32_to_nv12(PixelFormat::Bgra, ColorMatrix::Bt709Limited, nullptr, 8, y_out.data(), 2,
                                     uv_out.data(), 2, 2, 2));
        HWVIDEO_CHECK(!rgb32_to_nv12(PixelFormat::Bgra, ColorMatrix::Bt709Limited, src.data(), 8, y_out.data(), 2,
                                     uv_out.data(), 2, 3, 2)); // odd width rejected
        HWVIDEO_CHECK(!rgb32_to_nv12(PixelFormat::Bgra, ColorMatrix::Bt709Limited, src.data(), 4, y_out.data(), 2,
                                     uv_out.data(), 2, 2, 2)); // stride too small
        HWVIDEO_CHECK(!rgb32_to_nv12_downscale_2x(PixelFormat::Bgra, ColorMatrix::Bt709Limited, src.data(), 16,
                                                  y_out.data(), 2, uv_out.data(), 2, kMaxFrameDimension, 2));

        // P0-1 + P1-2: Strict DmaBufFrameDesc object/plane/bounds validation
        DmaBufFrameDesc dmabuf{};
        dmabuf.drm_format = kDrmFormatNv12;
        dmabuf.width = 1920;
        dmabuf.height = 1080;
        dmabuf.object_count = 1;
        dmabuf.objects[0] = DmaBufObjectDesc{.fd = 3, .size = 1920u * 1080u * 3u / 2u, .modifier = kDrmFormatModLinear};
        dmabuf.plane_count = 2;
        dmabuf.planes[0] = DmaBufPlaneDesc{.object_index = 0, .offset = 0, .pitch = 1920};
        dmabuf.planes[1] = DmaBufPlaneDesc{.object_index = 0, .offset = 1920u * 1080u, .pitch = 1920};
        auto dmabuf_owner = std::make_shared<int>(1);
        const auto h_ok = NativeFrameHandle::from_dmabuf(dmabuf, dmabuf_owner);
        HWVIDEO_CHECK(h_ok.valid());
        HWVIDEO_CHECK(h_ok.kind == NativeFrameKind::DmaBuf);
        HWVIDEO_CHECK(h_ok.dmabuf.has_value());
        HWVIDEO_CHECK(h_ok.handle == nullptr); // stored by value, never a stack pointer!

        // Negative cases: null owner, fd < 0, size == 0, size > UINT32_MAX, overlapping planes, object_count != 1, bad object_index
        HWVIDEO_CHECK(!NativeFrameHandle::from_dmabuf(dmabuf, {}).valid());
        {
            auto bad = dmabuf;
            bad.objects[0].fd = -1;
            HWVIDEO_CHECK(!NativeFrameHandle::from_dmabuf(bad, dmabuf_owner).valid());
        }
        {
            auto bad = dmabuf;
            bad.objects[0].size = 1920u * 1080u; // too small for UV plane
            HWVIDEO_CHECK(!NativeFrameHandle::from_dmabuf(bad, dmabuf_owner).valid());
        }
        {
            auto bad = dmabuf;
            bad.objects[0].size = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) + 1u;
            HWVIDEO_CHECK(!NativeFrameHandle::from_dmabuf(bad, dmabuf_owner).valid());
        }
        {
            auto bad = dmabuf;
            bad.planes[1].offset = 1920u * 540u; // overlaps Y plane!
            HWVIDEO_CHECK(!NativeFrameHandle::from_dmabuf(bad, dmabuf_owner).valid());
        }
        {
            auto bad = dmabuf;
            bad.object_count = 2;
            HWVIDEO_CHECK(!NativeFrameHandle::from_dmabuf(bad, dmabuf_owner).valid());
        }
        {
            auto bad = dmabuf;
            bad.planes[1].object_index = 1;
            HWVIDEO_CHECK(!NativeFrameHandle::from_dmabuf(bad, dmabuf_owner).valid());
        }

        // P1-10: select_host_frame rejects ambiguous multi-representation FrameInput
        {
            FrameInput amb{};
            amb.width = 2;
            amb.height = 2;
            amb.nv12 = Nv12FrameView{.y = y_out.data(),
                                     .uv = uv_out.data(),
                                     .y_stride = 2,
                                     .uv_stride = 2,
                                     .width = 2,
                                     .height = 2,
                                     .keep_alive = {}};
            amb.bgra = BgraFrameView{.data = src.data(),
                                     .stride = 8,
                                     .width = 2,
                                     .height = 2,
                                     .is_rgba = false,
                                     .keep_alive = {}};
            HWVIDEO_CHECK(select_host_frame(amb) == HostFrameKind::Ambiguous);
        }
    }

    void test_multithreaded_determinism() {
        constexpr int kW = 640;
        constexpr int kH = 360;
        std::vector<uint8_t> src(static_cast<size_t>(kW) * kH * 4u);
        fill_pattern(src, 0xCAFEBABEu);
        std::vector<uint8_t> ref_y(static_cast<size_t>(kW) * kH);
        std::vector<uint8_t> ref_uv(static_cast<size_t>(kW) * (kH / 2));
        HWVIDEO_CHECK(rgb32_to_nv12(PixelFormat::Bgra, ColorMatrix::Bt709Limited, src.data(), kW * 4, ref_y.data(), kW,
                                    ref_uv.data(), kW, kW, kH));

        std::array<std::thread, 4> threads;
        for (auto& t : threads) {
            t = std::thread([&] {
                std::vector<uint8_t> y(ref_y.size());
                std::vector<uint8_t> uv(ref_uv.size());
                for (int i = 0; i < 4; ++i) {
                    HWVIDEO_CHECK(rgb32_to_nv12(PixelFormat::Bgra, ColorMatrix::Bt709Limited, src.data(), kW * 4,
                                                y.data(), kW, uv.data(), kW, kW, kH));
                    HWVIDEO_CHECK(y == ref_y);
                    HWVIDEO_CHECK(uv == ref_uv);
                }
            });
        }
        for (auto& t : threads)
            t.join();
    }

#if defined(__unix__) || defined(__APPLE__)
    void test_guard_pages() {
        const auto page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        HWVIDEO_CHECK(page >= 4096 && page <= 1024 * 1024);

        // Allocate [PROT_NONE][src0][PROT_NONE][src1][PROT_NONE][y0][PROT_NONE][y1][PROT_NONE][uv][PROT_NONE]
        const size_t total_pages = 11;
        auto* base =
            static_cast<uint8_t*>(mmap(nullptr, page * total_pages, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        HWVIDEO_CHECK(base != MAP_FAILED);

        auto* src0_page = base + page * 1;
        auto* src1_page = base + page * 3;
        auto* y0_page = base + page * 5;
        auto* y1_page = base + page * 7;
        auto* uv_page = base + page * 9;

        for (uint8_t* p : {src0_page, src1_page, y0_page, y1_page, uv_page})
            HWVIDEO_CHECK(mprotect(p, page, PROT_READ | PROT_WRITE) == 0);

        fill_pattern(std::span(src0_page, page), 0x1111u);
        fill_pattern(std::span(src1_page, page), 0x2222u);
        HWVIDEO_CHECK(mprotect(src0_page, page, PROT_READ) == 0);
        HWVIDEO_CHECK(mprotect(src1_page, page, PROT_READ) == 0);

        const auto backends = available_backends();
        const ChannelCoeffs coeffs = make_channel_coeffs(PixelFormat::Bgra, ColorMatrix::Bt709Limited);

        // Test every even width from 2 to 130 flush against trailing PROT_NONE guard page!
        for (int w = 2; w <= 130; w += 2) {
            const size_t src_bytes = static_cast<size_t>(w) * 4u;
            const size_t dst_bytes = static_cast<size_t>(w);
            const uint8_t* s0 = src0_page + page - src_bytes;
            const uint8_t* s1 = src1_page + page - src_bytes;

            std::vector<uint8_t> ref_y0(dst_bytes);
            std::vector<uint8_t> ref_y1(dst_bytes);
            std::vector<uint8_t> ref_uv(dst_bytes);
            rgb32_to_nv12_row_pair_scalar(s0, s1, ref_y0.data(), ref_y1.data(), ref_uv.data(), w, coeffs);

            for (auto backend : backends) {
                std::memset(y0_page, 0xA5, page);
                std::memset(y1_page, 0xA5, page);
                std::memset(uv_page, 0xA5, page);

                uint8_t* dy0 = y0_page + page - dst_bytes;
                uint8_t* dy1 = y1_page + page - dst_bytes;
                uint8_t* duv = uv_page + page - dst_bytes;

                ops_for_backend(backend).rgb32_to_nv12_row_pair(s0, s1, dy0, dy1, duv, w, coeffs);

                HWVIDEO_CHECK(std::memcmp(dy0, ref_y0.data(), dst_bytes) == 0);
                HWVIDEO_CHECK(std::memcmp(dy1, ref_y1.data(), dst_bytes) == 0);
                HWVIDEO_CHECK(std::memcmp(duv, ref_uv.data(), dst_bytes) == 0);

                // Leading 0xA5 canaries must remain untouched.
                for (size_t i = 0; i < page - dst_bytes; ++i) {
                    HWVIDEO_CHECK(y0_page[i] == 0xA5);
                    HWVIDEO_CHECK(y1_page[i] == 0xA5);
                    HWVIDEO_CHECK(uv_page[i] == 0xA5);
                }
            }
        }

        // Also test uv_interleave and uv_deinterleave flush against trailing PROT_NONE guard page!
        for (int uv_w = 1; uv_w <= 130; ++uv_w) {
            const size_t u_bytes = static_cast<size_t>(uv_w);
            const size_t uv_bytes = static_cast<size_t>(uv_w) * 2u;
            const uint8_t* su = src0_page + page - u_bytes;
            const uint8_t* sv = src1_page + page - u_bytes;

            std::vector<uint8_t> ref_uv(uv_bytes);
            uv_interleave_row_scalar(su, sv, ref_uv.data(), uv_w);

            for (auto backend : backends) {
                std::memset(uv_page, 0xA5, page);
                std::memset(y0_page, 0xA5, page);
                std::memset(y1_page, 0xA5, page);
                uint8_t* duv = uv_page + page - uv_bytes;
                uint8_t* du = y0_page + page - u_bytes;
                uint8_t* dv = y1_page + page - u_bytes;

                ops_for_backend(backend).uv_interleave_row(su, sv, duv, uv_w);
                HWVIDEO_CHECK(std::memcmp(duv, ref_uv.data(), uv_bytes) == 0);
                for (size_t i = 0; i < page - uv_bytes; ++i)
                    HWVIDEO_CHECK(uv_page[i] == 0xA5);

                ops_for_backend(backend).uv_deinterleave_row(duv, du, dv, uv_w);
                HWVIDEO_CHECK(std::memcmp(du, su, u_bytes) == 0);
                HWVIDEO_CHECK(std::memcmp(dv, sv, u_bytes) == 0);
                for (size_t i = 0; i < page - u_bytes; ++i) {
                    HWVIDEO_CHECK(y0_page[i] == 0xA5);
                    HWVIDEO_CHECK(y1_page[i] == 0xA5);
                }
            }
        }

        HWVIDEO_CHECK(munmap(base, page * total_pages) == 0);
    }
#endif

    void test_drm_prime_av_frame_ref() {
#if defined(__linux__) && defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG
        auto api = load_ffmpeg_api();
        if (!api)
            return;
        HWVIDEO_CHECK(api->av_buffer_create != nullptr);

        // P0-2 regression test: reference-counted AVBufferRef backing for AV_PIX_FMT_DRM_PRIME
        // allows av_frame_clone()/av_frame_ref() to succeed (0 / OK) and invokes the release
        // callback exactly once when the last AVFrame reference is unreffed.
        struct Backing {
            AVDRMFrameDescriptor drm{};
            int* freed_counter = nullptr;
        };
        int freed = 0;
        auto* backing = new Backing{};
        backing->freed_counter = &freed;
        backing->drm.nb_objects = 1;
        backing->drm.objects[0].fd = 3;
        backing->drm.objects[0].size = 64u * 64u * 3u / 2u;
        backing->drm.nb_layers = 1;
        backing->drm.layers[0].format = kDrmFormatNv12;
        backing->drm.layers[0].nb_planes = 2;
        backing->drm.layers[0].planes[0] = {0, 0, 64};
        backing->drm.layers[0].planes[1] = {0, 64 * 64, 64};

        auto free_cb = [](void* opaque, uint8_t*) {
            auto* b = static_cast<Backing*>(opaque);
            ++(*b->freed_counter);
            delete b;
        };
        AVBufferRef* ref = api->av_buffer_create(reinterpret_cast<uint8_t*>(&backing->drm),
                                                 static_cast<int>(sizeof(AVDRMFrameDescriptor)),
                                                 free_cb,
                                                 backing,
                                                 AV_BUFFER_FLAG_READONLY);
        HWVIDEO_CHECK(ref != nullptr);

        AVFrame* src = api->av_frame_alloc();
        HWVIDEO_CHECK(src != nullptr);
        src->format = AV_PIX_FMT_DRM_PRIME;
        src->width = 64;
        src->height = 64;
        src->buf[0] = ref;
        src->data[0] = ref->data;

        AVFrame* cloned = api->av_frame_clone(src);
        HWVIDEO_CHECK(cloned != nullptr);
        HWVIDEO_CHECK(freed == 0);

        api->av_frame_free(&src);
        HWVIDEO_CHECK(freed == 0); // clone still holds ref!

        api->av_frame_free(&cloned);
        HWVIDEO_CHECK(freed == 1); // freed exactly once!
#endif
    }

} // namespace

int main() {
    test_cold_start_rtcd();
    test_neutral_gray_and_extremes();
    test_differential_all_backends();
    test_differential_downscale_2x();
    test_differential_i420_nv12();
    test_bilinear_and_validation();
    test_drm_prime_av_frame_ref();
    test_multithreaded_determinism();
#if defined(__unix__) || defined(__APPLE__)
    test_guard_pages();
#endif
    std::cout << "test_pixel_convert PASSED\n";
    return 0;
}
