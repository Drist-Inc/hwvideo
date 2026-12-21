#include "hwvideo/hwvideo.hpp"
#include "test_check.hpp"

#include <atomic>
#include <iostream>
#include <string>

using namespace hwvideo;

int main() {
    // 1. Pluggable log sink
    std::atomic<int> log_count{0};
    set_log_sink([&log_count](LogLevel, std::string_view) { ++log_count; });
    HWVIDEO_LOG_INFO() << "smoke test log";
    HWVIDEO_CHECK(log_count.load() == 1);
    set_log_sink({});

    // 2. encoding_mode parsing
    HWVIDEO_CHECK(encoding_mode("auto") == VideoEncodingMode::Software);
    HWVIDEO_CHECK(encoding_mode("software") == VideoEncodingMode::Software);
    HWVIDEO_CHECK(encoding_mode("nvenc") == VideoEncodingMode::Nvenc);
    HWVIDEO_CHECK(encoding_mode("nvenc:0") == VideoEncodingMode::Nvenc);
    HWVIDEO_CHECK(encoding_mode("mf") == VideoEncodingMode::WindowsH264);
    HWVIDEO_CHECK(encoding_mode("mf:pci-1-2-3-4-0") == VideoEncodingMode::WindowsH264);
    HWVIDEO_CHECK(encoding_mode("vaapi:/dev/dri/renderD128") == VideoEncodingMode::Vaapi);
    HWVIDEO_CHECK(encoding_mode("videotoolbox:com.apple.videotoolbox.videoencoder.ave.avc") ==
                  VideoEncodingMode::VideoToolbox);
    HWVIDEO_CHECK(!encoding_mode("unknown:123").has_value());
    HWVIDEO_CHECK(!encoding_mode("").has_value());

    // 3. default_encoders & nvenc_label
    const auto defaults = default_encoders();
    HWVIDEO_CHECK(defaults.size() == 2);
    HWVIDEO_CHECK(defaults[0].id == "auto");
    HWVIDEO_CHECK(defaults[1].id == "software");

    HWVIDEO_CHECK(nvenc_label({0, {true, 4096, 4096}, {true, 4096, 4096}}) == " / NVENC (AV1, H.264)");
    HWVIDEO_CHECK(nvenc_label({0, {true, 4096, 4096}, {false, 0, 0}}) == " / NVENC (AV1)");
    HWVIDEO_CHECK(nvenc_label({0, {false, 0, 0}, {true, 4096, 4096}}) == " / NVENC (H.264)");

    // 4. discover_encoders & probe_device with unavailable loader (safe on headless hosts)
    const NvencLoader no_nvenc = []() -> std::expected<std::shared_ptr<NvencApi>, std::string> {
        return std::unexpected("no GPU in test");
    };
    const auto encoders = discover_encoders(no_nvenc, false);
    HWVIDEO_CHECK(encoders.size() >= 2);
    HWVIDEO_CHECK(!probe_device(no_nvenc, "software").has_value());
    HWVIDEO_CHECK(!probe_device(no_nvenc, "auto").has_value());
    HWVIDEO_CHECK(!probe_device(no_nvenc, "nvenc:notanumber").has_value());
    HWVIDEO_CHECK(!probe_device(no_nvenc, "nvenc:0").has_value());

    // 5. Runtime probing APIs must never crash even without hardware drivers
    (void) load_nvenc_api();
    (void) load_ffmpeg_api();
    const auto decode = hardware_decode_support(0);
    HWVIDEO_CHECK(!decode.av1 && !decode.h264);

    // 6. Null GpuFrameReader creation fails safely
#if !defined(_WIN32) && !defined(__APPLE__)
    HWVIDEO_CHECK(GpuFrameReader::create(nullptr, nullptr) == nullptr);
    HWVIDEO_CHECK(gl_render_adapter(nullptr, nullptr) == 0);
#endif

    std::cout << "test_discovery_smoke: PASS\n";
    return 0;
}
