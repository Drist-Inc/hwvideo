# hwvideo

Standalone, cross-platform C++23 library for hardware video encoding, hardware video decoding, zero-copy GPU frame import, and resilient driver-hang recovery — with **zero link-time dependencies** on FFmpeg, CUDA, WebRTC, or Qt.

## Features

- **Hardware video encoding (`hwvideo::EncoderBackend` + `hwvideo::ResilientEncoder`)**
  - **NVIDIA NVENC** (AV1 & H.264, Linux & Windows): runtime-loaded via `dlopen` / `LoadLibraryExA` (`libnvidia-encode.so.1` / `nvEncodeAPI64.dll`), zero-copy D3D11 & CUDA NV12 inputs, automatic dispatch-table refresh on `NV_ENC_ERR_INVALID_VERSION`.
  - **Linux VA-API** (H.264): runtime-loaded FFmpeg `h264_vaapi` with persistent DRM render-node device reuse across rate changes and Intel Xe → `iHD` fallback.
  - **Windows Media Foundation** (H.264): Direct3D 11 DXGI device manager MFT with hardware adapter selection and sequence-header injection.
  - **macOS VideoToolbox** (H.264): asynchronous hardware `VTCompressionSession` with live rate control, low-latency fallback, and `CVPixelBuffer` zero-copy input.
  - **Resilient watchdog wrapper (`ResilientEncoder`)**: executes driver operations behind bounded deadlines on a dedicated worker thread so a wedged GPU driver detaches cleanly and fails over instead of deadlocking the caller; handles rate hysteresis, `RateChange::NeedsReopen`, `device_lost` tracking, and keyframe enforcement.
- **Hardware video decoding & zero-copy GPU display (`hwvideo::VideoDecoder` + `hwvideo::GpuFrameReader`)**
  - Runtime-loaded FFmpeg hardware decoding (`D3D11VA` on Windows, `VA-API` & `NVDEC` on Linux, `VideoToolbox` on macOS).
  - Zero-copy texture import into **OpenGL / EGL DMA-BUF & CUDA-GL** (Linux), **Direct3D 11 shared fences/textures** (Windows), and **Metal `CVMetalTextureCache`** (macOS), plus pooled CPU readback (`ReadbackBuffers`).
- **Self-contained utilities**
  - Standalone Annex-B H.264 NAL scanner (`find_annex_b_nalus`, `h264_has_idr`, `h264_has_sps`, `h264_has_sps_pps`).
  - Frame geometry, NV12 even-dimension fitting, crop/scale propagation, and portable `i420_to_nv12` / `nv12_to_i420` converters.
  - Hardware adapter selection (`choose_adapter`) and cross-platform encoder discovery (`discover_encoders`, `probe_device`, `probe_auto`).
- **Formal verification**: Z3 SMT proofs (`tests/verify_hwvideo_z3.py`) verifying overflow freedom, bounds containment, modular slot search, and Annex-B parser progression invariants, paired with mandatory mutant refutations.

## Building

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

### Optional Header Paths (Runtime-Loaded Backends)

`hwvideo` never links against FFmpeg or CUDA/NVENC at build time — headers are only needed to enable compilation of the corresponding `dlopen` / `LoadLibrary` backends:

```bash
cmake -S . -B build -G Ninja \
  -DHWVIDEO_FFMPEG_HEADERS_DIR=/path/to/ffmpeg/include \
  -DHWVIDEO_NV_CODEC_HEADERS_DIR=/path/to/nv-codec-headers/include
```

If either header set is absent, `hwvideo` builds cleanly with that backend disabled at compile time.

### CMake Options

| Option | Default | Description |
| --- | --- | --- |
| `HWVIDEO_BUILD_TESTS` | `ON` | Build unit tests and register Z3 formal verification |
| `HWVIDEO_ENABLE_SANITIZERS` | `OFF` | Build with AddressSanitizer + UndefinedBehaviorSanitizer |
| `HWVIDEO_ENABLE_TSAN` | `OFF` | Build with ThreadSanitizer |
| `HWVIDEO_REQUIRE_Z3` | `OFF` | Fail configure if `python3` + `z3` are not installed |
| `HWVIDEO_FFMPEG_HEADERS_DIR` | `""` | Custom include path containing `libavcodec/avcodec.h` |
| `HWVIDEO_NV_CODEC_HEADERS_DIR` | `""` | Custom include path containing `ffnvcodec/nvEncodeAPI.h` |

## Quick Example

```cpp
#include <hwvideo/hwvideo.hpp>

int main() {
    auto encoders = hwvideo::discover_encoders([] { return hwvideo::load_nvenc_api(); }, /*h264=*/true);
    auto probed = hwvideo::probe_auto([] { return hwvideo::load_nvenc_api(); }, /*h264=*/true);
    if (!probed)
        return 0;

    hwvideo::ResilientEncoder encoder([dev = *probed] {
        return dev.backend == hwvideo::HardwareBackend::Nvenc
                   ? hwvideo::create_nvenc_backend(dev.nvenc, dev.device.ordinal, dev.d3d)
                   : hwvideo::create_platform_h264_backend(dev.selection_id);
    });

    (void) encoder.configure({
        .codec = hwvideo::VideoCodec::H264,
        .width = 1920,
        .height = 1080,
        .start_bitrate_bps = 4'000'000,
        .max_fps = 60.0,
    });
}
```

## Optional WebRTC Adapter

Reference libwebrtc adapter sources live under [`extras/webrtc/`](extras/webrtc/README.md) and are excluded from the core `hwvideo::hwvideo` target.

## License

[MIT](LICENSE)
