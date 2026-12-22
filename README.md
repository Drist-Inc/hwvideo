# hwvideo

Standalone, cross-platform C++23 library for hardware video encoding, hardware video decoding, zero-copy GPU frame import, and resilient driver-hang recovery — with **zero link-time dependencies** on FFmpeg, CUDA, WebRTC, or Qt.

## Features

- **Hardware video encoding (`hwvideo::EncoderBackend` + `hwvideo::ResilientEncoder`)**
  - **NVIDIA NVENC** (AV1 & H.264, Linux & Windows): runtime-loaded via `dlopen` / `LoadLibraryExA` (`libnvidia-encode.so.1` / `nvEncodeAPI64.dll`), zero-copy D3D11 & CUDA NV12 inputs, automatic dispatch-table refresh on `NV_ENC_ERR_INVALID_VERSION`.
  - **Linux VA-API** (H.264): runtime-loaded FFmpeg `h264_vaapi` with persistent DRM render-node device reuse across rate changes, colour metadata propagation, and Intel Xe → `iHD` fallback.
  - **Windows Media Foundation** (H.264): Direct3D 11 DXGI device manager MFT with hardware adapter fallback, colour propagation, and sequence-header injection.
  - **macOS VideoToolbox** (H.264): asynchronous hardware `VTCompressionSession` with live rate control, low-latency fallback, full/video-range selection, and `CVPixelBuffer` zero-copy input.
  - **Resilient watchdog wrappers (`ResilientEncoder`, `ResilientDecoder`, `HardwareHealth`)**: execute driver operations behind bounded deadlines on a dedicated worker thread so a wedged GPU driver detaches cleanly and fails over instead of deadlocking the caller; share unified `HardwareFault` (`Config` / `DeviceLost` / `Timeout`) circuit-breaker state across encoder and decoder sessions, handle rate hysteresis, `RateChange::NeedsReopen`, re-entrant callback safety, and keyframe enforcement.
- **Hardware video decoding & zero-copy GPU display (`hwvideo::VideoDecoder` + `hwvideo::ResilientDecoder` + `hwvideo::GpuFrameReader`)**
  - Runtime-loaded FFmpeg hardware decoding matching the compiled `LIBAVCODEC_VERSION_MAJOR` / `LIBAVUTIL_VERSION_MAJOR` ABI (`D3D11VA` on Windows, `VA-API` & `NVDEC` on Linux, `VideoToolbox` on macOS).
  - Zero-copy texture import into **OpenGL / EGL DMA-BUF & CUDA-GL** (Linux, optional headless fallback when EGL/GL headers are absent), **Direct3D 11 shared fences/textures** (Windows), and **Metal `CVMetalTextureCache`** (macOS), plus pooled CPU readback (`ReadbackBuffers`).
- **Self-contained utilities**
  - Standalone Annex-B H.264 NAL scanner (`find_annex_b_nalus`, `h264_has_idr`, `h264_has_sps`, `h264_has_sps_pps`).
  - Frame geometry, NV12 even-dimension fitting, crop/scale propagation, and portable `i420_to_nv12` / `nv12_to_i420` converters.
  - Unified cross-platform encoder discovery (`discover_encoders`, `probe_device`, `probe_auto`, `probe_auto_for`) and factory (`create_encoder_backend`).
- **Mathematical invariant checks (Z3)**: `tests/verify_hwvideo_z3.py` verifies mathematical models of the library's core arithmetic and offset bounds (crop/scale containment and 64-bit intermediate overflow freedom, NV12 even-dimension rounding, modular ring-buffer indexing, Annex-B slice progression, AVCC checked-add overflow prevention, and NV12 allocation bounds up to 16384×16384), paired with mutant refutations.

## Building & Installing

### Prerequisites

- C++23 compiler (GCC 14+, Clang 18+, or MSVC 19.38+) and CMake 3.24+
- Optional runtime-loaded SDK headers (zero link-time dependency):
  - FFmpeg headers (`libavcodec/avcodec.h`, `libavutil/avutil.h`) for VA-API / FFmpeg hardware decode
  - `nv-codec-headers` (`ffnvcodec/nvEncodeAPI.h`) for NVENC / CUDA
- Linux zero-copy GL reader: `<EGL/egl.h>` and `<GL/gl.h>` (automatically falls back to a headless stub if absent)

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
cmake --install build --prefix /usr/local
```

Downstream CMake consumers can link via:

```cmake
find_package(hwvideo CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE hwvideo::hwvideo)
```

### CMake Options

| Option | Default | Description |
| --- | --- | --- |
| `HWVIDEO_BUILD_TESTS` | `ON` | Build unit tests and register Z3 formal checks |
| `HWVIDEO_INSTALL` | `ON` | Generate CMake install and `find_package(hwvideo)` config rules |
| `HWVIDEO_ENABLE_FFMPEG` | `ON` | Enable runtime-loaded FFmpeg backends when headers are available |
| `HWVIDEO_ENABLE_NVENC` | `ON` | Enable runtime-loaded NVENC/CUDA backends when headers are available |
| `HWVIDEO_ENABLE_RTTI` | `ON` | Build with C++ RTTI (`OFF` compiles cleanly with `-fno-rtti` / `/GR-`) |
| `HWVIDEO_ENABLE_SANITIZERS` | `OFF` | Build with AddressSanitizer + UndefinedBehaviorSanitizer |
| `HWVIDEO_ENABLE_TSAN` | `OFF` | Build with ThreadSanitizer (mutually exclusive with ASan/UBSan) |
| `HWVIDEO_REQUIRE_Z3` | `OFF` | Fail configure if `python3` + `z3` are unavailable (requires `HWVIDEO_BUILD_TESTS=ON`) |
| `HWVIDEO_FFMPEG_HEADERS_DIR` | `""` | Custom include path containing `libavcodec/avcodec.h` |
| `HWVIDEO_NV_CODEC_HEADERS_DIR` | `""` | Custom include path containing `ffnvcodec/nvEncodeAPI.h` |

## Quick Example

```cpp
#include <hwvideo/hwvideo.hpp>

int main() {
    auto probed = hwvideo::probe_auto_for([] { return hwvideo::load_nvenc_api(); }, hwvideo::VideoCodec::H264);
    if (!probed)
        return 0;

    hwvideo::ResilientEncoder encoder([dev = *probed]() -> std::shared_ptr<hwvideo::EncoderBackend> {
        auto backend = hwvideo::create_encoder_backend(dev);
        return backend ? *backend : nullptr;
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

## Writing NVENC input on Linux

With `HWVIDEO_HAS_NVENC_HOST_ENCODER`, `create_nvenc_host_encoder(api, ordinal)`
returns a synchronous NVENC backend. Open it with `native = false` and call
`encode_nv12(source, write, timestamp, force_key)` to convert a CPU image
directly into the encoder's input buffer. The nonthrowing writer receives
the source, Y and UV pointers, their byte pitch, width and height. Fill
`width` bytes in each of `height` Y rows and `height / 2` interleaved UV
rows. The pointers expire when the writer returns. Return false to cancel
the frame. The host writer requests the P1 ultra-low-latency preset for AV1.
If the driver rejects this preset, the encoder retries its regular P3 and P4
choices. At 1920×1080 and above, the AV1 writer requests a 4×2 tile grid
for parallel decoding and uses two encoder engines when available. It
retries with the default layout if the driver rejects these settings.
Existing I420 and CUDA factories keep their preset order and frame layout.

## NVDEC on hybrid Linux systems

When the NVIDIA GPU has no DRM render node, use
`hwvideo::create_nvdec_frames(api, ordinal)` with a zero-based CUDA device
ordinal. Pass the result to `create_ffmpeg_decoder`. A missing driver,
unsupported build or invalid ordinal returns a null frame provider.
Decoder configuration and the first packet still determine codec support.
The header defines `HWVIDEO_HAS_NVDEC_ORDINAL` when this API is declared.
Existing callers can continue selecting a DRM device with `create_decode_frames`.

For synchronous CPU conversion, Linux clients can opt in to
`hwvideo::NvdecHostReader::read_nv12(view, destination, consume)`.
Keep one reader per decoder and serialize calls. Each callback receives
the destination, tightly packed Y and UV pointers, the frame width, the
first luma row and the number of luma rows. Both planes expire on return.
Do not reenter the reader or change the current CUDA context in a callback.

The reader overlaps transfer and conversion using two page-locked strips
(1,382,400 bytes in total at 2560 pixels wide). Check
`HWVIDEO_HAS_NVDEC_HOST_READER` for the API. A false result can indicate
a rejected strip, an unsupported frame, a driver failure or a build without
NVENC or RTTI. Discard partial output and retry the whole frame with
`hwvideo::read_back(view)`. Ordinary readback retains its allocation policy.

## Reference WebRTC Adapter

Original WebRTC adapter extraction references are kept under [`extras/webrtc/`](extras/webrtc/README.md) and are excluded from the core `hwvideo::hwvideo` build.

## License

[MIT](LICENSE)
