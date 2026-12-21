# Reference WebRTC Integration Sources (Non-Buildable Archive)

The core `hwvideo::hwvideo` static library has **zero WebRTC dependencies** and exposes pure C++23 interfaces (`EncoderBackend`, `ResilientEncoder`, `VideoDecoder`, `GpuFrame`, `GpuFrameReader`).

This directory preserves the original application-level WebRTC adapter sources as non-buildable extraction references (`webrtc::VideoEncoder`, `webrtc::VideoDecoder`, `webrtc::VideoEncoderFactory`, `webrtc::VideoDecoderFactory`, and zero-copy `webrtc::VideoFrameBuffer` wrappers for D3D11, CUDA, and `CVPixelBuffer`). They still reference original application headers and namespaces and are intentionally excluded from `CMakeLists.txt` until ported into a dedicated standalone WebRTC adapter package.
