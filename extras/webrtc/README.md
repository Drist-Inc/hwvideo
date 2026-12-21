# Optional WebRTC Adapter Layer

The core `hwvideo::hwvideo` static library has **zero WebRTC dependencies** and exposes pure C++23 interfaces (`EncoderBackend`, `ResilientEncoder`, `VideoDecoder`, `GpuFrame`, `GpuFrameReader`).

This directory preserves the reference WebRTC integration layer extracted from the original application codebase (`webrtc::VideoEncoder`, `webrtc::VideoDecoder`, `webrtc::VideoEncoderFactory`, `webrtc::VideoDecoderFactory`, and zero-copy `webrtc::VideoFrameBuffer` wrappers for D3D11, CUDA, and `CVPixelBuffer`).

To integrate `hwvideo` with a libwebrtc build, wire these adapter sources against your libwebrtc headers and `hwvideo::hwvideo`.
