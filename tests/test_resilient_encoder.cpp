#include "hwvideo/decoder.hpp"
#include "hwvideo/resilient_encoder.hpp"
#include "test_check.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <unistd.h>
#endif

using namespace hwvideo;

namespace {

    struct FakeI420Storage {
        std::vector<uint8_t> y, u, v;
        FakeI420Storage(int w, int h)
            : y(static_cast<size_t>(w * h), 0x10)
            , u(static_cast<size_t>((w / 2) * (h / 2)), 0x80)
            , v(static_cast<size_t>((w / 2) * (h / 2)), 0x80) {}
    };

    FrameInput make_fake_i420(int w, int h) {
        auto storage = std::make_shared<FakeI420Storage>(w, h);
        FrameInput input{};
        input.width = w;
        input.height = h;
        input.i420 = I420FrameView{
            .y = storage->y.data(),
            .u = storage->u.data(),
            .v = storage->v.data(),
            .y_stride = w,
            .u_stride = w / 2,
            .v_stride = w / 2,
            .width = w,
            .height = h,
            .keep_alive = storage,
        };
        return input;
    }

    class MockBackend final : public EncoderBackend {
    public:
        std::atomic<int> opens{0};
        std::atomic<int> closes{0};
        std::atomic<int> encodes{0};
        std::atomic<int> rate_calls{0};
        std::atomic<bool> require_reopen_on_rate{false};
        std::atomic<bool> fail_next_encode{false};
        std::atomic<bool> fail_device_lost{false};
        std::atomic<bool> hang_encode{false};
        std::atomic<bool> ignore_force_key{false};

        std::mutex hang_mutex;
        std::condition_variable hang_cv;
        bool release_hang = false;
        bool hang_done = false;
        std::atomic<uint8_t> last_y_byte{0};
        std::function<void(const FrameInput&)> inspect;

        bool native_input(const FrameInput& frame) const override {
            return frame.native.valid() && frame.native.kind == NativeFrameKind::DmaBuf;
        }
        bool deliver_later(EncodedOutput) override { return false; }

        std::expected<void, EncoderFault> open(const EncoderSettings&) override {
            ++opens;
            return {};
        }

        std::expected<EncodedPacket, EncoderFault>
        encode(const FrameInput& frame, uint32_t, bool force_key) override {
            ++encodes;
            if (inspect)
                inspect(frame);
            if (hang_encode.load()) {
                std::unique_lock lock(hang_mutex);
                hang_cv.wait_for(lock, std::chrono::seconds(2), [this] { return release_hang; });
                // Read frame planes / dmabuf descriptor AFTER caller has already timed out and left scope:
                // catches stack/buffer UAF under ASan if FrameInput or keep_alive was not retained.
                if (frame.i420 && frame.i420->y)
                    last_y_byte.store(frame.i420->y[0], std::memory_order_relaxed);
                else if (frame.nv12 && frame.nv12->y)
                    last_y_byte.store(frame.nv12->y[0], std::memory_order_relaxed);
                else if (frame.bgra && frame.bgra->data)
                    last_y_byte.store(frame.bgra->data[0], std::memory_order_relaxed);
                else if (frame.native.dmabuf) {
                    const int fd = frame.native.dmabuf->objects[0].fd;
#if defined(__unix__) || defined(__APPLE__)
                    const bool fd_open = (::fcntl(fd, F_GETFD) != -1);
                    last_y_byte.store(fd_open ? 0x77 : 0x00, std::memory_order_relaxed);
#else
                    last_y_byte.store(static_cast<uint8_t>(fd), std::memory_order_relaxed);
#endif
                }
                hang_done = true;
                hang_cv.notify_all();
                return std::unexpected(EncoderFault{"hung", false});
            }
            if (fail_next_encode.exchange(false))
                return std::unexpected(EncoderFault{"driver fault", fail_device_lost.load()});

            const bool key = force_key && !ignore_force_key.load();
            return EncodedPacket{{0x00, 0x00, 0x00, 0x01, key ? uint8_t{0x65} : uint8_t{0x41}}, key};
        }

        std::expected<RateChange, EncoderFault> set_rates(uint32_t, double) override {
            ++rate_calls;
            return require_reopen_on_rate.load() ? RateChange::NeedsReopen : RateChange::Applied;
        }

        void close() override { ++closes; }
        std::string name() const override { return "MockHW"; }
        bool trusted_rate_control() const override { return true; }
    };

    // Genuine asynchronous backend that buffers submitted frames and delivers them
    // out-of-band on an independent delivery thread.
    class RealAsyncBackend final : public EncoderBackend {
    public:
        std::function<void()> on_rate_failure;
        std::function<void()> on_resize;
        std::atomic<int> opens{0};
        std::atomic<int> encodes{0};
        std::atomic<int> closes{0};
        std::atomic<int> releases{0};

        struct Queued {
            uint32_t timestamp;
            bool force_key;
        };

        bool native_input(const FrameInput& frame) const override {
            if (frame.width == 128 && on_resize)
                on_resize();
            return false;
        }

        bool deliver_later(EncodedOutput output) override {
            std::scoped_lock lock(mutex_);
            output_ = std::move(output);
            return true;
        }

        std::expected<void, EncoderFault> open(const EncoderSettings&) override {
            ++opens;
            return {};
        }

        std::expected<EncodedPacket, EncoderFault>
        encode(const FrameInput&, uint32_t timestamp, bool force_key) override {
            std::scoped_lock lock(mutex_);
            ++encodes;
            submitted_.push_back({timestamp, force_key});
            return EncodedPacket{{}, false};
        }

        std::expected<RateChange, EncoderFault> set_rates(uint32_t, double) override {
            if (on_rate_failure) {
                on_rate_failure();
                return std::unexpected(EncoderFault::device("rate change failed"));
            }
            return RateChange::Applied;
        }
        void close() override {
            std::scoped_lock lock(mutex_);
            ++closes;
            submitted_.clear();
        }
        void release_resources() override {
            ++releases;
            close();
        }
        std::string name() const override { return "RealAsyncMock"; }
        bool trusted_rate_control() const override { return true; }

        void complete_on_thread(uint32_t timestamp, std::expected<EncodedPacket, EncoderFault> pkt) {
            EncodedOutput cb;
            {
                std::scoped_lock lock(mutex_);
                cb = output_;
            }
            std::thread([cb = std::move(cb), timestamp, pkt = std::move(pkt)]() mutable {
                if (cb)
                    cb(timestamp, std::move(pkt));
            }).join();
        }

    private:
        std::mutex mutex_;
        EncodedOutput output_;
        std::deque<Queued> submitted_;
    };

} // namespace

int main() {
    // 1. Null factory must never crash (graceful Failed state)
    {
        ResilientEncoder enc([]() -> std::shared_ptr<EncoderBackend> { return nullptr; });
        HWVIDEO_CHECK(enc.failed());
        HWVIDEO_CHECK(!enc.configure({.codec = VideoCodec::H264, .width = 64, .height = 64, .start_bitrate_bps = 1'000'000})
                           .has_value());
        const auto frame = make_fake_i420(64, 64);
        HWVIDEO_CHECK(enc.encode(frame, 1, false) == EncodeStatus::FallbackSoftware);
    }

    // 2. Synchronous encode, keyframe enforcement, hysteresis, NeedsReopen, pause/resume, re-entrant callback
    {
        auto backend = std::make_shared<MockBackend>();
        ResilientEncoder enc([backend] { return backend; });

        std::vector<EncodedResult> delivered;
        bool reentered = false;
        enc.set_callbacks([&](EncodedResult&& res) {
            delivered.push_back(std::move(res));
            // Re-entrancy check: calling set_rates() and name() inside on_packet must NOT deadlock!
            if (!reentered) {
                reentered = true;
                (void) enc.name();
                enc.set_rates(2'050'000, 30.1);
            }
        });

        HWVIDEO_CHECK(enc.configure({
            .codec = VideoCodec::H264,
            .width = 64,
            .height = 64,
            .start_bitrate_bps = 2'000'000,
            .max_bitrate_bps = 4'000'000,
            .max_fps = 30.0,
        }).has_value());

        const auto frame64 = make_fake_i420(64, 64);
        HWVIDEO_CHECK(enc.encode(frame64, 1000, false) == EncodeStatus::Ok);
        HWVIDEO_CHECK(reentered);
        HWVIDEO_CHECK(backend->opens == 1);
        HWVIDEO_CHECK(delivered.size() == 1);
        HWVIDEO_CHECK(delivered[0].packet.key);

        // Mismatched i420 view dimensions rejected before touching backend
        FrameInput bad = frame64;
        bad.i420->width = 32;
        HWVIDEO_CHECK(enc.encode(bad, 1500, false) == EncodeStatus::InvalidInput);

        // Second frame is delta
        HWVIDEO_CHECK(enc.encode(frame64, 2000, false) == EncodeStatus::Ok);
        HWVIDEO_CHECK(delivered.size() == 2 && !delivered[1].packet.key);

        // Rate change within 5% hysteresis -> ignored
        enc.set_rates(2'050'000, 30.2);
        HWVIDEO_CHECK(backend->rate_calls == 0);

        // Significant rate change -> Applied
        enc.set_rates(3'000'000, 30.0);
        HWVIDEO_CHECK(backend->rate_calls == 1);
        HWVIDEO_CHECK(backend->opens == 1);

        // RateChange::NeedsReopen -> closes & reopens on next frame with forced keyframe
        backend->require_reopen_on_rate = true;
        enc.set_rates(1'000'000, 24.0);
        HWVIDEO_CHECK(backend->rate_calls == 2);
        HWVIDEO_CHECK(enc.encode(frame64, 3000, false) == EncodeStatus::Ok);
        HWVIDEO_CHECK(backend->opens == 2);
        HWVIDEO_CHECK(delivered.back().packet.key);

        // Resolution change triggers reopen
        const auto frame128 = make_fake_i420(128, 128);
        HWVIDEO_CHECK(enc.encode(frame128, 4000, false) == EncodeStatus::Ok);
        HWVIDEO_CHECK(backend->opens == 3);
        HWVIDEO_CHECK(delivered.back().width == 128 && delivered.back().height == 128);

        // Pause (bitrate = 0) and resume
        enc.set_rates(0, 30.0);
        HWVIDEO_CHECK(enc.encode(frame128, 5000, false) == EncodeStatus::Paused);
        enc.set_rates(1'500'000, 30.0);
        HWVIDEO_CHECK(enc.encode(frame128, 6000, false) == EncodeStatus::Ok);
        HWVIDEO_CHECK(backend->opens == 4);
    }

    // Padded borrowed planes are packed and recycled only after the backend drops its reference.
    {
        auto backend = std::make_shared<MockBackend>();
        ResilientEncoder enc([backend] { return backend; });
        HWVIDEO_CHECK(enc.configure({.width = 4, .height = 2, .start_bitrate_bps = 100'000}));
        std::array<uint8_t, 10> y{1, 2, 3, 4, 0, 0, 5, 6, 7, 8};
        std::array<uint8_t, 4> uv{9, 10, 11, 12};
        FrameInput frame{};
        frame.width = 4;
        frame.height = 2;
        frame.nv12 = Nv12FrameView{y.data(), uv.data(), 6, 4, 4, 2, {}};
        Nv12FrameView held;
        const uint8_t* second = nullptr;
        backend->inspect = [&](const FrameInput& input) {
            const auto& v = *input.nv12;
            HWVIDEO_CHECK(v.keep_alive && v.y != y.data() && v.y_stride == 4 && v.uv_stride == 4);
            HWVIDEO_CHECK(v.y[0] == y[0] && v.y[4] == 5 && v.y[7] == 8 && v.uv[3] == 12);
            if (!held.keep_alive)
                held = v;
            else if (!second)
                second = v.y;
            else
                HWVIDEO_CHECK(v.y == second);
        };
        HWVIDEO_CHECK(enc.encode(frame, 1) == EncodeStatus::Ok);
        y[0] = 42;
        HWVIDEO_CHECK(enc.encode(frame, 2) == EncodeStatus::Ok);
        HWVIDEO_CHECK(enc.encode(frame, 3) == EncodeStatus::Ok);
        HWVIDEO_CHECK(held.y != second && held.y[0] == 1);
        frame.nv12 = held;
        frame.nv12->uv_stride = 3;
        frame.colour.full_range = true;
        HWVIDEO_CHECK(enc.encode(frame, 4) == EncodeStatus::InvalidInput);
        HWVIDEO_CHECK(backend->opens == 1 && backend->encodes == 3);
        enc.health()->mark_broken("other session timed out", FaultKind::Timeout);
        HWVIDEO_CHECK(enc.encode(frame, 5) == EncodeStatus::FallbackSoftware);
        HWVIDEO_CHECK(backend->closes == 1 && !enc.health()->device_lost());
        enc.release();
        HWVIDEO_CHECK(held.y[0] == 1);
    }

    // 3. Ordinary config fault does NOT poison shared HardwareHealth; device_lost DOES
    {
        auto backend = std::make_shared<MockBackend>();
        auto health = std::make_shared<HardwareHealth>();
        {
            ResilientEncoder enc([backend] { return backend; }, health);
            HWVIDEO_CHECK(
                enc.configure({.codec = VideoCodec::H264, .width = 64, .height = 64, .start_bitrate_bps = 1'000'000})
                    .has_value());
            const auto frame = make_fake_i420(64, 64);
            backend->fail_next_encode = true;
            backend->fail_device_lost = false;
            HWVIDEO_CHECK(enc.encode(frame, 100, false) == EncodeStatus::FallbackSoftware);
            HWVIDEO_CHECK(enc.failed());
            HWVIDEO_CHECK(!health->broken());
            HWVIDEO_CHECK(!health->device_lost());
        }
        {
            ResilientEncoder enc([backend] { return backend; }, health);
            HWVIDEO_CHECK(
                enc.configure({.codec = VideoCodec::H264, .width = 64, .height = 64, .start_bitrate_bps = 1'000'000})
                    .has_value());
            const auto frame = make_fake_i420(64, 64);
            backend->fail_next_encode = true;
            backend->fail_device_lost = true;
            HWVIDEO_CHECK(enc.encode(frame, 100, false) == EncodeStatus::FallbackSoftware);
            HWVIDEO_CHECK(enc.failed());
            HWVIDEO_CHECK(health->broken());
            HWVIDEO_CHECK(health->device_lost());
            HWVIDEO_CHECK(enc.encode(frame, 200, false) == EncodeStatus::FallbackSoftware);
        }
    }

    // 4. Driver hang timeout detection + stack FrameInput & keep_alive lifetime safety under ASan/TSan
    {
        auto backend = std::make_shared<MockBackend>();
        backend->hang_encode = true;
        auto health = std::make_shared<HardwareHealth>();
        ResilientEncoder enc([backend] { return backend; }, health);
        HWVIDEO_CHECK(enc.configure({
            .codec = VideoCodec::H264,
            .width = 64,
            .height = 64,
            .start_bitrate_bps = 1'000'000,
            .max_fps = 30.0,
            .init_deadline = std::chrono::milliseconds(200),
            .frame_deadline = std::chrono::milliseconds(50),
        }).has_value());

        const auto start = std::chrono::steady_clock::now();
        {
            // FrameInput lives in an inner scope and is destroyed immediately after timeout.
            const auto scoped_frame = make_fake_i420(64, 64);
            HWVIDEO_CHECK(enc.encode(scoped_frame, 100, false) == EncodeStatus::FallbackSoftware);
        }
        const auto elapsed = std::chrono::steady_clock::now() - start;
        HWVIDEO_CHECK(elapsed < std::chrono::milliseconds(800));
        HWVIDEO_CHECK(health->broken());

        // Now release the hung worker AFTER scoped_frame has been destroyed.
        // Because ResilientEncoder captures FrameInput by value (retaining keep_alive), ASan sees 0 UAF.
        {
            std::unique_lock lock(backend->hang_mutex);
            backend->release_hang = true;
            backend->hang_cv.notify_all();
            HWVIDEO_CHECK(backend->hang_cv.wait_for(lock, std::chrono::seconds(2), [&] { return backend->hang_done; }));
        }
        HWVIDEO_CHECK(backend->last_y_byte.load() == 0x10);
    }

    // 4b. P0-3: Timeout-detach lifetime safety for unowned NV12, BGRA, and stack DmaBufFrameDesc
    {
        auto test_unowned_timeout = [](int mode) {
            auto backend = std::make_shared<MockBackend>();
            backend->hang_encode = true;
            auto health = std::make_shared<HardwareHealth>();
            ResilientEncoder enc([backend] { return backend; }, health);
            HWVIDEO_CHECK(enc.configure({
                .codec = VideoCodec::H264,
                .width = 64,
                .height = 64,
                .start_bitrate_bps = 1'000'000,
                .max_fps = 30.0,
                .init_deadline = std::chrono::milliseconds(200),
                .frame_deadline = std::chrono::milliseconds(40),
            }).has_value());

            {
                // Backing vectors & DmaBufFrameDesc live ONLY in this inner scope (destroyed on timeout!).
                std::vector<uint8_t> y_plane(64u * 64u, 0x22);
                std::vector<uint8_t> uv_plane(64u * 32u, 0x80);
                std::vector<uint8_t> bgra_plane(64u * 64u * 4u, 0x44);
                FrameInput scoped{};
                scoped.width = 64;
                scoped.height = 64;
                if (mode == 0) {
                    scoped.nv12 = Nv12FrameView{.y = y_plane.data(),
                                                .uv = uv_plane.data(),
                                                .y_stride = 64,
                                                .uv_stride = 64,
                                                .width = 64,
                                                .height = 64,
                                                .keep_alive = {}};
                } else if (mode == 1) {
                    scoped.bgra = BgraFrameView{.data = bgra_plane.data(),
                                                .stride = 64 * 4,
                                                .width = 64,
                                                .height = 64,
                                                .is_rgba = false,
                                                .keep_alive = {}};
                } else {
                    DmaBufFrameDesc stack_desc{};
                    stack_desc.drm_format = kDrmFormatNv12;
                    stack_desc.width = 64;
                    stack_desc.height = 64;
                    stack_desc.object_count = 1;
                    stack_desc.plane_count = 2;
                    stack_desc.planes[0] = DmaBufPlaneDesc{.object_index = 0, .offset = 0, .pitch = 64};
                    stack_desc.planes[1] = DmaBufPlaneDesc{.object_index = 0, .offset = 64u * 64u, .pitch = 64};
#if defined(__unix__) || defined(__APPLE__)
                    int fds[2]{-1, -1};
                    HWVIDEO_CHECK(::pipe(fds) == 0);
                    ::close(fds[1]);
                    struct FdGuard {
                        int fd;
                        explicit FdGuard(int f)
                            : fd(f) {}
                        FdGuard(const FdGuard&) = delete;
                        FdGuard& operator=(const FdGuard&) = delete;
                        ~FdGuard() {
                            if (fd >= 0)
                                ::close(fd);
                        }
                    };
                    auto fd_owner = std::make_shared<FdGuard>(fds[0]);
                    stack_desc.objects[0] =
                        DmaBufObjectDesc{.fd = fds[0], .size = 64u * 64u * 3u / 2u, .modifier = 0};
                    scoped.native = NativeFrameHandle::from_dmabuf(stack_desc, fd_owner);
#else
                    auto fd_owner = std::make_shared<int>(7);
                    stack_desc.objects[0] = DmaBufObjectDesc{.fd = 7, .size = 64u * 64u * 3u / 2u, .modifier = 0};
                    scoped.native = NativeFrameHandle::from_dmabuf(stack_desc, fd_owner);
#endif
                }
                HWVIDEO_CHECK(enc.encode(scoped, 100, false) == EncodeStatus::FallbackSoftware);
            }
            {
                std::unique_lock lock(backend->hang_mutex);
                backend->release_hang = true;
                backend->hang_cv.notify_all();
                HWVIDEO_CHECK(
                    backend->hang_cv.wait_for(lock, std::chrono::seconds(2), [&] { return backend->hang_done; }));
            }
#if defined(__unix__) || defined(__APPLE__)
            const uint8_t expected_byte = (mode == 0) ? 0x22 : (mode == 1 ? 0x44 : 0x77);
#else
            const uint8_t expected_byte = (mode == 0) ? 0x22 : (mode == 1 ? 0x44 : 7);
#endif
            HWVIDEO_CHECK(backend->last_y_byte.load() == expected_byte);
        };
        test_unowned_timeout(0);
        test_unowned_timeout(1);
        test_unowned_timeout(2);

        // Regression test (P0): negative BGRA stride with empty keep_alive must be rejected as InvalidInput!
        {
            auto backend = std::make_shared<MockBackend>();
            ResilientEncoder enc([backend] { return backend; });
            HWVIDEO_CHECK(enc.configure({
                .codec = VideoCodec::H264,
                .width = 64,
                .height = 64,
                .start_bitrate_bps = 1'000'000,
                .max_fps = 30.0,
            }).has_value());
            std::vector<uint8_t> bgra_plane(64u * 64u * 4u, 0x44);
            FrameInput bad{};
            bad.width = 64;
            bad.height = 64;
            bad.bgra = BgraFrameView{.data = bgra_plane.data(),
                                     .stride = -256,
                                     .width = 64,
                                     .height = 64,
                                     .is_rgba = false,
                                     .keep_alive = {}};
            HWVIDEO_CHECK(enc.encode(bad, 100, false) == EncodeStatus::InvalidInput);
        }
    }

    // 5. Genuine out-of-band asynchronous delivery (ordering, drops, keyframe fault)
    {
        auto backend = std::make_shared<RealAsyncBackend>();
        ResilientEncoder enc([backend] { return backend; });
        std::mutex out_mutex;
        std::vector<uint32_t> delivered_ts;
        std::vector<uint32_t> dropped_ts;
        enc.set_callbacks(
            [&](EncodedResult&& res) {
                std::scoped_lock lock(out_mutex);
                delivered_ts.push_back(res.timestamp);
            },
            [&](uint32_t ts) {
                std::scoped_lock lock(out_mutex);
                dropped_ts.push_back(ts);
            });
        HWVIDEO_CHECK(
            enc.configure({.codec = VideoCodec::H264, .width = 64, .height = 64, .start_bitrate_bps = 1'000'000})
                .has_value());

        const auto frame = make_fake_i420(64, 64);
        HWVIDEO_CHECK(enc.encode(frame, 100, false) == EncodeStatus::QueuedAsync); // first frame (key)
        HWVIDEO_CHECK(enc.encode(frame, 200, false) == EncodeStatus::QueuedAsync); // will be skipped -> dropped
        HWVIDEO_CHECK(enc.encode(frame, 300, false) == EncodeStatus::QueuedAsync);

        // Deliver frame 100 as keyframe from another thread
        backend->complete_on_thread(100, EncodedPacket{{0x00, 0x00, 0x00, 0x01, 0x65}, true});
        // Deliver frame 300 directly -> frame 200 must be reported dropped, frame 300 delivered
        backend->complete_on_thread(300, EncodedPacket{{0x00, 0x00, 0x00, 0x01, 0x41}, false});

        {
            std::scoped_lock lock(out_mutex);
            HWVIDEO_CHECK((delivered_ts == std::vector<uint32_t>{100, 300}));
            HWVIDEO_CHECK((dropped_ts == std::vector<uint32_t>{200}));
        }

        // Request a keyframe (400) and deliver a non-keyframe -> next encode must fail over
        HWVIDEO_CHECK(enc.encode(frame, 400, true) == EncodeStatus::QueuedAsync);
        backend->complete_on_thread(400, EncodedPacket{{0x00, 0x00, 0x00, 0x01, 0x41}, false});
        HWVIDEO_CHECK(enc.encode(frame, 500, false) == EncodeStatus::FallbackSoftware);
        HWVIDEO_CHECK(enc.failed());
    }

    // The failed rate change owns the API lock before it lets the active callback re-enter.
    {
        auto backend = std::make_shared<RealAsyncBackend>();
        ResilientEncoder enc([backend] { return backend; });
        std::promise<void> entered, failing, finished;
        auto ready = entered.get_future();
        auto reenter = failing.get_future();
        auto done = finished.get_future();
        backend->on_rate_failure = [&] { failing.set_value(); };
        enc.set_callbacks([&](EncodedResult&&) {
            entered.set_value();
            reenter.wait();
            HWVIDEO_CHECK(enc.name() == "RealAsyncMock");
            enc.set_rates(500'000, 30);
            enc.release();
            finished.set_value();
        });
        HWVIDEO_CHECK(enc.configure({.width = 64, .height = 64, .start_bitrate_bps = 1'000'000}));
        HWVIDEO_CHECK(enc.encode(make_fake_i420(64, 64), 100) == EncodeStatus::QueuedAsync);
        std::thread delivery([&] { backend->complete_on_thread(100, EncodedPacket{{1}, true}); });
        HWVIDEO_CHECK(ready.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
        std::thread teardown([&] { enc.set_rates(2'000'000, 30); });
        HWVIDEO_CHECK(done.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
        delivery.join();
        teardown.join();
        HWVIDEO_CHECK(enc.failed() && backend->closes == 1 && !enc.health()->resources().pending_cleanup);
    }

    // Signal from native_input while the resize owns the API lock, forcing release into the drain.
    {
        auto backend = std::make_shared<RealAsyncBackend>();
        ResilientEncoder enc([backend] { return backend; });
        std::promise<void> entered, resizing;
        auto ready = entered.get_future();
        auto resize = resizing.get_future();
        backend->on_resize = [&] { resizing.set_value(); };
        enc.set_callbacks([&](EncodedResult&&) {
            entered.set_value();
            resize.wait();
            enc.release();
        });
        HWVIDEO_CHECK(enc.configure({.width = 64, .height = 64, .start_bitrate_bps = 1'000'000}));
        HWVIDEO_CHECK(enc.encode(make_fake_i420(64, 64), 100) == EncodeStatus::QueuedAsync);
        std::thread delivery([&] { backend->complete_on_thread(100, EncodedPacket{{1}, true}); });
        HWVIDEO_CHECK(ready.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
        const auto status = enc.encode(make_fake_i420(128, 128), 200);
        delivery.join();
        HWVIDEO_CHECK(status == EncodeStatus::InvalidInput);
        HWVIDEO_CHECK(enc.encode(make_fake_i420(64, 64), 300) == EncodeStatus::InvalidInput);
        HWVIDEO_CHECK(backend->opens == 1 && backend->encodes == 1);
        HWVIDEO_CHECK(backend->closes == 1 && backend->releases == 1);
        HWVIDEO_CHECK(enc.configure({.width = 64, .height = 64, .start_bitrate_bps = 1'000'000}));
        HWVIDEO_CHECK(enc.encode(make_fake_i420(64, 64), 400) == EncodeStatus::QueuedAsync);
    }

    // Retiring either callback may destroy its last owner, which can re-enter the encoder.
    for (bool async : {false, true}) {
        ResilientEncoder enc([async]() -> std::shared_ptr<EncoderBackend> {
            if (async)
                return std::make_shared<RealAsyncBackend>();
            return std::make_shared<MockBackend>();
        });
        struct Owner {
            ResilientEncoder& enc;
            int& destroyed;
            ~Owner() {
                HWVIDEO_CHECK(!enc.name().empty());
                enc.release();
                ++destroyed;
            }
        };
        int destroyed = 0;
        enc.set_callbacks([owner = std::make_shared<Owner>(enc, destroyed)](EncodedResult&&) {},
                          [owner = std::make_shared<Owner>(enc, destroyed)](uint32_t) {});
        auto replaced = std::async(std::launch::async, [&] { enc.set_callbacks({}); });
        HWVIDEO_CHECK(replaced.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
        replaced.get();
        HWVIDEO_CHECK(destroyed == 2);
    }

    // 6. Concurrent encode + set_rates (ThreadSanitizer verification)
    {
        auto backend = std::make_shared<MockBackend>();
        ResilientEncoder enc([backend] { return backend; });
        std::atomic<int> count{0};
        enc.set_callbacks([&count](EncodedResult&&) { ++count; });
        HWVIDEO_CHECK(
            enc.configure({.codec = VideoCodec::H264, .width = 64, .height = 64, .start_bitrate_bps = 2'000'000})
                .has_value());
        const auto frame = make_fake_i420(64, 64);
        std::atomic<bool> done{false};
        std::thread rater([&enc, &done] {
            for (int i = 0; i < 40 && !done.load(); ++i) {
                enc.set_rates(static_cast<uint32_t>(1'000'000 + (i % 5) * 400'000), 30.0);
                std::this_thread::yield();
            }
        });
        for (uint32_t i = 0; i < 40; ++i)
            HWVIDEO_CHECK(enc.encode(frame, i * 33, i == 0) == EncodeStatus::Ok);
        done = true;
        rater.join();
        HWVIDEO_CHECK(count.load() == 40);
    }

    // 7. ResilientDecoder unified fallback, HardwareHealth sharing, timeout safety, re-entrant callback
    {
        struct HangGate {
            std::mutex mutex;
            std::condition_variable cv;
            bool release = false;
            bool destroyed = false;
        };

        struct MockDecoder final : public VideoDecoder {
            int releases = 0;
            const uint8_t* packet = nullptr;
            size_t packet_size = 0;
            bool fail_configure = false;
            bool fail_device_lost = false;
            std::shared_ptr<HangGate> hang_gate;
            DecodedCallback cb;
            std::optional<DecoderFault> fault;

            ~MockDecoder() override {
                if (hang_gate) {
                    {
                        std::scoped_lock lk(hang_gate->mutex);
                        hang_gate->destroyed = true;
                    }
                    hang_gate->cv.notify_all();
                }
            }

            bool configure() override {
                if (fail_configure) {
                    fault = fail_device_lost ? DecoderFault::device("gpu lost in configure")
                                             : DecoderFault::config("bad decode profile");
                    return false;
                }
                return true;
            }
            void set_callback(DecodedCallback callback) override { cb = std::move(callback); }
            DecodeStatus decode(const EncodedInput& input) override {
                packet = input.data.data();
                packet_size = input.data.size();
                for (size_t i = 0; i < 64; ++i)
                    HWVIDEO_CHECK(packet[packet_size + i] == 0);
                if (hang_gate) {
                    std::unique_lock lk(hang_gate->mutex);
                    hang_gate->cv.wait(lk, [&] { return hang_gate->release; });
                    HWVIDEO_CHECK(input.data.back() == 0xAB);
                    return DecodeStatus::Ok;
                }
                if (fail_device_lost) {
                    fault = DecoderFault::device("gpu lost during decode");
                    return DecodeStatus::FallbackSoftware;
                }
                if (cb) {
                    GpuVideoFrameView view{};
                    view.width = 16;
                    view.height = 16;
                    view.timestamp = input.timestamp;
                    cb(view, 1);
                }
                return DecodeStatus::Ok;
            }
            void release() override { ++releases; }
            const char* name() const override { return "MockDecoder"; }
            std::optional<DecoderFault> last_fault() const override { return fault; }
        };

        // A fault from another session must still release an already configured decoder.
        {
            MockDecoder* backend = nullptr;
            ResilientDecoder dec([&] {
                auto d = std::make_unique<MockDecoder>();
                backend = d.get();
                return d;
            });
            HWVIDEO_CHECK(dec.configure());
            dec.set_callback([](const GpuVideoFrameView&, int32_t) {});
            std::array<uint8_t, 128> bytes;
            bytes.fill(0xAB);
            HWVIDEO_CHECK(dec.decode({.data = bytes}) == DecodeStatus::Ok);
            const auto* storage = backend->packet;
            HWVIDEO_CHECK(storage != bytes.data() && backend->packet_size == bytes.size());
            bytes.fill(0xCD);
            HWVIDEO_CHECK(dec.decode({.data = std::span(bytes).first(4)}) == DecodeStatus::Ok);
            HWVIDEO_CHECK(backend->packet == storage && backend->packet_size == 4 && storage[3] == 0xCD);
            dec.health()->mark_broken("device lost", true);
            HWVIDEO_CHECK(dec.decode({.data = bytes}) == DecodeStatus::FallbackSoftware);
            dec.release();
            HWVIDEO_CHECK(backend->releases == 1);
        }

        // Null factory fails cleanly without crashing
        {
            ResilientDecoder dec([]() -> std::unique_ptr<VideoDecoder> { return nullptr; });
            HWVIDEO_CHECK(dec.failed());
            HWVIDEO_CHECK(!dec.configure().has_value());
            const std::array<uint8_t, 4> pkt{0, 0, 0, 1};
            HWVIDEO_CHECK(dec.decode({.data = pkt, .timestamp = 1}) == DecodeStatus::Uninitialized);
        }

        // Config fault does NOT poison shared HardwareHealth; device_lost DOES
        {
            auto health = std::make_shared<HardwareHealth>();
            ResilientDecoder bad_cfg(
                [] {
                    auto d = std::make_unique<MockDecoder>();
                    d->fail_configure = true;
                    return d;
                },
                health);
            auto cfg_res = bad_cfg.configure();
            HWVIDEO_CHECK(!cfg_res.has_value());
            HWVIDEO_CHECK(cfg_res.error().kind == FaultKind::Config);
            HWVIDEO_CHECK(!health->broken());

            ResilientDecoder dev_lost(
                [] {
                    auto d = std::make_unique<MockDecoder>();
                    d->fail_device_lost = true;
                    return d;
                },
                health);
            HWVIDEO_CHECK(dev_lost.configure().has_value());
            dev_lost.set_callback([](const GpuVideoFrameView&, int32_t) {});
            const std::array<uint8_t, 4> pkt{0, 0, 0, 1};
            HWVIDEO_CHECK(dev_lost.decode({.data = pkt, .timestamp = 7}) == DecodeStatus::FallbackSoftware);
            HWVIDEO_CHECK(dev_lost.failed());
            HWVIDEO_CHECK(health->broken());
            HWVIDEO_CHECK(health->device_lost());
        }

        // Re-entrant release() inside DecodedCallback does not deadlock and cancels remaining batch frames
        {
            struct MultiFrameDecoder final : public VideoDecoder {
                DecodedCallback cb;
                bool configure() override { return true; }
                void set_callback(DecodedCallback callback) override { cb = std::move(callback); }
                DecodeStatus decode(const EncodedInput& input) override {
                    if (cb) {
                        GpuVideoFrameView v{};
                        v.width = 16;
                        v.height = 16;
                        v.timestamp = input.timestamp;
                        cb(v, 1);
                        v.timestamp = input.timestamp + 1;
                        cb(v, 1);
                    }
                    return DecodeStatus::Ok;
                }
                void release() override {}
                const char* name() const override { return "MultiFrameDecoder"; }
            };
            ResilientDecoder dec([] { return std::make_unique<MultiFrameDecoder>(); });
            HWVIDEO_CHECK(dec.configure().has_value());
            int delivered_count = 0;
            uint32_t seen_ts = 0;
            dec.set_callback([&](const GpuVideoFrameView& frame, int32_t) {
                ++delivered_count;
                seen_ts = frame.timestamp;
                dec.release();
            });
            const std::array<uint8_t, 4> pkt{0, 0, 0, 1};
            HWVIDEO_CHECK(dec.decode({.data = pkt, .timestamp = 42}) == DecodeStatus::Ok);
            HWVIDEO_CHECK(delivered_count == 1);
            HWVIDEO_CHECK(seen_ts == 42);
        }

        // Aggregate initialization backwards compatibility + Timeout propagation in shared HardwareHealth
        {
            const EncoderFault legacy_one{"legacy"};
            const EncoderFault legacy_two{"lost", true};
            HWVIDEO_CHECK(legacy_one.message == "legacy" && !legacy_one.is_device_lost());
            HWVIDEO_CHECK(legacy_two.is_device_lost() && legacy_two.effective_kind() == FaultKind::DeviceLost);
        }

        // Timeout detaches hung worker safely even after caller destroys input buffer (ASan/TSan check)
        {
            auto gate = std::make_shared<HangGate>();
            bool armed = false;
            auto health = std::make_shared<HardwareHealth>();
            ResilientDecoder dec(
                [&] {
                    auto d = std::make_unique<MockDecoder>();
                    if (!armed) {
                        d->hang_gate = gate;
                        armed = true;
                    }
                    return d;
                },
                health);
            HWVIDEO_CHECK(dec.configure({.init_deadline = std::chrono::milliseconds(500),
                                         .frame_deadline = std::chrono::milliseconds(40)})
                              .has_value());
            dec.set_callback([](const GpuVideoFrameView&, int32_t) {});
            {
                auto heap_pkt = std::make_unique<std::vector<uint8_t>>(64, 0xAB);
                HWVIDEO_CHECK(dec.decode({.data = *heap_pkt, .timestamp = 99}) == DecodeStatus::FallbackSoftware);
                // Destroy caller buffer before releasing the hung worker
            }
            HWVIDEO_CHECK(dec.failed());
            HWVIDEO_CHECK(dec.last_fault().has_value());
            HWVIDEO_CHECK(dec.last_fault()->kind == FaultKind::Timeout);
            HWVIDEO_CHECK(health->broken());
            HWVIDEO_CHECK(health->last_fault_kind() == FaultKind::Timeout);
            // Subsequent session on the same broken health preserves FaultKind::Timeout
            ResilientDecoder second([] { return std::make_unique<MockDecoder>(); }, health);
            auto second_cfg = second.configure();
            HWVIDEO_CHECK(!second_cfg.has_value());
            HWVIDEO_CHECK(second_cfg.error().kind == FaultKind::Timeout);
            {
                std::scoped_lock lk(gate->mutex);
                gate->release = true;
            }
            gate->cv.notify_all();
            {
                std::unique_lock lk(gate->mutex);
                gate->cv.wait(lk, [&] { return gate->destroyed; });
            }
        }
    }

    std::cout << "test_resilient_encoder: PASS\n";
    return 0;
}
