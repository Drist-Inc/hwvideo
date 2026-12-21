#include "hwvideo/resilient_encoder.hpp"
#include "test_check.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

using namespace hwvideo;

namespace {

    struct FakeI420 {
        std::vector<uint8_t> y, u, v;
        FrameInput input{};

        FakeI420(int w, int h)
            : y(static_cast<size_t>(w * h), 0x10)
            , u(static_cast<size_t>((w / 2) * (h / 2)), 0x80)
            , v(static_cast<size_t>((w / 2) * (h / 2)), 0x80) {
            input.width = w;
            input.height = h;
            input.i420 = I420FrameView{
                .y = y.data(),
                .u = u.data(),
                .v = v.data(),
                .y_stride = w,
                .u_stride = w / 2,
                .v_stride = w / 2,
                .width = w,
                .height = h,
            };
        }
    };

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
        std::atomic<bool> async_mode{false};
        std::atomic<bool> ignore_force_key{false};

        std::mutex hang_mutex;
        std::condition_variable hang_cv;
        bool release_hang = false;

        std::mutex async_mutex;
        EncodedOutput async_output;

        bool native_input(const FrameInput&) const override { return false; }

        bool deliver_later(EncodedOutput output) override {
            if (!async_mode.load())
                return false;
            std::scoped_lock lock(async_mutex);
            async_output = std::move(output);
            return true;
        }

        std::expected<void, EncoderFault> open(const EncoderSettings&) override {
            ++opens;
            return {};
        }

        std::expected<EncodedPacket, EncoderFault>
        encode(const FrameInput&, uint32_t timestamp, bool force_key) override {
            ++encodes;
            if (hang_encode.load()) {
                std::unique_lock lock(hang_mutex);
                hang_cv.wait_for(lock, std::chrono::seconds(2), [this] { return release_hang; });
                return std::unexpected(EncoderFault{"hung", false});
            }
            if (fail_next_encode.exchange(false))
                return std::unexpected(EncoderFault{"driver fault", fail_device_lost.load()});

            const bool key = force_key && !ignore_force_key.load();
            if (async_mode.load()) {
                EncodedOutput cb;
                {
                    std::scoped_lock lock(async_mutex);
                    cb = async_output;
                }
                if (cb)
                    cb(timestamp, EncodedPacket{{0x00, 0x00, 0x00, 0x01, key ? uint8_t{0x65} : uint8_t{0x41}}, key});
                return EncodedPacket{{}, false};
            }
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

} // namespace

int main() {
    // 1. Synchronous encode, keyframe enforcement, hysteresis, NeedsReopen, pause/resume
    {
        auto backend = std::make_shared<MockBackend>();
        ResilientEncoder enc([backend] { return backend; });

        std::vector<EncodedResult> delivered;
        enc.set_callbacks([&delivered](EncodedResult&& res) { delivered.push_back(std::move(res)); });

        HWVIDEO_CHECK(enc.configure({
            .codec = VideoCodec::H264,
            .width = 64,
            .height = 64,
            .start_bitrate_bps = 2'000'000,
            .max_bitrate_bps = 4'000'000,
            .max_fps = 30.0,
        }).has_value());

        FakeI420 frame64(64, 64);
        HWVIDEO_CHECK(enc.encode(frame64.input, 1000, false) == EncodeStatus::Ok);
        HWVIDEO_CHECK(backend->opens == 1);
        HWVIDEO_CHECK(delivered.size() == 1);
        HWVIDEO_CHECK(delivered[0].packet.key);

        HWVIDEO_CHECK(enc.encode(frame64.input, 2000, false) == EncodeStatus::Ok);
        HWVIDEO_CHECK(delivered.size() == 2 && !delivered[1].packet.key);

        enc.set_rates(2'050'000, 30.2);
        HWVIDEO_CHECK(backend->rate_calls == 0);

        enc.set_rates(3'000'000, 30.0);
        HWVIDEO_CHECK(backend->rate_calls == 1);
        HWVIDEO_CHECK(backend->opens == 1);

        backend->require_reopen_on_rate = true;
        enc.set_rates(1'000'000, 24.0);
        HWVIDEO_CHECK(backend->rate_calls == 2);
        HWVIDEO_CHECK(enc.encode(frame64.input, 3000, false) == EncodeStatus::Ok);
        HWVIDEO_CHECK(backend->opens == 2);
        HWVIDEO_CHECK(delivered.back().packet.key);

        FakeI420 frame128(128, 128);
        HWVIDEO_CHECK(enc.encode(frame128.input, 4000, false) == EncodeStatus::Ok);
        HWVIDEO_CHECK(backend->opens == 3);
        HWVIDEO_CHECK(delivered.back().width == 128 && delivered.back().height == 128);

        enc.set_rates(0, 30.0);
        HWVIDEO_CHECK(enc.encode(frame128.input, 5000, false) == EncodeStatus::Paused);
        enc.set_rates(1'500'000, 30.0);
        HWVIDEO_CHECK(enc.encode(frame128.input, 6000, false) == EncodeStatus::Ok);
        HWVIDEO_CHECK(backend->opens == 4);
    }

    // 2. Device lost fault marks health broken and triggers FallbackSoftware
    {
        auto backend = std::make_shared<MockBackend>();
        auto health = std::make_shared<HardwareHealth>();
        ResilientEncoder enc([backend] { return backend; }, health);
        HWVIDEO_CHECK(
            enc.configure({.codec = VideoCodec::H264, .width = 64, .height = 64, .start_bitrate_bps = 1'000'000})
                .has_value());

        FakeI420 frame(64, 64);
        backend->fail_next_encode = true;
        backend->fail_device_lost = true;
        HWVIDEO_CHECK(enc.encode(frame.input, 100, false) == EncodeStatus::FallbackSoftware);
        HWVIDEO_CHECK(enc.failed());
        HWVIDEO_CHECK(health->broken());
        HWVIDEO_CHECK(health->device_lost());
        HWVIDEO_CHECK(enc.encode(frame.input, 200, false) == EncodeStatus::FallbackSoftware);
    }

    // 3. Driver hang timeout detection: caller never blocks and fails over promptly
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

        FakeI420 frame(64, 64);
        const auto start = std::chrono::steady_clock::now();
        HWVIDEO_CHECK(enc.encode(frame.input, 100, false) == EncodeStatus::FallbackSoftware);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        HWVIDEO_CHECK(elapsed < std::chrono::milliseconds(800));
        HWVIDEO_CHECK(health->broken());

        {
            std::scoped_lock lock(backend->hang_mutex);
            backend->release_hang = true;
        }
        backend->hang_cv.notify_all();
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }

    // 4. Asynchronous delivery backend (VideoToolbox-style)
    {
        auto backend = std::make_shared<MockBackend>();
        backend->async_mode = true;
        ResilientEncoder enc([backend] { return backend; });
        std::atomic<int> received{0};
        enc.set_callbacks([&received](EncodedResult&& res) {
            HWVIDEO_CHECK(!res.packet.data.empty());
            ++received;
        });
        HWVIDEO_CHECK(
            enc.configure({.codec = VideoCodec::H264, .width = 64, .height = 64, .start_bitrate_bps = 1'000'000})
                .has_value());
        FakeI420 frame(64, 64);
        HWVIDEO_CHECK(enc.encode(frame.input, 10, false) == EncodeStatus::QueuedAsync);
        HWVIDEO_CHECK(enc.encode(frame.input, 20, false) == EncodeStatus::QueuedAsync);
        HWVIDEO_CHECK(received.load() == 2);
    }

    // 5. Concurrent encode + set_rates (ThreadSanitizer verification)
    {
        auto backend = std::make_shared<MockBackend>();
        ResilientEncoder enc([backend] { return backend; });
        std::atomic<int> count{0};
        enc.set_callbacks([&count](EncodedResult&&) { ++count; });
        HWVIDEO_CHECK(
            enc.configure({.codec = VideoCodec::H264, .width = 64, .height = 64, .start_bitrate_bps = 2'000'000})
                .has_value());
        FakeI420 frame(64, 64);
        std::atomic<bool> done{false};
        std::thread rater([&enc, &done] {
            for (int i = 0; i < 40 && !done.load(); ++i) {
                enc.set_rates(static_cast<uint32_t>(1'000'000 + (i % 5) * 400'000), 30.0);
                std::this_thread::yield();
            }
        });
        for (uint32_t i = 0; i < 40; ++i)
            HWVIDEO_CHECK(enc.encode(frame.input, i * 33, i == 0) == EncodeStatus::Ok);
        done = true;
        rater.join();
        HWVIDEO_CHECK(count.load() == 40);
    }

    std::cout << "test_resilient_encoder: PASS\n";
    return 0;
}
