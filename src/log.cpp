#include "hwvideo/log.hpp"

#include <mutex>
#include <utility>

namespace hwvideo {
    namespace {
        std::mutex& sink_mutex() {
            static std::mutex mutex;
            return mutex;
        }

        LogSink& current_sink() {
            static LogSink sink;
            return sink;
        }
    } // namespace

    void set_log_sink(LogSink sink) {
        std::scoped_lock lock(sink_mutex());
        current_sink() = std::move(sink);
    }

    void log_message(LogLevel level, std::string_view message) {
        LogSink sink;
        {
            std::scoped_lock lock(sink_mutex());
            sink = current_sink();
        }
        if (sink)
            sink(level, message);
    }
} // namespace hwvideo
