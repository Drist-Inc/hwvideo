#pragma once

#include <functional>
#include <sstream>
#include <string>
#include <string_view>

namespace hwvideo {

    enum class LogLevel
    {
        Debug,
        Info,
        Warning,
        Error,
    };

    using LogSink = std::function<void(LogLevel level, std::string_view message)>;

    void set_log_sink(LogSink sink);
    void log_message(LogLevel level, std::string_view message);

    namespace detail {
        class LogStream {
        public:
            explicit LogStream(LogLevel level)
                : level_(level) {}
            ~LogStream() { log_message(level_, stream_.str()); }
            LogStream(const LogStream&) = delete;
            LogStream& operator=(const LogStream&) = delete;

            template<class T>
            LogStream& operator<<(const T& value) {
                stream_ << value;
                return *this;
            }

        private:
            LogLevel level_;
            std::ostringstream stream_;
        };
    } // namespace detail

} // namespace hwvideo

#define HWVIDEO_LOG_DEBUG() ::hwvideo::detail::LogStream(::hwvideo::LogLevel::Debug)
#define HWVIDEO_LOG_INFO() ::hwvideo::detail::LogStream(::hwvideo::LogLevel::Info)
#define HWVIDEO_LOG_WARNING() ::hwvideo::detail::LogStream(::hwvideo::LogLevel::Warning)
#define HWVIDEO_LOG_ERROR() ::hwvideo::detail::LogStream(::hwvideo::LogLevel::Error)
