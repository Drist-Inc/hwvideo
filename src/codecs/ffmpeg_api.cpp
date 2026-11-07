#include "media/video/codecs/ffmpeg_api.hpp"
#include "utils/log.hpp"

#include <bit>
#include <mutex>
#include <string>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace driscord::media::detail {
    namespace {
#if defined(_WIN32)
        std::string library_name(const char* name, int major) {
            return std::string(name) + "-" + std::to_string(major) + ".dll";
        }
        void* open_library(const std::string& name) {
            return LoadLibraryExA(name.c_str(),
                                  nullptr,
                                  LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        }
        void close_library(void* library) { FreeLibrary(static_cast<HMODULE>(library)); }
        template<class T>
        T symbol(void* library, const char* name) {
            return std::bit_cast<T>(GetProcAddress(static_cast<HMODULE>(library), name));
        }
#else
        std::string library_name(const char* name, int major) {
#if defined(__APPLE__)
            return "@rpath/lib" + std::string(name) + "." + std::to_string(major) + ".dylib";
#else
            return "lib" + std::string(name) + ".so." + std::to_string(major);
#endif
        }
        void* open_library(const std::string& name) { return dlopen(name.c_str(), RTLD_LAZY | RTLD_LOCAL); }
        void close_library(void* library) { dlclose(library); }
        template<class T>
        T symbol(void* library, const char* name) {
            return reinterpret_cast<T>(dlsym(library, name));
        }
#endif
    } // namespace

    FfmpegApi::~FfmpegApi() {
        if (codec)
            close_library(codec);
        if (util)
            close_library(util);
    }

    std::shared_ptr<const FfmpegApi> load_ffmpeg_api() {
        static std::mutex mutex;
        static std::weak_ptr<const FfmpegApi> cached;
        std::scoped_lock lock(mutex);
        if (auto api = cached.lock())
            return api;
        auto api = std::make_shared<FfmpegApi>();
        api->util = open_library(library_name("avutil", LIBAVUTIL_VERSION_MAJOR));
        api->codec = open_library(library_name("avcodec", LIBAVCODEC_VERSION_MAJOR));
        if (!api->codec || !api->util)
            return nullptr;
#define DRISCORD_FFMPEG_LOAD(library, name)                                                                            \
    api->name = symbol<decltype(api->name)>(api->library, #name);                                                      \
    if (!api->name)                                                                                                    \
        return nullptr;
#define DRISCORD_FFMPEG_LOAD_CODEC(name) DRISCORD_FFMPEG_LOAD(codec, name)
#define DRISCORD_FFMPEG_LOAD_UTIL(name) DRISCORD_FFMPEG_LOAD(util, name)
        DRISCORD_FFMPEG_CODEC_FUNCTIONS(DRISCORD_FFMPEG_LOAD_CODEC)
        DRISCORD_FFMPEG_UTIL_FUNCTIONS(DRISCORD_FFMPEG_LOAD_UTIL)
#undef DRISCORD_FFMPEG_LOAD_UTIL
#undef DRISCORD_FFMPEG_LOAD_CODEC
#undef DRISCORD_FFMPEG_LOAD
        if ((api->avcodec_version() >> 16) != LIBAVCODEC_VERSION_MAJOR ||
            (api->avutil_version() >> 16) != LIBAVUTIL_VERSION_MAJOR)
            return nullptr;
        const auto version = [](unsigned value) {
            return std::to_string(value >> 16) + "." + std::to_string((value >> 8) & 255) + "." +
                   std::to_string(value & 255);
        };
        LOG_INFO() << "FFmpeg loaded avcodec_version=" << version(api->avcodec_version())
                   << " avutil_version=" << version(api->avutil_version());
        cached = api;
        return api;
    }

} // namespace driscord::media::detail
