#include "hwvideo/ffmpeg_api.hpp"

#if defined(HWVIDEO_HAVE_FFMPEG) && HWVIDEO_HAVE_FFMPEG

#include <bit>
#include <mutex>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#elif defined(__APPLE__)
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <filesystem>
#elif defined(__linux__)
#include <dlfcn.h>
#endif

namespace hwvideo {
    namespace {
        std::shared_ptr<void> open_library(const char* name) {
            void* handle = nullptr;
#if defined(_WIN32)
            handle = LoadLibraryExA(name, nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
#elif defined(__linux__) || defined(__APPLE__)
            handle = dlopen(name, RTLD_NOW | RTLD_LOCAL);
#else
            (void) name;
#endif
            return {handle, [](void* library) {
#if defined(_WIN32)
                        if (library)
                            FreeLibrary(static_cast<HMODULE>(library));
#elif defined(__linux__) || defined(__APPLE__)
                        if (library)
                            dlclose(library);
#else
                        (void) library;
#endif
                    }};
        }

        std::shared_ptr<void> open_any(const std::vector<std::string>& names) {
            for (const auto& name : names) {
                if (auto library = open_library(name.c_str()))
                    return library;
            }
            return nullptr;
        }

#if defined(__APPLE__)
        std::shared_ptr<void> open_bundled(const std::string& name) {
            uint32_t size = 0;
            _NSGetExecutablePath(nullptr, &size);
            if (!size)
                return nullptr;
            std::string executable(size, '\0');
            if (_NSGetExecutablePath(executable.data(), &size) != 0)
                return nullptr;
            const auto directory = std::filesystem::path(executable.c_str()).parent_path();
            const std::filesystem::path candidates[] = {
                directory / "../Frameworks" / name,
                directory / name,
            };
            for (const auto& candidate : candidates) {
                if (auto library = open_library(candidate.c_str()))
                    return library;
            }
            return nullptr;
        }
#endif

        template<typename T>
        T symbol(const std::shared_ptr<void>& library, const char* name) {
            if (!library)
                return nullptr;
#if defined(_WIN32)
            return std::bit_cast<T>(GetProcAddress(static_cast<HMODULE>(library.get()), name));
#elif defined(__linux__) || defined(__APPLE__)
            return reinterpret_cast<T>(dlsym(library.get(), name));
#else
            (void) name;
            return nullptr;
#endif
        }

        bool load_symbols(FfmpegApi& api) {
            api.avcodec_version = symbol<decltype(api.avcodec_version)>(api.avcodec, "avcodec_version");
            api.avutil_version = symbol<decltype(api.avutil_version)>(api.avutil, "avutil_version");
            api.avcodec_find_decoder_by_name =
                symbol<decltype(api.avcodec_find_decoder_by_name)>(api.avcodec, "avcodec_find_decoder_by_name");
            api.avcodec_find_encoder_by_name =
                symbol<decltype(api.avcodec_find_encoder_by_name)>(api.avcodec, "avcodec_find_encoder_by_name");
            api.avcodec_get_hw_config =
                symbol<decltype(api.avcodec_get_hw_config)>(api.avcodec, "avcodec_get_hw_config");
            api.avcodec_alloc_context3 =
                symbol<decltype(api.avcodec_alloc_context3)>(api.avcodec, "avcodec_alloc_context3");
            api.avcodec_free_context = symbol<decltype(api.avcodec_free_context)>(api.avcodec, "avcodec_free_context");
            api.avcodec_open2 = symbol<decltype(api.avcodec_open2)>(api.avcodec, "avcodec_open2");
            api.avcodec_send_packet = symbol<decltype(api.avcodec_send_packet)>(api.avcodec, "avcodec_send_packet");
            api.avcodec_receive_frame =
                symbol<decltype(api.avcodec_receive_frame)>(api.avcodec, "avcodec_receive_frame");
            api.avcodec_send_frame = symbol<decltype(api.avcodec_send_frame)>(api.avcodec, "avcodec_send_frame");
            api.avcodec_receive_packet =
                symbol<decltype(api.avcodec_receive_packet)>(api.avcodec, "avcodec_receive_packet");
            api.avcodec_get_hw_frames_parameters =
                symbol<decltype(api.avcodec_get_hw_frames_parameters)>(api.avcodec, "avcodec_get_hw_frames_parameters");
            api.av_packet_alloc = symbol<decltype(api.av_packet_alloc)>(api.avcodec, "av_packet_alloc");
            api.av_packet_free = symbol<decltype(api.av_packet_free)>(api.avcodec, "av_packet_free");
            api.av_packet_unref = symbol<decltype(api.av_packet_unref)>(api.avcodec, "av_packet_unref");
            api.av_frame_alloc = symbol<decltype(api.av_frame_alloc)>(api.avutil, "av_frame_alloc");
            api.av_frame_free = symbol<decltype(api.av_frame_free)>(api.avutil, "av_frame_free");
            api.av_frame_unref = symbol<decltype(api.av_frame_unref)>(api.avutil, "av_frame_unref");
            api.av_frame_clone = symbol<decltype(api.av_frame_clone)>(api.avutil, "av_frame_clone");
            api.av_frame_get_buffer = symbol<decltype(api.av_frame_get_buffer)>(api.avutil, "av_frame_get_buffer");
            api.av_buffer_ref = symbol<decltype(api.av_buffer_ref)>(api.avutil, "av_buffer_ref");
            api.av_buffer_unref = symbol<decltype(api.av_buffer_unref)>(api.avutil, "av_buffer_unref");
            api.av_hwdevice_ctx_alloc =
                symbol<decltype(api.av_hwdevice_ctx_alloc)>(api.avutil, "av_hwdevice_ctx_alloc");
            api.av_hwdevice_ctx_init = symbol<decltype(api.av_hwdevice_ctx_init)>(api.avutil, "av_hwdevice_ctx_init");
            api.av_hwdevice_ctx_create =
                symbol<decltype(api.av_hwdevice_ctx_create)>(api.avutil, "av_hwdevice_ctx_create");
            api.av_hwframe_ctx_alloc = symbol<decltype(api.av_hwframe_ctx_alloc)>(api.avutil, "av_hwframe_ctx_alloc");
            api.av_hwframe_ctx_init = symbol<decltype(api.av_hwframe_ctx_init)>(api.avutil, "av_hwframe_ctx_init");
            api.av_hwframe_get_buffer =
                symbol<decltype(api.av_hwframe_get_buffer)>(api.avutil, "av_hwframe_get_buffer");
            api.av_hwframe_map = symbol<decltype(api.av_hwframe_map)>(api.avutil, "av_hwframe_map");
            api.av_hwframe_transfer_data =
                symbol<decltype(api.av_hwframe_transfer_data)>(api.avutil, "av_hwframe_transfer_data");
            api.av_opt_set_int = symbol<decltype(api.av_opt_set_int)>(api.avutil, "av_opt_set_int");
            api.av_dict_set = symbol<decltype(api.av_dict_set)>(api.avutil, "av_dict_set");
            api.av_dict_free = symbol<decltype(api.av_dict_free)>(api.avutil, "av_dict_free");

            return api.avcodec_version && api.avutil_version && api.avcodec_find_decoder_by_name &&
                   api.avcodec_find_encoder_by_name && api.avcodec_get_hw_config && api.avcodec_alloc_context3 &&
                   api.avcodec_free_context && api.avcodec_open2 && api.avcodec_send_packet &&
                   api.avcodec_receive_frame && api.avcodec_send_frame && api.avcodec_receive_packet &&
                   api.avcodec_get_hw_frames_parameters && api.av_packet_alloc && api.av_packet_free &&
                   api.av_packet_unref && api.av_frame_alloc && api.av_frame_free && api.av_frame_unref &&
                   api.av_frame_clone && api.av_frame_get_buffer && api.av_buffer_ref && api.av_buffer_unref &&
                   api.av_hwdevice_ctx_alloc && api.av_hwdevice_ctx_init && api.av_hwdevice_ctx_create &&
                   api.av_hwframe_ctx_alloc && api.av_hwframe_ctx_init && api.av_hwframe_get_buffer &&
                   api.av_hwframe_map && api.av_hwframe_transfer_data && api.av_opt_set_int && api.av_dict_set &&
                   api.av_dict_free;
        }

        bool matches_abi(const FfmpegApi& api) {
            return (api.avcodec_version() >> 16) == LIBAVCODEC_VERSION_MAJOR &&
                   (api.avutil_version() >> 16) == LIBAVUTIL_VERSION_MAJOR;
        }

        std::shared_ptr<const FfmpegApi> load_pair(const std::vector<std::string>& avutil_names,
                                                   const std::vector<std::string>& avcodec_names) {
            auto api = std::make_shared<FfmpegApi>();
            api->avutil = open_any(avutil_names);
            api->avcodec = open_any(avcodec_names);
            if (!api->avutil || !api->avcodec || !load_symbols(*api) || !matches_abi(*api))
                return nullptr;
            return api;
        }
    } // namespace

    std::shared_ptr<const FfmpegApi> load_ffmpeg_api() {
        static std::mutex mutex;
        static std::weak_ptr<const FfmpegApi> cached;
        std::scoped_lock lock(mutex);
        if (auto api = cached.lock())
            return api;

        const auto avutil_ver = std::to_string(LIBAVUTIL_VERSION_MAJOR);
        const auto avcodec_ver = std::to_string(LIBAVCODEC_VERSION_MAJOR);
        std::shared_ptr<const FfmpegApi> api;

#if defined(_WIN32)
        api = load_pair({"avutil-" + avutil_ver + ".dll"}, {"avcodec-" + avcodec_ver + ".dll"});
#elif defined(__APPLE__)
        const std::string util_dylib = "libavutil." + avutil_ver + ".dylib";
        const std::string codec_dylib = "libavcodec." + avcodec_ver + ".dylib";
        {
            auto bundled = std::make_shared<FfmpegApi>();
            bundled->avutil = open_bundled(util_dylib);
            bundled->avcodec = open_bundled(codec_dylib);
            if (bundled->avutil && bundled->avcodec && load_symbols(*bundled) && matches_abi(*bundled))
                api = std::move(bundled);
        }
        if (!api) {
            api = load_pair({util_dylib, "/opt/homebrew/lib/" + util_dylib, "/usr/local/lib/" + util_dylib},
                            {codec_dylib, "/opt/homebrew/lib/" + codec_dylib, "/usr/local/lib/" + codec_dylib});
        }
#elif defined(__linux__) && !defined(__ANDROID__)
        api = load_pair({"libavutil.so." + avutil_ver}, {"libavcodec.so." + avcodec_ver});
#endif
        if (api)
            cached = api;
        return api;
    }

} // namespace hwvideo

#endif
