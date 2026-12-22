#pragma once

#include <bit>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

namespace hwvideo::internal {

    enum class LibrarySearch : uint8_t
    {
        Default,
        SystemOnly,
    };

    [[nodiscard]] inline std::shared_ptr<void> open_library(const char* name,
                                                            LibrarySearch search = LibrarySearch::Default) {
        if (!name || !*name)
            return nullptr;
        void* handle = nullptr;
#if defined(_WIN32)
        const DWORD flags =
            search == LibrarySearch::SystemOnly ? LOAD_LIBRARY_SEARCH_SYSTEM32 : LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
        handle = LoadLibraryExA(name, nullptr, flags);
#elif defined(__linux__) || defined(__APPLE__)
        (void) search;
        handle = dlopen(name, RTLD_NOW | RTLD_LOCAL);
#else
        (void) search;
#endif
        if (!handle)
            return nullptr;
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

    [[nodiscard]] inline std::shared_ptr<void> open_any_library(const std::vector<std::string>& names,
                                                                LibrarySearch search = LibrarySearch::Default) {
        for (const auto& name : names) {
            if (auto library = open_library(name.c_str(), search))
                return library;
        }
        return nullptr;
    }

    template<typename T>
    [[nodiscard]] T resolve_symbol(const std::shared_ptr<void>& library, const char* name) {
        if (!library || !name)
            return nullptr;
#if defined(_WIN32)
        return std::bit_cast<T>(GetProcAddress(static_cast<HMODULE>(library.get()), name));
#elif defined(__linux__) || defined(__APPLE__)
        return reinterpret_cast<T>(dlsym(library.get(), name));
#else
        return nullptr;
#endif
    }

#if defined(_WIN32)
    template<typename T>
    [[nodiscard]] T resolve_loaded_symbol(const wchar_t* module_name, const char* symbol_name) {
        if (!module_name || !symbol_name)
            return nullptr;
        const HMODULE module = GetModuleHandleW(module_name);
        return module ? std::bit_cast<T>(GetProcAddress(module, symbol_name)) : nullptr;
    }
#endif

} // namespace hwvideo::internal
