cmake_minimum_required(VERSION 3.24)
project(hwvideo VERSION 0.4.1 LANGUAGES CXX)

include(cmake/ReproducibleBuild.cmake)
include(CheckCXXCompilerFlag)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
find_package(Threads REQUIRED)

if(APPLE)
    enable_language(OBJCXX)
endif()

option(HWVIDEO_BUILD_TESTS "Build hwvideo unit tests and Z3 verification" ON)
option(HWVIDEO_INSTALL "Generate CMake install and package config rules" ON)
option(HWVIDEO_ENABLE_FFMPEG "Enable runtime-loaded FFmpeg backends when headers are found" ON)
option(HWVIDEO_ENABLE_NVENC "Enable runtime-loaded NVENC/CUDA backends when headers are found" ON)
option(HWVIDEO_ENABLE_RTTI "Build hwvideo with C++ RTTI enabled (OFF uses -fno-rtti / /GR-)" ON)
option(HWVIDEO_ENABLE_SANITIZERS "Enable ASan + UBSan" OFF)
option(HWVIDEO_ENABLE_TSAN "Enable ThreadSanitizer" OFF)
option(HWVIDEO_REQUIRE_Z3 "Fail configure if python3+z3 are unavailable for formal checks" OFF)
set(HWVIDEO_NV_CODEC_HEADERS_DIR "" CACHE PATH "Optional path to nv-codec-headers include directory (containing ffnvcodec/)")
set(HWVIDEO_FFMPEG_HEADERS_DIR "" CACHE PATH "Optional path to FFmpeg headers directory (containing libavcodec/ and libavutil/)")

if(HWVIDEO_ENABLE_SANITIZERS AND HWVIDEO_ENABLE_TSAN)
    message(FATAL_ERROR "HWVIDEO_ENABLE_SANITIZERS and HWVIDEO_ENABLE_TSAN are mutually exclusive")
endif()

if(MSVC AND (HWVIDEO_ENABLE_SANITIZERS OR HWVIDEO_ENABLE_TSAN))
    message(FATAL_ERROR "HWVIDEO_ENABLE_SANITIZERS / HWVIDEO_ENABLE_TSAN are not supported on MSVC")
endif()

if(HWVIDEO_REQUIRE_Z3 AND NOT HWVIDEO_BUILD_TESTS)
    message(FATAL_ERROR "HWVIDEO_REQUIRE_Z3=ON requires HWVIDEO_BUILD_TESTS=ON")
endif()

set(HWVIDEO_SOURCES
    src/log.cpp
    src/codecs/adapter_choice.cpp
    src/codecs/bitstream.cpp
    src/codecs/device_discovery.cpp
    src/codecs/ffmpeg_api.cpp
    src/codecs/ffmpeg_decoder.cpp
    src/codecs/nvenc_api.cpp
    src/codecs/nvenc_encoder.cpp
    src/codecs/resilient_decoder.cpp
    src/codecs/resilient_encoder.cpp
    src/gpu/frame_geometry.cpp
    src/simd/pixel_convert.cpp
)

if(ANDROID)
    list(APPEND HWVIDEO_SOURCES
        src/codecs/android/device_discovery.cpp
        src/gpu/android/frame_reader.cpp
    )
elseif(WIN32)
    list(APPEND HWVIDEO_SOURCES
        src/codecs/windows/device_discovery.cpp
        src/codecs/windows/hardware_adapter.cpp
        src/codecs/windows/mf_encoder.cpp
        src/gpu/windows/d3d11_device.cpp
        src/gpu/windows/d3d11_shared_frames.cpp
    )
elseif(APPLE)
    list(APPEND HWVIDEO_SOURCES
        src/codecs/macos/device_discovery.cpp
        src/codecs/macos/videotoolbox_encoder.cpp
        src/gpu/macos/videotoolbox_frames.mm
    )
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    list(APPEND HWVIDEO_SOURCES
        src/codecs/linux/device_discovery.cpp
        src/codecs/linux/vaapi_encoder.cpp
        src/gpu/linux/ffmpeg_frames.cpp
        src/gpu/linux/gl_frame_reader.cpp
    )
else()
    message(FATAL_ERROR "hwvideo: unsupported target platform '${CMAKE_SYSTEM_NAME}' (supported: Linux, Windows, macOS, Android)")
endif()

add_library(hwvideo STATIC ${HWVIDEO_SOURCES})
add_library(hwvideo::hwvideo ALIAS hwvideo)

set(HWVIDEO_ALIGN_FLAG "")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|x64)$"
        AND NOT CMAKE_OSX_ARCHITECTURES MATCHES "arm64" AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    set(HWVIDEO_IS_X86_64 ON)
else()
    set(HWVIDEO_IS_X86_64 OFF)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$"
        OR CMAKE_OSX_ARCHITECTURES MATCHES "arm64")
    set(HWVIDEO_IS_ARM64 ON)
else()
    set(HWVIDEO_IS_ARM64 OFF)
endif()

if(HWVIDEO_IS_X86_64 AND NOT MSVC)
    check_cxx_compiler_flag("-malign-data=cacheline" HWVIDEO_HAS_ALIGN_DATA_CACHELINE)
    if(HWVIDEO_HAS_ALIGN_DATA_CACHELINE)
        set(HWVIDEO_ALIGN_FLAG "-malign-data=cacheline")
    endif()
endif()

if(HWVIDEO_IS_X86_64)
    target_sources(hwvideo PRIVATE
        src/simd/pixel_convert_sse2.cpp
        src/simd/pixel_convert_sse41.cpp
        src/simd/pixel_convert_avx2.cpp
        src/simd/pixel_convert_avx512.cpp
    )
    target_compile_definitions(hwvideo PRIVATE HWVIDEO_HAVE_X86_SIMD=1)
    if(MSVC)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
            set_source_files_properties(src/simd/pixel_convert_sse41.cpp PROPERTIES COMPILE_OPTIONS "-clang:-msse4.1")
        endif()
        set_source_files_properties(src/simd/pixel_convert_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
        set_source_files_properties(src/simd/pixel_convert_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    else()
        set_source_files_properties(src/simd/pixel_convert.cpp PROPERTIES
            COMPILE_OPTIONS "-march=x86-64;-mno-sse3;-mno-avx;${HWVIDEO_ALIGN_FLAG}")
        set_source_files_properties(src/simd/pixel_convert_sse2.cpp PROPERTIES
            COMPILE_OPTIONS "-march=x86-64;-msse2;-mno-sse3;-mno-avx;${HWVIDEO_ALIGN_FLAG}")
        set_source_files_properties(src/simd/pixel_convert_sse41.cpp PROPERTIES
            COMPILE_OPTIONS "-march=x86-64;-msse4.1;-mno-avx;${HWVIDEO_ALIGN_FLAG}")
        set_source_files_properties(src/simd/pixel_convert_avx2.cpp PROPERTIES
            COMPILE_OPTIONS "-march=x86-64;-mavx2;-mno-avx512f;${HWVIDEO_ALIGN_FLAG}")
        set_source_files_properties(src/simd/pixel_convert_avx512.cpp PROPERTIES
            COMPILE_OPTIONS "-march=x86-64;-mavx512f;-mavx512bw;-mavx512vl;${HWVIDEO_ALIGN_FLAG}")
    endif()
endif()

target_compile_features(hwvideo PUBLIC cxx_std_23)
set_target_properties(hwvideo PROPERTIES CXX_EXTENSIONS OFF)

target_include_directories(hwvideo
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

# Optional header-only detection for runtime-loaded FFmpeg (dlopen / LoadLibrary, zero link dependency).
# Disabled on Android where desktop FFmpeg hardware decode is unsupported.
set(HWVIDEO_HAVE_FFMPEG_VALUE 0)
if(HWVIDEO_ENABLE_FFMPEG AND NOT ANDROID)
    if(HWVIDEO_FFMPEG_HEADERS_DIR)
        find_path(HWVIDEO_DETECTED_FFMPEG_INC
            NAMES libavcodec/avcodec.h
            PATHS "${HWVIDEO_FFMPEG_HEADERS_DIR}"
            NO_DEFAULT_PATH
            NO_CMAKE_FIND_ROOT_PATH
        )
    else()
        find_path(HWVIDEO_DETECTED_FFMPEG_INC
            NAMES libavcodec/avcodec.h
        )
    endif()
    if(HWVIDEO_DETECTED_FFMPEG_INC)
        target_include_directories(hwvideo SYSTEM PUBLIC $<BUILD_INTERFACE:${HWVIDEO_DETECTED_FFMPEG_INC}>)
        set(HWVIDEO_HAVE_FFMPEG_VALUE 1)
        message(STATUS "hwvideo: FFmpeg headers found at ${HWVIDEO_DETECTED_FFMPEG_INC} (runtime dlopen only)")
    else()
        message(STATUS "hwvideo: FFmpeg headers not found; VA-API / FFmpeg hardware decode backends disabled")
    endif()
endif()
target_compile_definitions(hwvideo PUBLIC HWVIDEO_HAVE_FFMPEG=${HWVIDEO_HAVE_FFMPEG_VALUE})

# Optional header-only detection for runtime-loaded NVENC / CUDA (dlopen / LoadLibrary, zero link dependency).
set(HWVIDEO_HAVE_NVENC_VALUE 0)
if(HWVIDEO_ENABLE_NVENC AND NOT ANDROID AND NOT APPLE)
    if(HWVIDEO_NV_CODEC_HEADERS_DIR)
        find_path(HWVIDEO_DETECTED_NVENC_INC
            NAMES ffnvcodec/nvEncodeAPI.h
            PATHS "${HWVIDEO_NV_CODEC_HEADERS_DIR}"
            NO_DEFAULT_PATH
            NO_CMAKE_FIND_ROOT_PATH
        )
    else()
        find_path(HWVIDEO_DETECTED_NVENC_INC
            NAMES ffnvcodec/nvEncodeAPI.h
        )
    endif()
    if(HWVIDEO_DETECTED_NVENC_INC)
        target_include_directories(hwvideo SYSTEM PUBLIC $<BUILD_INTERFACE:${HWVIDEO_DETECTED_NVENC_INC}>)
        set(HWVIDEO_HAVE_NVENC_VALUE 1)
        message(STATUS "hwvideo: nv-codec-headers found at ${HWVIDEO_DETECTED_NVENC_INC} (runtime dlopen only)")
    else()
        message(STATUS "hwvideo: nv-codec-headers not found; NVENC / CUDA backends disabled")
    endif()
endif()
target_compile_definitions(hwvideo PUBLIC HWVIDEO_HAVE_NVENC=${HWVIDEO_HAVE_NVENC_VALUE})

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT ANDROID)
    find_path(HWVIDEO_EGL_INCLUDE_DIR NAMES EGL/egl.h)
    find_path(HWVIDEO_EGLEXT_INCLUDE_DIR NAMES EGL/eglext.h)
    find_path(HWVIDEO_GL_INCLUDE_DIR NAMES GL/gl.h)
    find_path(HWVIDEO_GLEXT_INCLUDE_DIR NAMES GL/glext.h)
    if(HWVIDEO_EGL_INCLUDE_DIR AND HWVIDEO_EGLEXT_INCLUDE_DIR AND HWVIDEO_GL_INCLUDE_DIR AND HWVIDEO_GLEXT_INCLUDE_DIR)
        target_include_directories(hwvideo SYSTEM PRIVATE
            "${HWVIDEO_EGL_INCLUDE_DIR}"
            "${HWVIDEO_EGLEXT_INCLUDE_DIR}"
            "${HWVIDEO_GL_INCLUDE_DIR}"
            "${HWVIDEO_GLEXT_INCLUDE_DIR}"
        )
        target_compile_definitions(hwvideo PRIVATE HWVIDEO_HAVE_GL_READER=1)
        message(STATUS "hwvideo: EGL/OpenGL headers found; zero-copy GL frame reader enabled")
    else()
        target_compile_definitions(hwvideo PRIVATE HWVIDEO_HAVE_GL_READER=0)
        message(STATUS "hwvideo: EGL/OpenGL headers incomplete or missing; building headless stub GpuFrameReader")
    endif()
    target_link_libraries(hwvideo PRIVATE dl pthread)
elseif(WIN32)
    target_link_libraries(hwvideo PRIVATE d3d11 dxgi mf mfplat mfuuid ole32)
elseif(APPLE)
    target_link_libraries(hwvideo PRIVATE
        "-framework CoreFoundation"
        "-framework CoreMedia"
        "-framework CoreVideo"
        "-framework VideoToolbox"
        "-framework Metal"
        "-framework Foundation"
    )
endif()

function(hwvideo_apply_flags target)
    if(WIN32)
        target_compile_definitions(${target} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4)
        if(NOT HWVIDEO_ENABLE_RTTI)
            target_compile_options(${target} PRIVATE /GR-)
        endif()
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
        if(NOT HWVIDEO_ENABLE_RTTI)
            target_compile_options(${target} PRIVATE -fno-rtti)
        endif()
        if(HWVIDEO_ENABLE_SANITIZERS)
            target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -g)
            target_link_options(${target} PRIVATE -fsanitize=address,undefined)
        elseif(HWVIDEO_ENABLE_TSAN)
            target_compile_options(${target} PRIVATE -fsanitize=thread -fno-omit-frame-pointer -g)
            target_link_options(${target} PRIVATE -fsanitize=thread)
        endif()
    endif()
endfunction()

hwvideo_apply_flags(hwvideo)

# Standalone lossless/near-lossless 4:4:4 tile screen codec (zero WebRTC/Qt/FFmpeg dependencies)
set(HWVIDEO_TILECODEC_SOURCES
    src/tilecodec/tc_dispatch.cpp
    src/tilecodec/tc_scalar.cpp
    src/tilecodec/tc_entropy.cpp
    src/tilecodec/tc_codec.cpp
    src/tilecodec/hybrid_pipeline.cpp
)

if(HWVIDEO_IS_X86_64)
    list(APPEND HWVIDEO_TILECODEC_SOURCES
        src/tilecodec/tc_sse2.cpp
        src/tilecodec/tc_avx2.cpp
        src/tilecodec/tc_avx512.cpp
    )
elseif(HWVIDEO_IS_ARM64)
    list(APPEND HWVIDEO_TILECODEC_SOURCES
        src/tilecodec/tc_neon.cpp
    )
endif()

add_library(hwvideo_tilecodec STATIC ${HWVIDEO_TILECODEC_SOURCES})
add_library(hwvideo::tilecodec ALIAS hwvideo_tilecodec)

target_compile_features(hwvideo_tilecodec PUBLIC cxx_std_23)
set_target_properties(hwvideo_tilecodec PROPERTIES
    CXX_EXTENSIONS OFF
    EXPORT_NAME tilecodec
)

target_include_directories(hwvideo_tilecodec
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/tilecodec
)
target_link_libraries(hwvideo_tilecodec PUBLIC Threads::Threads)

if(HWVIDEO_IS_X86_64)
    if(MSVC)
        set_source_files_properties(src/tilecodec/tc_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
        set_source_files_properties(src/tilecodec/tc_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    else()
        set_source_files_properties(
            src/tilecodec/tc_dispatch.cpp
            src/tilecodec/tc_scalar.cpp
            src/tilecodec/tc_entropy.cpp
            src/tilecodec/tc_codec.cpp
            src/tilecodec/hybrid_pipeline.cpp
            PROPERTIES COMPILE_OPTIONS "-march=x86-64;-mno-sse3;-mno-avx;${HWVIDEO_ALIGN_FLAG}"
        )
        set_source_files_properties(src/tilecodec/tc_sse2.cpp PROPERTIES
            COMPILE_OPTIONS "-march=x86-64;-msse2;-mno-sse3;-mno-avx;${HWVIDEO_ALIGN_FLAG}")
        set_source_files_properties(src/tilecodec/tc_avx2.cpp PROPERTIES
            COMPILE_OPTIONS "-march=x86-64;-mavx2;-mno-avx512f;${HWVIDEO_ALIGN_FLAG}")
        set_source_files_properties(src/tilecodec/tc_avx512.cpp PROPERTIES
            COMPILE_OPTIONS "-march=x86-64;-mavx512f;-mavx512bw;-mavx512vl;${HWVIDEO_ALIGN_FLAG}")
    endif()
endif()

hwvideo_apply_flags(hwvideo_tilecodec)

if(HWVIDEO_INSTALL)
    install(TARGETS hwvideo hwvideo_tilecodec
        EXPORT hwvideoTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )
    install(DIRECTORY include/hwvideo DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
    install(EXPORT hwvideoTargets
        FILE hwvideoTargets.cmake
        NAMESPACE hwvideo::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/hwvideo"
    )
    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/hwvideoConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/hwvideoConfig.cmake"
        INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/hwvideo"
    )
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/hwvideoConfigVersion.cmake"
        VERSION "${PROJECT_VERSION}"
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/hwvideoConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/hwvideoConfigVersion.cmake"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/hwvideo"
    )
endif()

if(HWVIDEO_BUILD_TESTS)
    enable_testing()

    foreach(test_name
        test_bitstream
        test_geometry_and_choice
        test_pixel_convert
        test_resilient_encoder
        test_discovery_smoke
    )
        add_executable(${test_name} tests/${test_name}.cpp)
        target_link_libraries(${test_name} PRIVATE hwvideo::hwvideo)
        target_compile_features(${test_name} PRIVATE cxx_std_23)
        hwvideo_apply_flags(${test_name})
        if(HWVIDEO_ENABLE_TSAN AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_CROSSCOMPILING)
            add_test(NAME ${test_name} COMMAND "${CMAKE_COMMAND}" "-DTEST_PROGRAM=$<TARGET_FILE:${test_name}>"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_tsan.cmake")
        else()
            add_test(NAME ${test_name} COMMAND ${test_name})
        endif()
        set_tests_properties(${test_name} PROPERTIES TIMEOUT 60)
    endforeach()

    target_include_directories(test_pixel_convert PRIVATE src)
    add_executable(bench_pixel_convert EXCLUDE_FROM_ALL tests/bench_pixel_convert.cpp)
    target_include_directories(bench_pixel_convert PRIVATE src)
    target_link_libraries(bench_pixel_convert PRIVATE hwvideo::hwvideo)
    target_compile_features(bench_pixel_convert PRIVATE cxx_std_23)
    hwvideo_apply_flags(bench_pixel_convert)

    add_executable(test_tilecodec tests/test_tilecodec.cpp)
    target_link_libraries(test_tilecodec PRIVATE hwvideo::tilecodec)
    target_compile_features(test_tilecodec PRIVATE cxx_std_23)
    hwvideo_apply_flags(test_tilecodec)
    if(HWVIDEO_ENABLE_TSAN AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_CROSSCOMPILING)
        add_test(NAME test_tilecodec COMMAND "${CMAKE_COMMAND}" "-DTEST_PROGRAM=$<TARGET_FILE:test_tilecodec>"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_tsan.cmake")
    else()
        add_test(NAME test_tilecodec COMMAND test_tilecodec)
    endif()
    set_tests_properties(test_tilecodec PROPERTIES TIMEOUT 60)

    if(HWVIDEO_ENABLE_SANITIZERS)
        set_tests_properties(test_discovery_smoke test_pixel_convert PROPERTIES
            ENVIRONMENT "LSAN_OPTIONS=suppressions=${CMAKE_CURRENT_SOURCE_DIR}/tests/lsan.supp"
        )
    endif()

    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_FOUND)
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_OBJDUMP AND CMAKE_BUILD_TYPE STREQUAL "Release"
                AND NOT HWVIDEO_ENABLE_SANITIZERS AND NOT HWVIDEO_ENABLE_TSAN
                AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|aarch64|arm64)$")
            add_test(NAME pixel_convert_isa COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_pixel_convert_isa.py"
                "${CMAKE_OBJDUMP}" "$<TARGET_FILE:hwvideo>"
                --tilecodec-archive "$<TARGET_FILE:hwvideo_tilecodec>"
                --tc-dispatch "${CMAKE_CURRENT_SOURCE_DIR}/src/tilecodec/tc_dispatch.cpp")
        endif()
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -c "import z3"
            RESULT_VARIABLE HWVIDEO_Z3_STATUS
            OUTPUT_QUIET ERROR_QUIET
        )
        if(HWVIDEO_Z3_STATUS EQUAL 0)
            add_test(
                NAME z3_formal_verification
                COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_hwvideo_z3.py"
            )
            set_tests_properties(z3_formal_verification PROPERTIES TIMEOUT 180)
        elseif(HWVIDEO_REQUIRE_Z3)
            message(FATAL_ERROR "HWVIDEO_REQUIRE_Z3=ON but Python z3 module is not available")
        endif()
    elseif(HWVIDEO_REQUIRE_Z3)
        message(FATAL_ERROR "HWVIDEO_REQUIRE_Z3=ON but Python3 interpreter is not available")
    endif()
endif()
