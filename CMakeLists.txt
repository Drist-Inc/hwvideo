cmake_minimum_required(VERSION 3.24)
project(hwvideo VERSION 0.1.0 LANGUAGES CXX)

if(APPLE)
    enable_language(OBJCXX)
endif()

option(HWVIDEO_BUILD_TESTS "Build hwvideo unit tests and Z3 verification" ON)
option(HWVIDEO_ENABLE_SANITIZERS "Enable ASan + UBSan" OFF)
option(HWVIDEO_ENABLE_TSAN "Enable ThreadSanitizer" OFF)
option(HWVIDEO_REQUIRE_Z3 "Fail configure if python3+z3 are unavailable for formal checks" OFF)
set(HWVIDEO_NV_CODEC_HEADERS_DIR "" CACHE PATH "Optional path to nv-codec-headers include directory (containing ffnvcodec/)")
set(HWVIDEO_FFMPEG_HEADERS_DIR "" CACHE PATH "Optional path to FFmpeg headers directory (containing libavcodec/ and libavutil/)")

set(HWVIDEO_SOURCES
    src/log.cpp
    src/codecs/adapter_choice.cpp
    src/codecs/bitstream.cpp
    src/codecs/device_discovery.cpp
    src/codecs/ffmpeg_api.cpp
    src/codecs/ffmpeg_decoder.cpp
    src/codecs/nvenc_api.cpp
    src/codecs/nvenc_encoder.cpp
    src/codecs/resilient_encoder.cpp
    src/gpu/frame_geometry.cpp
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
elseif(UNIX)
    list(APPEND HWVIDEO_SOURCES
        src/codecs/linux/device_discovery.cpp
        src/codecs/linux/vaapi_encoder.cpp
        src/gpu/linux/ffmpeg_frames.cpp
        src/gpu/linux/gl_frame_reader.cpp
    )
endif()

add_library(hwvideo STATIC ${HWVIDEO_SOURCES})
add_library(hwvideo::hwvideo ALIAS hwvideo)

target_compile_features(hwvideo PUBLIC cxx_std_23)
set_target_properties(hwvideo PROPERTIES CXX_EXTENSIONS OFF)

target_include_directories(hwvideo
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

# Optional header-only detection for runtime-loaded FFmpeg (dlopen / LoadLibrary, zero link dependency)
find_path(HWVIDEO_DETECTED_FFMPEG_INC
    NAMES libavcodec/avcodec.h
    HINTS "${HWVIDEO_FFMPEG_HEADERS_DIR}"
)
if(HWVIDEO_DETECTED_FFMPEG_INC)
    target_include_directories(hwvideo SYSTEM PUBLIC "${HWVIDEO_DETECTED_FFMPEG_INC}")
    target_compile_definitions(hwvideo PUBLIC HWVIDEO_HAVE_FFMPEG=1)
    message(STATUS "hwvideo: FFmpeg headers found at ${HWVIDEO_DETECTED_FFMPEG_INC} (runtime dlopen only)")
else()
    target_compile_definitions(hwvideo PUBLIC HWVIDEO_HAVE_FFMPEG=0)
    message(STATUS "hwvideo: FFmpeg headers not found; VA-API / FFmpeg hardware decode backends disabled")
endif()

# Optional header-only detection for runtime-loaded NVENC / CUDA (dlopen / LoadLibrary, zero link dependency)
find_path(HWVIDEO_DETECTED_NVENC_INC
    NAMES ffnvcodec/nvEncodeAPI.h
    HINTS "${HWVIDEO_NV_CODEC_HEADERS_DIR}"
)
if(HWVIDEO_DETECTED_NVENC_INC)
    target_include_directories(hwvideo SYSTEM PUBLIC "${HWVIDEO_DETECTED_NVENC_INC}")
    target_compile_definitions(hwvideo PUBLIC HWVIDEO_HAVE_NVENC=1)
    message(STATUS "hwvideo: nv-codec-headers found at ${HWVIDEO_DETECTED_NVENC_INC} (runtime dlopen only)")
else()
    target_compile_definitions(hwvideo PUBLIC HWVIDEO_HAVE_NVENC=0)
    message(STATUS "hwvideo: nv-codec-headers not found; NVENC / CUDA backends disabled")
endif()

if(UNIX AND NOT APPLE AND NOT ANDROID)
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
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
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

if(HWVIDEO_BUILD_TESTS)
    enable_testing()

    foreach(test_name
        test_bitstream
        test_geometry_and_choice
        test_resilient_encoder
        test_discovery_smoke
    )
        add_executable(${test_name} tests/${test_name}.cpp)
        target_link_libraries(${test_name} PRIVATE hwvideo::hwvideo)
        target_compile_features(${test_name} PRIVATE cxx_std_23)
        hwvideo_apply_flags(${test_name})
        add_test(NAME ${test_name} COMMAND ${test_name})
    endforeach()

    if(HWVIDEO_ENABLE_SANITIZERS)
        set_tests_properties(test_discovery_smoke PROPERTIES
            ENVIRONMENT "LSAN_OPTIONS=suppressions=${CMAKE_CURRENT_SOURCE_DIR}/tests/lsan.supp"
        )
    endif()

    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_FOUND)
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
        elseif(HWVIDEO_REQUIRE_Z3)
            message(FATAL_ERROR "HWVIDEO_REQUIRE_Z3=ON but Python z3 module is not available")
        endif()
    elseif(HWVIDEO_REQUIRE_Z3)
        message(FATAL_ERROR "HWVIDEO_REQUIRE_Z3=ON but Python3 interpreter is not available")
    endif()
endif()
