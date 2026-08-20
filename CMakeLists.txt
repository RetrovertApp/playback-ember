cmake_minimum_required(VERSION 3.16)

project(playback_ember LANGUAGES C)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(PlaybackPlugin)

add_subdirectory(external/zstd)

set(EMBER_RUNTIME_SOURCES
    src/ember_eir_interp.c
    src/ember_eir_jit_rt.c
    src/ember_eir_validate.c
    src/ember_player_eir.c
    src/ember_reader.c
)

# Ember's native JIT uses the Unix ABI. Windows builds retain the portable C
# interpreter; x86-64 and AArch64 Unix builds use their native JIT backend.
if(WIN32)
    add_compile_definitions(EMBER_DISABLE_EIR_JIT)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
    list(APPEND EMBER_RUNTIME_SOURCES src/ember_eir_jit_a64.c)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    list(APPEND EMBER_RUNTIME_SOURCES src/ember_eir_jit.c)
else()
    add_compile_definitions(EMBER_DISABLE_EIR_JIT)
endif()

add_library(ember_runtime STATIC ${EMBER_RUNTIME_SOURCES})
target_include_directories(ember_runtime PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(ember_runtime PUBLIC c_std_11)
target_link_libraries(ember_runtime PUBLIC zstd_decompress)
set_target_properties(ember_runtime PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(NOT WIN32)
    find_package(Threads REQUIRED)
    target_link_libraries(ember_runtime PUBLIC Threads::Threads m)
endif()

if(NOT MSVC)
    set_source_files_properties(src/ember_eir_jit_rt.c PROPERTIES COMPILE_OPTIONS -fno-builtin-fmod)
else()
    target_compile_options(ember_runtime PRIVATE /std:c11 /Zc:__STDC__)
    target_compile_definitions(ember_runtime PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

add_library(ember_playback SHARED ember_plugin.c)
target_link_libraries(ember_playback PRIVATE ember_runtime)
target_compile_features(ember_playback PRIVATE c_std_11)
rv_set_plugin_properties(ember_playback)

if(MSVC)
    target_compile_options(ember_playback PRIVATE /std:c11 /Zc:__STDC__)
endif()
