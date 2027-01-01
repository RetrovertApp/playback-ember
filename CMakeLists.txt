cmake_minimum_required(VERSION 3.16)

project(playback_ember LANGUAGES C)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(PlaybackPlugin)

option(EMBER_JIT_ENABLE "Enable native EIR JIT on supported platforms (OFF uses the portable C interpreter)" ON)

# Architecture & JIT selection
set(EMBER_ARCH_A64 FALSE)
set(EMBER_ARCH_X64 FALSE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
    set(EMBER_ARCH_A64 TRUE)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    set(EMBER_ARCH_X64 TRUE)
endif()

# Native JIT targets System V AMD64 and AAPCS64 (Unix). Windows and other
# architectures automatically use the portable C reference interpreter.
set(_ember_jit_active OFF)
if(EMBER_JIT_ENABLE AND NOT WIN32 AND (EMBER_ARCH_X64 OR EMBER_ARCH_A64))
    set(_ember_jit_active ON)
endif()

if(_ember_jit_active AND EMBER_ARCH_A64)
    message(STATUS "Ember EIR backend: AArch64 native JIT + C interpreter")
elseif(_ember_jit_active AND EMBER_ARCH_X64)
    message(STATUS "Ember EIR backend: x86-64 native JIT + C interpreter")
else()
    message(STATUS "Ember EIR backend: portable C reference interpreter (JIT disabled)")
endif()

# Vendored minimal zstd decompressor (zero external dependencies)
add_subdirectory(external/zstd)

add_library(ember_player_warnings INTERFACE)
if(MSVC)
    target_compile_options(ember_player_warnings INTERFACE /W3 /wd4244 /wd4267)
    target_compile_definitions(ember_player_warnings INTERFACE _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(ember_player_warnings INTERFACE -Wall -Wextra)
endif()

set(_ember_sys_libs "")
if(NOT WIN32)
    find_package(Threads REQUIRED)
    list(APPEND _ember_sys_libs Threads::Threads m)
endif()

function(ember_player_add_lib name)
    cmake_parse_arguments(LIB "" "" "PUBLIC_INCLUDES;PRIVATE_INCLUDES;PUBLIC_LIBS;PRIVATE_LIBS;COMPILE_DEFS;COMPILE_OPTS;SOURCES" ${ARGN})
    add_library(${name} STATIC ${LIB_SOURCES})
    target_compile_features(${name} PUBLIC c_std_11)
    set_target_properties(${name} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    if(MSVC)
        target_compile_options(${name} PRIVATE /Zc:__STDC__)
    endif()
    if(LIB_PUBLIC_INCLUDES)
        target_include_directories(${name} PUBLIC ${LIB_PUBLIC_INCLUDES})
    endif()
    if(LIB_PRIVATE_INCLUDES)
        target_include_directories(${name} PRIVATE ${LIB_PRIVATE_INCLUDES})
    endif()
    if(LIB_COMPILE_DEFS)
        target_compile_definitions(${name} PRIVATE ${LIB_COMPILE_DEFS})
    endif()
    if(LIB_COMPILE_OPTS)
        target_compile_options(${name} PRIVATE ${LIB_COMPILE_OPTS})
    endif()
    target_link_libraries(${name}
        PUBLIC ${LIB_PUBLIC_LIBS}
        PRIVATE ${LIB_PRIVATE_LIBS} ember_player_warnings
    )
endfunction()

set(_ember_pub_inc ${CMAKE_CURRENT_SOURCE_DIR}/include)
set(_ember_src_inc ${CMAKE_CURRENT_SOURCE_DIR}/src)
set(_ember_eir_inc ${CMAKE_CURRENT_SOURCE_DIR}/src/eir)

set(_ember_jit_defs "")
if(NOT _ember_jit_active)
    list(APPEND _ember_jit_defs EMBER_JIT_ENABLE=0)
endif()

set(_ember_math_opts "")
if(NOT MSVC)
    list(APPEND _ember_math_opts -fno-builtin-fmod -ffp-contract=off)
endif()

# ---- Core pure-C Ember runtime libraries -------------------------------------

ember_player_add_lib(ember_log
    PUBLIC_INCLUDES ${_ember_pub_inc}
    PRIVATE_INCLUDES ${_ember_src_inc}
    SOURCES src/ember_log.c
)

ember_player_add_lib(ember_thread
    PUBLIC_INCLUDES ${_ember_pub_inc}
    PRIVATE_INCLUDES ${_ember_src_inc}
    PRIVATE_LIBS ${_ember_sys_libs}
    SOURCES src/ember_thread.c
)

ember_player_add_lib(ember_gsm
    PUBLIC_INCLUDES ${_ember_pub_inc}
    PRIVATE_INCLUDES ${_ember_src_inc}
    SOURCES src/ember_gsm.c
)

ember_player_add_lib(ember_pulsejet
    PUBLIC_INCLUDES ${_ember_pub_inc}
    PRIVATE_INCLUDES ${_ember_src_inc}
    PRIVATE_LIBS ${_ember_sys_libs}
    COMPILE_OPTS ${_ember_math_opts}
    SOURCES src/ember_pulsejet.c
)

ember_player_add_lib(ember_reader
    PUBLIC_INCLUDES ${_ember_pub_inc}
    PRIVATE_INCLUDES ${_ember_src_inc}
    PRIVATE_LIBS ember_log ember_zstd_decompress
    SOURCES src/ember_reader.c
)

ember_player_add_lib(ember_eir_validate
    PUBLIC_INCLUDES ${_ember_pub_inc} ${_ember_eir_inc}
    PRIVATE_INCLUDES ${_ember_src_inc}
    PRIVATE_LIBS ember_zstd_decompress
    SOURCES
        src/eir/ember_eir_cost.c
        src/eir/ember_eir_validate.c
        src/eir/ember_eir_validate_cfg.c
        src/eir/ember_eir_validate_val.c
        src/eir/ember_eir_validate_decode.c
        src/eir/ember_eir_wire_hdr.c
        src/eir/ember_eir_wire_unpack.c
)

ember_player_add_lib(ember_eir_mem
    PUBLIC_INCLUDES ${_ember_pub_inc} ${_ember_eir_inc}
    SOURCES src/eir/ember_eir_mem.c
)

ember_player_add_lib(ember_eir_interp
    PUBLIC_INCLUDES ${_ember_pub_inc} ${_ember_eir_inc}
    PRIVATE_INCLUDES ${_ember_src_inc}
    PUBLIC_LIBS ember_eir_validate ember_eir_mem ember_gsm ember_pulsejet ${_ember_sys_libs}
    COMPILE_OPTS ${_ember_math_opts}
    SOURCES
        src/eir/ember_eir_interp.c
        src/eir/ember_eir_interp_math.c
        src/eir/ember_eir_interp_call.c
        src/eir/ember_eir_interp_ops.c
)

set(_ember_player_backend_libs ember_eir_interp)

if(_ember_jit_active)
    if(NOT MSVC)
        set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/src/eir/ember_eir_jit_rt.c PROPERTIES
            COMPILE_OPTIONS "-fno-builtin-fmod;-ffp-contract=off")
    endif()
    ember_player_add_lib(ember_eir_jit_rt
        PUBLIC_INCLUDES ${_ember_pub_inc} ${_ember_eir_inc}
        PRIVATE_INCLUDES ${_ember_src_inc}
        PUBLIC_LIBS ember_eir_validate ember_eir_mem ember_gsm ember_pulsejet ember_thread ${_ember_sys_libs}
        SOURCES
            src/eir/ember_eir_jit_rt.c
            src/eir/ember_eir_jit_liveness.c
            src/eir/ember_eir_jit_ipra.c
            src/eir/ember_eir_jit_cfg.c
            src/eir/ember_eir_jit_licm.c
            src/eir/ember_eir_jit_regalloc.c
            src/eir/ember_eir_jit_regalloc_scan.c
            src/eir/ember_eir_jit_sched.c
            src/eir/ember_eir_jit_parallel.c
    )

    if(EMBER_ARCH_A64)
        ember_player_add_lib(ember_eir_jit_a64_helpers
            PUBLIC_INCLUDES ${_ember_pub_inc} ${_ember_eir_inc}
            SOURCES
                src/eir/ember_eir_jit_a64_slots.c
                src/eir/ember_eir_jit_a64_cmp.c
                src/eir/ember_eir_jit_a64_scalar.c
                src/eir/ember_eir_jit_a64_cast.c
                src/eir/ember_eir_jit_a64_vec.c
                src/eir/ember_eir_jit_a64_lane.c
                src/eir/ember_eir_jit_a64_mem_ctrl.c
                src/eir/ember_eir_jit_a64_call.c
                src/eir/ember_eir_jit_a64_math.c
        )
        ember_player_add_lib(ember_eir_jit
            PUBLIC_INCLUDES ${_ember_pub_inc} ${_ember_eir_inc}
            PUBLIC_LIBS ember_eir_jit_a64_helpers ember_eir_jit_rt
            SOURCES src/eir/ember_eir_jit_a64.c
        )
    elseif(EMBER_ARCH_X64)
        ember_player_add_lib(ember_eir_jit
            PUBLIC_INCLUDES ${_ember_pub_inc} ${_ember_eir_inc}
            PUBLIC_LIBS ember_eir_jit_rt
            SOURCES
                src/eir/ember_eir_jit_x64.c
                src/eir/ember_eir_jit_x64_slots.c
                src/eir/ember_eir_jit_x64_cmp.c
                src/eir/ember_eir_jit_x64_scalar.c
                src/eir/ember_eir_jit_x64_cast.c
                src/eir/ember_eir_jit_x64_vec.c
                src/eir/ember_eir_jit_x64_lane.c
                src/eir/ember_eir_jit_x64_mem_ctrl.c
                src/eir/ember_eir_jit_x64_call.c
                src/eir/ember_eir_jit_x64_math.c
                src/eir/ember_eir_jit_x64_stubs.c
        )
    endif()
    list(APPEND _ember_player_backend_libs ember_eir_jit)
endif()

ember_player_add_lib(ember_player_support
    PUBLIC_INCLUDES ${_ember_pub_inc}
    PRIVATE_INCLUDES ${_ember_src_inc}
    PUBLIC_LIBS ember_log ember_thread
    SOURCES
        src/ember_player_validate.c
        src/ember_gmdls.c
)

ember_player_add_lib(ember_player_eir
    PUBLIC_INCLUDES ${_ember_pub_inc}
    PRIVATE_INCLUDES ${_ember_src_inc} ${_ember_eir_inc}
    PRIVATE_LIBS ember_player_support ${_ember_player_backend_libs} ${_ember_sys_libs}
    COMPILE_DEFS ${_ember_jit_defs}
    SOURCES
        src/ember_bench.c
        src/ember_player_eir.c
        src/ember_player_ring.c
        src/ember_player_seek.c
        src/ember_player_backend.c
)

# ---- Retrovert playback plugin -----------------------------------------------

add_library(ember_playback SHARED ember_plugin.c)
target_include_directories(ember_playback PRIVATE ${_ember_src_inc})
target_link_libraries(ember_playback PRIVATE ember_player_eir ember_reader)
target_compile_features(ember_playback PRIVATE c_std_11)
rv_set_plugin_properties(ember_playback)

if(MSVC)
    target_compile_options(ember_playback PRIVATE /std:c11 /Zc:__STDC__)
endif()
