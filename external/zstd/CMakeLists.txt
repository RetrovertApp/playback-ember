add_library(zstd_decompress STATIC
    common/debug.c
    common/entropy_common.c
    common/error_private.c
    common/fse_decompress.c
    common/pool.c
    common/threading.c
    common/xxhash.c
    common/zstd_common.c
    decompress/huf_decompress.c
    decompress/zstd_ddict.c
    decompress/zstd_decompress.c
    decompress/zstd_decompress_block.c
)

target_include_directories(zstd_decompress PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_compile_definitions(zstd_decompress PRIVATE ZSTD_DISABLE_ASM)
set_target_properties(zstd_decompress PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(MSVC)
    target_compile_definitions(zstd_decompress PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

if(COMMAND suppress_external_warnings)
    suppress_external_warnings(zstd_decompress)
endif()
