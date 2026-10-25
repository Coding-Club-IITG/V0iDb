file(GLOB_RECURSE vdb_format_sources CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/include/*.hpp"
    "${PROJECT_SOURCE_DIR}/src/*.cpp"
    "${PROJECT_SOURCE_DIR}/tests/*.cpp"
    "${PROJECT_SOURCE_DIR}/bench/*.cpp"
)

find_program(VDB_CLANG_FORMAT NAMES clang-format-21 clang-format)
if(VDB_CLANG_FORMAT)
    add_custom_target(format
        COMMAND "${VDB_CLANG_FORMAT}" -i ${vdb_format_sources}
        VERBATIM)
    add_custom_target(format-check
        COMMAND "${VDB_CLANG_FORMAT}" --dry-run --Werror ${vdb_format_sources}
        VERBATIM)
endif()

find_program(VDB_CLANG_TIDY NAMES clang-tidy-21 clang-tidy)
if(VDB_CLANG_TIDY AND CMAKE_GENERATOR MATCHES "Ninja|Makefiles")
    set(vdb_analysis_sources ${vdb_format_sources})
    list(FILTER vdb_analysis_sources INCLUDE REGEX "\\.cpp$")
    if(NOT BUILD_TESTING)
        list(FILTER vdb_analysis_sources EXCLUDE REGEX "/tests/")
    endif()
    if(NOT VDB_BUILD_BENCHMARKS)
        list(FILTER vdb_analysis_sources EXCLUDE REGEX "/bench/")
    endif()
    add_custom_target(tidy
        COMMAND "${VDB_CLANG_TIDY}" -p "${PROJECT_BINARY_DIR}" ${vdb_analysis_sources}
        VERBATIM)
endif()
