cmake_minimum_required(VERSION 3.21)
project(vdb VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13)
    message(FATAL_ERROR "GCC 13 or newer is required")
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 17)
    message(FATAL_ERROR "Clang 17 or newer is required")
endif()

add_library(vdb_contracts INTERFACE)
add_library(vdb::contracts ALIAS vdb_contracts)
target_include_directories(vdb_contracts INTERFACE "${PROJECT_SOURCE_DIR}/include")
target_compile_features(vdb_contracts INTERFACE cxx_std_20)

add_library(vdb_build_options INTERFACE)
if(MSVC)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" AND MSVC_VERSION LESS 1930)
        message(FATAL_ERROR "MSVC 2022 or newer is required")
    endif()
    target_compile_options(vdb_build_options INTERFACE /W4 /WX /permissive- /fp:precise)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        target_compile_options(vdb_build_options INTERFACE /clang:-ffp-contract=off)
    endif()
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(vdb_build_options INTERFACE
        -Wall -Wextra -Wpedantic -Werror -fno-fast-math -ffp-contract=off)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        target_compile_options(vdb_build_options INTERFACE -march=x86-64-v2)
    endif()
endif()

include(cmake/Sanitizers.cmake)

add_library(vdb_api STATIC src/api/config.cpp)
add_library(vdb::api ALIAS vdb_api)
target_link_libraries(vdb_api PUBLIC vdb_contracts vdb_sanitizers PRIVATE vdb_build_options)

# In-place clustering (active segment): split, repair, hierarchy_patch and the shared state.
add_library(vdb_inplace STATIC
    src/clustering/inplace/active_state.cpp
    src/clustering/inplace/router.cpp
    src/clustering/inplace/hierarchy_patch.cpp
    src/clustering/inplace/split.cpp
    src/clustering/inplace/repair.cpp)
add_library(vdb::inplace ALIAS vdb_inplace)
target_include_directories(vdb_inplace PUBLIC "${PROJECT_SOURCE_DIR}/src/clustering/inplace")
target_link_libraries(vdb_inplace PUBLIC vdb_contracts vdb_sanitizers PRIVATE vdb_build_options)

add_library(vdb_internals STATIC
    src/internals/binary_encoding.cpp
    src/internals/mapped_file.cpp
    src/internals/vector_store.cpp
    src/internals/sift1m_io.cpp
    src/internals/platform/platform_posix.cpp
    src/internals/platform/platform_win32.cpp
    src/internals/distance.cpp
    src/internals/distance_ref.cpp
    src/internals/scan.cpp
)

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set_property(SOURCE src/internals/distance_ref.cpp
                 APPEND PROPERTY COMPILE_OPTIONS -fno-tree-vectorize)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set_property(SOURCE src/internals/distance_ref.cpp
                 APPEND PROPERTY COMPILE_OPTIONS -fno-vectorize -fno-slp-vectorize)
elseif(MSVC)
    set_property(SOURCE src/internals/distance_ref.cpp
                 APPEND PROPERTY COMPILE_OPTIONS /Qvec-)
endif()

add_library(vdb::internals ALIAS vdb_internals)
target_include_directories(vdb_internals PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(vdb_internals PUBLIC vdb_contracts vdb_sanitizers PRIVATE vdb_build_options)

option(VDB_PAGE_COUNTING "Enable deterministic 4KiB page-touch counting" ON)
if(VDB_PAGE_COUNTING)
    target_compile_definitions(vdb_internals PUBLIC VDB_PAGE_COUNTING)
endif()
# Report flags are compiler specific (GCC's are unknown to clang-tidy), so enable this only in a
# dedicated build tree, never in the tree whose compile_commands.json feeds the tidy target.
option(VDB_VECTORISATION_REPORT "Emit per-loop vectorisation reports for the kernels" OFF)
if(VDB_VECTORISATION_REPORT)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        set(vdb_vec_report_flags -fopt-info-vec-optimized -fopt-info-vec-missed)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set(vdb_vec_report_flags
            -Rpass=loop-vectorize -Rpass-missed=loop-vectorize -Rpass-analysis=loop-vectorize)
    elseif(MSVC)
        set(vdb_vec_report_flags /Qvec-report:2)
    else()
        message(WARNING "VDB_VECTORISATION_REPORT: no report flags for ${CMAKE_CXX_COMPILER_ID}")
        set(vdb_vec_report_flags "")
    endif()
    if(vdb_vec_report_flags)
        set_property(SOURCE src/internals/distance.cpp src/internals/scan.cpp
                     APPEND PROPERTY COMPILE_OPTIONS ${vdb_vec_report_flags})
    endif()
endif()

add_subdirectory(src/internals)
add_subdirectory(src/lsm)

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()

option(VDB_BUILD_BENCHMARKS "Build Google Benchmark executables" OFF)
if(VDB_BUILD_BENCHMARKS)
    if(NOT CMAKE_BUILD_TYPE STREQUAL "Release" OR NOT VDB_SANITIZER STREQUAL "none")
        message(FATAL_ERROR "Benchmarks require a Release build with VDB_SANITIZER=none")
    endif()
    add_subdirectory(bench)
endif()

include(cmake/DevTools.cmake)
