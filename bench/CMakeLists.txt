find_package(benchmark CONFIG QUIET)
if(NOT benchmark_FOUND)
    include(FetchContent)
    if(POLICY CMP0135)
        cmake_policy(SET CMP0135 NEW)
    endif()
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "Test Google Benchmark itself" FORCE)
    set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "Install Google Benchmark" FORCE)
    FetchContent_Declare(googlebenchmark
        URL https://github.com/google/benchmark/archive/refs/tags/v1.10.0.tar.gz
        URL_HASH SHA256=acc5c7c0fbed855c4aaa2d7c3c36fb82b0c15c28f4e151e3f679c2fc0aa404af
    )
    FetchContent_MakeAvailable(googlebenchmark)
endif()

add_executable(vdb_result_order_benchmark result_order_benchmark.cpp)
target_link_libraries(vdb_result_order_benchmark PRIVATE
    vdb_contracts vdb_build_options benchmark::benchmark_main)

add_executable(vdb_distance_benchmark distance_benchmark.cpp)
target_link_libraries(vdb_distance_benchmark PRIVATE
    vdb::internals vdb_build_options benchmark::benchmark_main)

find_package(Threads REQUIRED)
add_executable(vdb_lsm_benchmark lsm_benchmark.cpp)
target_include_directories(vdb_lsm_benchmark PRIVATE
    "${PROJECT_SOURCE_DIR}/tests/unit/lsm")
target_link_libraries(vdb_lsm_benchmark PRIVATE
    vdb::lsm vdb_build_options Threads::Threads benchmark::benchmark_main)
