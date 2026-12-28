find_package(GTest CONFIG QUIET)
if(NOT GTest_FOUND)
    include(FetchContent)
    if(POLICY CMP0135)
        cmake_policy(SET CMP0135 NEW)
    endif()
    set(BUILD_GMOCK OFF CACHE BOOL "Build Google Mock" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "Install GoogleTest" FORCE)
    if(MSVC)
        set(gtest_force_shared_crt ON CACHE BOOL "Use the shared MSVC runtime" FORCE)
    endif()
    FetchContent_Declare(googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.18.0.tar.gz
        URL_HASH SHA256=6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5
    )
    FetchContent_MakeAvailable(googletest)
endif()
include(GoogleTest)

file(GLOB public_headers CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/include/vdb/*.hpp")
set(header_checks)
foreach(header IN LISTS public_headers)
    get_filename_component(name "${header}" NAME)
    set(check "${CMAKE_CURRENT_BINARY_DIR}/headers/${name}.cpp")
    file(WRITE "${check}" "#include \"vdb/${name}\"\n")
    list(APPEND header_checks "${check}")
endforeach()
add_library(vdb_header_checks OBJECT ${header_checks})
target_link_libraries(vdb_header_checks PRIVATE vdb_contracts vdb_build_options)

add_executable(vdb_contract_tests unit/interfacing/contracts_test.cpp)
target_link_libraries(vdb_contract_tests PRIVATE vdb_api vdb_build_options GTest::gtest_main)
gtest_discover_tests(vdb_contract_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS unit)

add_executable(vdb_foundation_oracle differential/foundation_oracle.cpp)
target_link_libraries(vdb_foundation_oracle PRIVATE vdb_api vdb_build_options GTest::gtest_main)
target_compile_definitions(vdb_foundation_oracle PRIVATE
    VDB_FOUNDATION_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/foundation.vdbfixture")
gtest_discover_tests(vdb_foundation_oracle DISCOVERY_MODE PRE_TEST PROPERTIES LABELS differential)

find_package(Threads REQUIRED)
add_executable(vdb_inplace_tests
    unit/inplace/finalize_test.cpp
    unit/inplace/split_repair_test.cpp
    unit/inplace/support/inplace_support.cpp)
if(VDB_INPLACE_INSERT_MODULES)
    target_sources(vdb_inplace_tests PRIVATE
        unit/inplace/insert_test.cpp
        unit/inplace/mutable_segment_test.cpp)
endif()
target_include_directories(vdb_inplace_tests PRIVATE unit/inplace)
target_link_libraries(vdb_inplace_tests PRIVATE vdb_inplace vdb::formats vdb_build_options
    Threads::Threads GTest::gtest_main)
if(TARGET vdb::routing)
    target_link_libraries(vdb_inplace_tests PRIVATE vdb::routing)
    target_compile_definitions(vdb_inplace_tests PRIVATE VDB_INPLACE_CHECK_ROUTING)
endif()
gtest_discover_tests(vdb_inplace_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "unit;differential")

add_executable(vdb_internals_tests
    unit/internals/storage_platform_test.cpp
)
target_link_libraries(vdb_internals_tests
    PRIVATE
        vdb::internals
        vdb::formats
        vdb_build_options
        vdb_sanitizers
        GTest::gtest_main
)
gtest_discover_tests(vdb_internals_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS unit)

add_executable(vdb_vector_store_oracle differential/vector_store_oracle.cpp)
target_link_libraries(vdb_vector_store_oracle
    PRIVATE
        vdb::internals
        vdb::formats
        vdb_build_options
        vdb_sanitizers
        GTest::gtest_main
)
target_compile_definitions(vdb_vector_store_oracle PRIVATE
    VDB_VECTOR_STORE_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/vector_store")
gtest_discover_tests(vdb_vector_store_oracle DISCOVERY_MODE PRE_TEST PROPERTIES LABELS differential)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    add_test(NAME fixture_reproducibility
        COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/python/gen_fixtures.py" --check)
    add_test(NAME vector_store_fixture_reproducibility
        COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/python/gen_vector_store_fixture.py" --check)
    add_test(NAME lsm_fixture_reproducibility
        COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/python/gen_lsm_fixtures.py" --check)
endif()

# Unit tests for the FixedArena allocator
add_executable(vdb_arena_tests
    unit/internals/fixed_arena_test.cpp
    ${PROJECT_SOURCE_DIR}/src/internals/fixed_arena.cpp
)

target_include_directories(vdb_arena_tests PRIVATE
    ${PROJECT_SOURCE_DIR}/src/internals
)

target_link_libraries(vdb_arena_tests PRIVATE
    vdb_contracts
    vdb_build_options
    GTest::gtest_main
)

gtest_discover_tests(vdb_arena_tests
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS unit
)

# Unit tests for the owning CSR container
add_executable(vdb_csr_tests unit/internals/csr_array_test.cpp)
target_include_directories(vdb_csr_tests PRIVATE
    ${PROJECT_SOURCE_DIR}/src/internals
)
target_link_libraries(vdb_csr_tests PRIVATE
    vdb_contracts
    vdb_build_options
    GTest::gtest_main
)
gtest_discover_tests(vdb_csr_tests
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS unit
)

# Unit tests for optional metadata storage
add_executable(vdb_meta_store_tests
    unit/internals/meta_store_test.cpp
    ${PROJECT_SOURCE_DIR}/src/internals/meta_store.cpp
)
target_include_directories(vdb_meta_store_tests PRIVATE
    ${PROJECT_SOURCE_DIR}/src/internals
)
target_link_libraries(vdb_meta_store_tests PRIVATE
    vdb_contracts
    vdb_build_options
    GTest::gtest_main
)
gtest_discover_tests(vdb_meta_store_tests
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS unit
)

# Writer-side SegmentIO input validation
add_executable(vdb_segment_io_tests
    unit/internals/segment_io_test.cpp
    ${PROJECT_SOURCE_DIR}/src/internals/segment_io.cpp
)
target_include_directories(vdb_segment_io_tests PRIVATE
    ${PROJECT_SOURCE_DIR}/src/internals
)
target_link_libraries(vdb_segment_io_tests PRIVATE
    vdb_contracts
    vdb_build_options
    GTest::gtest_main
)
gtest_discover_tests(vdb_segment_io_tests
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS unit
)

# Portable numeric encoding and CRC-32C
add_executable(vdb_binary_encoding_tests
    unit/internals/binary_encoding_test.cpp
    ${PROJECT_SOURCE_DIR}/src/internals/binary_encoding.cpp
)
target_include_directories(vdb_binary_encoding_tests PRIVATE
    ${PROJECT_SOURCE_DIR}/src/internals
)
target_link_libraries(vdb_binary_encoding_tests PRIVATE
    vdb_contracts
    vdb_build_options
    GTest::gtest_main
)
gtest_discover_tests(vdb_binary_encoding_tests
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS unit
)

# Binary segment-file reading, writing, and error handling
add_executable(vdb_segment_file_tests
    unit/internals/segment_file_test.cpp
    ${PROJECT_SOURCE_DIR}/src/internals/segment_file.cpp
    ${PROJECT_SOURCE_DIR}/src/internals/binary_encoding.cpp
)
target_include_directories(vdb_segment_file_tests PRIVATE
    ${PROJECT_SOURCE_DIR}/src/internals
)
target_link_libraries(vdb_segment_file_tests PRIVATE
    vdb_contracts
    vdb_build_options
    GTest::gtest_main
)
gtest_discover_tests(vdb_segment_file_tests
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS unit
)

add_executable(vdb_segment_layout_tests
    unit/internals/segment_layout_test.cpp
    ${PROJECT_SOURCE_DIR}/src/internals/segment_layout.cpp
    ${PROJECT_SOURCE_DIR}/src/internals/segment_io.cpp
    ${PROJECT_SOURCE_DIR}/src/internals/segment_file.cpp
    ${PROJECT_SOURCE_DIR}/src/internals/binary_encoding.cpp
)
target_include_directories(vdb_segment_layout_tests PRIVATE ${PROJECT_SOURCE_DIR}/src/internals)
target_link_libraries(vdb_segment_layout_tests PRIVATE
    vdb_contracts vdb_build_options GTest::gtest_main)
gtest_discover_tests(vdb_segment_layout_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS unit)

add_executable(vdb_segment_store_tests unit/internals/segment_store_test.cpp)
target_link_libraries(vdb_segment_store_tests PRIVATE vdb_formats vdb_build_options GTest::gtest_main)
gtest_discover_tests(vdb_segment_store_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS unit)

add_executable(vdb_kernels_tests unit/internals/kernels_test.cpp)
target_link_libraries(vdb_kernels_tests
    PRIVATE
        vdb::internals
        vdb_build_options
        vdb_sanitizers
        GTest::gtest_main
)
gtest_discover_tests(vdb_kernels_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS unit)

add_executable(vdb_cascade_tests unit/lsm/cascade_test.cpp)
target_link_libraries(vdb_cascade_tests
    PRIVATE
        vdb::lsm
        vdb_build_options
        vdb_sanitizers
        GTest::gtest_main
)
gtest_discover_tests(vdb_cascade_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "unit;differential")

add_executable(vdb_query_plan_tests unit/lsm/query_plan_test.cpp)
target_link_libraries(vdb_query_plan_tests
    PRIVATE
        vdb::lsm
        vdb_build_options
        vdb_sanitizers
        GTest::gtest_main
)
gtest_discover_tests(vdb_query_plan_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS unit)

add_executable(vdb_lsm_test_doubles_tests unit/lsm/lsm_test_doubles_test.cpp)
target_link_libraries(vdb_lsm_test_doubles_tests
    PRIVATE
        vdb::lsm
        vdb_build_options
        vdb_sanitizers
        Threads::Threads
        GTest::gtest_main
)
gtest_discover_tests(vdb_lsm_test_doubles_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS unit)

add_executable(vdb_lsm_manifest_tests unit/lsm/manifest_test.cpp)
target_include_directories(vdb_lsm_manifest_tests PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/tests/unit/lsm
)
target_link_libraries(vdb_lsm_manifest_tests
    PRIVATE
        vdb::lsm
        vdb::formats
        vdb_build_options
        vdb_sanitizers
        Threads::Threads
        GTest::gtest_main
)
gtest_discover_tests(vdb_lsm_manifest_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS unit)

add_executable(vdb_lsm_merge_tests unit/lsm/merge_test.cpp)
target_include_directories(vdb_lsm_merge_tests PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/tests/unit/lsm
)
target_link_libraries(vdb_lsm_merge_tests
    PRIVATE
        vdb::lsm
        vdb::formats
        vdb_build_options
        vdb_sanitizers
        Threads::Threads
        GTest::gtest_main
)
gtest_discover_tests(vdb_lsm_merge_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS unit)

add_executable(vdb_lsm_recovery_vacuum_tests unit/lsm/recovery_vacuum_test.cpp)
target_include_directories(vdb_lsm_recovery_vacuum_tests PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/tests/unit/lsm
)
target_link_libraries(vdb_lsm_recovery_vacuum_tests
    PRIVATE
        vdb::lsm
        vdb::formats
        vdb_build_options
        vdb_sanitizers
        Threads::Threads
        GTest::gtest_main
)
gtest_discover_tests(vdb_lsm_recovery_vacuum_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS unit)

add_executable(vdb_lsm_index_tests
    unit/lsm/lsm_index_test.cpp
    unit/lsm/lsm_tombstone_integration_test.cpp
)
target_link_libraries(vdb_lsm_index_tests
    PRIVATE
        vdb::lsm
        vdb_build_options
        vdb_sanitizers
        Threads::Threads
        GTest::gtest_main
)
gtest_discover_tests(vdb_lsm_index_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS unit)

add_executable(vdb_tombstone_tests unit/lsm/tombstones_test.cpp)
target_include_directories(vdb_tombstone_tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(vdb_tombstone_tests
    PRIVATE
        vdb::lsm
        vdb_build_options
        vdb_sanitizers
        Threads::Threads
        vdb::internals
        GTest::gtest_main
)
gtest_discover_tests(vdb_tombstone_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS unit)

add_executable(vdb_lsm_segment_read_test unit/lsm/lsm_segment_read_test.cpp)
target_link_libraries(vdb_lsm_segment_read_test
    PRIVATE
        vdb::formats
        vdb_build_options
        vdb_sanitizers
        GTest::gtest_main
)
target_compile_definitions(vdb_lsm_segment_read_test PRIVATE
    VDB_VECTOR_STORE_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/vector_store")
gtest_discover_tests(vdb_lsm_segment_read_test DISCOVERY_MODE PRE_TEST PROPERTIES LABELS unit)

add_executable(vdb_lsm_oracle differential/lsm_oracle.cpp)
target_include_directories(vdb_lsm_oracle PRIVATE unit/lsm)
target_link_libraries(vdb_lsm_oracle
    PRIVATE
        vdb::lsm
        vdb_build_options
        vdb_sanitizers
        Threads::Threads
        GTest::gtest_main
)
target_compile_definitions(vdb_lsm_oracle PRIVATE
    VDB_LSM_ORACLE_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/lsm_oracle.vdbfixture")
gtest_discover_tests(vdb_lsm_oracle DISCOVERY_MODE PRE_TEST PROPERTIES LABELS differential)

add_executable(vdb_lsm_inplace_integration_tests unit/lsm/lsm_inplace_integration_test.cpp)
target_include_directories(vdb_lsm_inplace_integration_tests PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/tests/unit/lsm
)
target_link_libraries(vdb_lsm_inplace_integration_tests
    PRIVATE
        vdb::lsm
        vdb::inplace
        vdb::formats
        vdb_build_options
        vdb_sanitizers
        Threads::Threads
        GTest::gtest_main
)
gtest_discover_tests(vdb_lsm_inplace_integration_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS unit)

# Isolated fitting tests: these substitutes are never linked into production.
find_package(Threads REQUIRED)
add_library(vdb_clustering_test_support STATIC support/static_clustering_test_support.cpp)
target_include_directories(vdb_clustering_test_support PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/support)
target_link_libraries(vdb_clustering_test_support
    PUBLIC vdb_contracts vdb_sanitizers Threads::Threads
    PRIVATE vdb_build_options)
add_executable(vdb_static_clustering_tests unit/static/minibatch_kmeans_test.cpp)
target_link_libraries(vdb_static_clustering_tests PRIVATE
    vdb_static_clustering vdb_clustering_test_support vdb_build_options GTest::gtest_main)
gtest_discover_tests(vdb_static_clustering_tests
    DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "unit;static_clustering")

add_executable(vdb_static_clustering_oracle differential/minibatch_kmeans_oracle.cpp)
target_link_libraries(vdb_static_clustering_oracle PRIVATE
    vdb_static_clustering vdb_clustering_test_support vdb_build_options GTest::gtest_main)
gtest_discover_tests(vdb_static_clustering_oracle
    DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "differential;static_clustering")

add_executable(vdb_routing_tests unit/routing/routing_test.cpp)
target_link_libraries(vdb_routing_tests PRIVATE
    vdb::routing vdb_build_options GTest::gtest_main)
gtest_discover_tests(vdb_routing_tests
    DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "unit;routing")

add_executable(vdb_routing_oracle differential/routing_oracle.cpp)
target_link_libraries(vdb_routing_oracle PRIVATE
    vdb::routing vdb_build_options Threads::Threads GTest::gtest_main)
gtest_discover_tests(vdb_routing_oracle
    DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "differential;routing")

add_executable(vdb_static_assign_tests unit/static/assign_test.cpp)
target_include_directories(vdb_static_assign_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/support)
target_link_libraries(vdb_static_assign_tests PRIVATE
    vdb::static_assign vdb_build_options Threads::Threads GTest::gtest_main)
gtest_discover_tests(vdb_static_assign_tests
    DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "unit;static_clustering;static_assign")

add_executable(vdb_static_assign_oracle differential/assign_oracle.cpp)
target_include_directories(vdb_static_assign_oracle PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/support)
target_link_libraries(vdb_static_assign_oracle PRIVATE
    vdb::static_assign vdb_build_options Threads::Threads GTest::gtest_main)
gtest_discover_tests(vdb_static_assign_oracle
    DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "differential;static_clustering;static_assign")

add_executable(vdb_static_pipeline_tests unit/static/static_pipeline_test.cpp)
target_include_directories(vdb_static_pipeline_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/support)
target_link_libraries(vdb_static_pipeline_tests PRIVATE
    vdb::static_clustering vdb::static_assign vdb::static_builder vdb::formats vdb_build_options
    Threads::Threads GTest::gtest_main)
gtest_discover_tests(vdb_static_pipeline_tests
    DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "unit;static_clustering;static_assign")
