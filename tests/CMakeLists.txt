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

add_executable(vdb_internals_tests
    unit/internals/storage_platform_test.cpp
)
target_link_libraries(vdb_internals_tests
    PRIVATE
        vdb::internals
        vdb_build_options
        vdb_sanitizers
        GTest::gtest_main
)
gtest_discover_tests(vdb_internals_tests)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    add_test(NAME fixture_reproducibility
        COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/python/gen_fixtures.py" --check)
endif()
