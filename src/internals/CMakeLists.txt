# Formats & Durability. The production adapter resolves against platform factories
# when a consumer uses the directory-based SegmentIO overloads.
add_library(vdb_formats STATIC
    fixed_arena.cpp
    meta_store.cpp
    binary_encoding.cpp
    segment_file.cpp
    segment_io.cpp
    segment_layout.cpp
    segment_aux.cpp
    segment_manifest.cpp
    segment_store.cpp
    segment_platform.cpp
)
add_library(vdb::formats ALIAS vdb_formats)
target_include_directories(vdb_formats PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vdb_formats PUBLIC vdb_contracts vdb_sanitizers PRIVATE vdb_build_options)

# Enable when the platform branch is available. This supplies the writer factory;
# MappedFile::open_readonly still requires the separate mapping implementation.
option(VDB_FORMATS_PLATFORM_WRITER "Connect the formats writer to vdb_internals" OFF)
if(VDB_FORMATS_PLATFORM_WRITER)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/platform/platform.h")
        message(FATAL_ERROR "The writer adapter requires platform/platform.h from the platform layer")
    endif()
    target_sources(vdb_formats PRIVATE writable_file_adapter.cpp)
    target_compile_definitions(vdb_formats PRIVATE VDB_FORMATS_PLATFORM_WRITER=1)
    # May be declared later in the root CMakeLists when the branches are combined.
    target_link_libraries(vdb_formats PRIVATE vdb::internals)
endif()
