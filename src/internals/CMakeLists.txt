# Formats & Durability. The production adapter resolves against platform factories
# when a consumer uses the directory-based SegmentIO overloads.
add_library(vdb_formats STATIC
    fixed_arena.cpp
    meta_store.cpp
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
target_link_libraries(vdb_formats PUBLIC vdb_contracts vdb_sanitizers vdb::internals PRIVATE vdb_build_options)

# Connects the formats writer (WritableFile::create_new) to vdb_internals.
option(VDB_FORMATS_PLATFORM_WRITER "Connect the formats writer to vdb_internals" ON)
if(VDB_FORMATS_PLATFORM_WRITER)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/platform/platform.h")
        message(FATAL_ERROR "The writer adapter requires platform/platform.h from the platform layer")
    endif()
    target_sources(vdb_formats PRIVATE writable_file_adapter.cpp)
    target_compile_definitions(vdb_formats PRIVATE VDB_FORMATS_PLATFORM_WRITER=1)
endif()
