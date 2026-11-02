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
