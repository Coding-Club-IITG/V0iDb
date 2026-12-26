add_library(vdb_lsm STATIC
    cascade.cpp
    lsm_index.cpp
    manifest.cpp
    merge.cpp
    query_plan.cpp
    recovery.cpp
    tombstones.cpp
    vacuum.cpp
)
add_library(vdb::lsm ALIAS vdb_lsm)
target_include_directories(vdb_lsm PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(vdb_lsm PUBLIC vdb_contracts vdb_sanitizers PRIVATE vdb_build_options vdb::internals vdb::formats)
