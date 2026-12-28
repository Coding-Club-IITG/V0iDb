add_library(vdb_routing STATIC
    centroid_index.cpp
    descent.cpp
    hierarchy_build.cpp
)
add_library(vdb::routing ALIAS vdb_routing)
target_include_directories(vdb_routing PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vdb_routing
    PUBLIC vdb_contracts vdb::internals vdb_sanitizers
    PRIVATE vdb_build_options
)
