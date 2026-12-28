add_library(vdb_static_clustering STATIC minibatch_kmeans.cpp)
add_library(vdb::static_clustering ALIAS vdb_static_clustering)
target_include_directories(vdb_static_clustering PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vdb_static_clustering
    PUBLIC vdb_contracts vdb_sanitizers
    PRIVATE vdb_build_options
)
# The distance interface is declared by vdb_contracts. Consumers must also link
# its implementation when available; the unit test supplies a scalar test double.

add_library(vdb_static_assign STATIC assign.cpp)
add_library(vdb::static_assign ALIAS vdb_static_assign)
target_include_directories(vdb_static_assign PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vdb_static_assign
    PUBLIC vdb_contracts vdb::routing vdb_sanitizers
    PRIVATE vdb_build_options
)

add_library(vdb_static_builder STATIC segment_builder.cpp)
add_library(vdb::static_builder ALIAS vdb_static_builder)
target_include_directories(vdb_static_builder PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vdb_static_builder
    PUBLIC vdb_contracts vdb_sanitizers
    PRIVATE vdb::api vdb::static_clustering vdb::static_assign vdb::formats vdb_build_options
)
