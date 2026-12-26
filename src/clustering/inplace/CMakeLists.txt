# In-place clustering (active segment): shared state, routing stand-in,
# split/repair/hierarchy_patch, nearest_index, finalize, and insert-side modules.
# Added after src/internals in the root CMakeLists.txt so vdb::formats is available.
add_library(vdb_inplace STATIC
    active_state.cpp
    router.cpp
    hierarchy_patch.cpp
    split.cpp
    repair.cpp
    nearest_index.cpp
    finalize.cpp
)
add_library(vdb::inplace ALIAS vdb_inplace)
target_include_directories(vdb_inplace PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(vdb_inplace
    PUBLIC
        vdb_contracts
        vdb_sanitizers
        vdb::formats
    PRIVATE
        vdb::api
        vdb_build_options
)

# Insert-side entry points: automatically compiled into vdb_inplace once present.
option(VDB_INPLACE_INSERT_MODULES
    "Compile mutable_segment.cpp and insert.cpp into vdb_inplace when present" ON)
if(VDB_INPLACE_INSERT_MODULES)
    foreach(_inplace_src IN ITEMS mutable_segment.cpp insert.cpp)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_inplace_src}")
            target_sources(vdb_inplace PRIVATE "${_inplace_src}")
        else()
            message(STATUS "vdb_inplace: ${_inplace_src} not present yet; skipping")
        endif()
    endforeach()
endif()

# Connects to the static team's read-only routing::descend once vdb::routing is available.
if(TARGET vdb::routing)
    target_link_libraries(vdb_inplace PUBLIC vdb::routing)
    target_compile_definitions(vdb_inplace PRIVATE VDB_INPLACE_HAS_ROUTING=1)
endif()
