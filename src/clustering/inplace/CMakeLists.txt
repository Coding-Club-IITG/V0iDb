# In-Place Restructuring Subsystem (Shridhar & Atin).
# Owns deterministic leaf splitting, incremental hierarchy patching, and 4-stage parallel repair.
add_library(vdb_inplace STATIC
    split.cpp
    hierarchy_patch.cpp
    repair.cpp
)
add_library(vdb::inplace ALIAS vdb_inplace)
target_include_directories(vdb_inplace PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vdb_inplace
    PUBLIC
        vdb_contracts
        vdb::formats
        vdb_sanitizers
    PRIVATE
        vdb_build_options
)

# Enable when vdb_routing and vdb_internals compute kernels are available in the parent build.
option(VDB_INPLACE_LINK_ROUTING "Link vdb_inplace against vdb::routing and vdb::internals" OFF)
if(VDB_INPLACE_LINK_ROUTING)
    target_link_libraries(vdb_inplace PUBLIC vdb::routing vdb::internals)
endif()
