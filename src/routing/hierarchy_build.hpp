#pragma once

#include "centroid_index.hpp"
#include "vdb/threading.hpp"

#include <cstdint>
#include <vector>

namespace vdb::routing {

struct BuiltHierarchyLevel {
    std::vector<float> centroids;
    std::vector<std::uint64_t> owned_offsets{0};
    std::vector<NodeId> owned_children;
    std::vector<std::uint64_t> overlap_offsets;
    std::vector<NodeId> overlap_children;

    [[nodiscard]] HierarchyLevelView view(CentroidBlock children) const;
};

// Builds the levels above the supplied leaf block, from its parents up to one root.
// The caller uses the original block for level zero. One leaf needs no upper levels.
[[nodiscard]] StatusOr<std::vector<BuiltHierarchyLevel>>
build_hierarchy(CentroidBlock leaves, const CentroidIndexOptions& options,
                ExecutionContext& execution, Counters& counters);

} // namespace vdb::routing
