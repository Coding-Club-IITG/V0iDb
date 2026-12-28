#pragma once

// Incremental maintenance of the active segment's routing hierarchy (split-repair team).
//
// Leaves are postings. A leaf split re-places both children under their nearest parent,
// plus the second-nearest when it is within (1+delta) (routing overlap). An internal node
// with more than 2 * branching children splits by two-means over its children's centroids,
// recursively up to a new root. Internal centroids are frozen between their own splits,
// like posting centroids (Option A). routing::descend stays read-only: we only ever write
// the HierarchyView arrays it reads.

#include "active_state.hpp"

#include "vdb/counters.hpp"
#include "vdb/status.hpp"

namespace vdb::inplace {

// Creates root (level 1) -> leaf(first). Requires an empty hierarchy.
void hierarchy_init(ActiveState& state, PostingId first);

// Called after split installed children a (reusing the split slot) and b (new posting).
void hierarchy_on_split(ActiveState& state, PostingId a, PostingId b, Counters& counters);

// Patch a private hierarchy from staged child geometry without copying the posting table.
void hierarchy_on_split(ActiveState& working, PostingId a, PostingId b,
                        const std::vector<float>& center_a, const std::vector<float>& center_b,
                        std::size_t count, Counters& counters);

// Builds a hierarchy over every existing posting by attaching leaves one at a time.
// Bootstrap for a state loaded in bulk (stand-in for the static team's hierarchy_build).
void hierarchy_rebuild(ActiveState& state, Counters& counters);

// Rebuilds the level-based routing::HierarchyView arrays.
void hierarchy_export(ActiveState& state);

// Structural audit: parent/child mirror, levels, reachability of every posting, leaf centroids.
[[nodiscard]] Status hierarchy_check(const ActiveState& state);

} // namespace vdb::inplace
