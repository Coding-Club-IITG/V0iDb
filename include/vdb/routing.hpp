#pragma once

#include "vdb/counters.hpp"
#include "vdb/status.hpp"
#include "vdb/types.hpp"

#include <cstddef>
#include <span>

namespace vdb::routing {

// Borrowed from SegmentRead. Routing overlap allows children to have multiple parents.
struct HierarchyView {
    CentroidBlock centroids;
    CsrView<NodeId> children;
    std::span<const PostingId> leaf_postings; // invalid_posting for internal nodes.
    NodeId root = 0;
};

struct Candidate {
    PostingId posting = 0;
    CentroidDistance distance = 0;
};

StatusOr<std::size_t> scratch_bytes(const HierarchyView& hierarchy, std::size_t beam);
// Allocation-free. Requires beam > 0, out.size() >= beam, and 64-byte-aligned scratch.
// Returns unique leaves ordered by (distance, posting). Undersized buffers return invalid_argument.
StatusOr<std::size_t> descend(const HierarchyView& hierarchy, VectorView query, std::size_t beam,
                              std::span<Candidate> out, std::span<std::byte> scratch,
                              Counters& counters);

} // namespace vdb::routing
