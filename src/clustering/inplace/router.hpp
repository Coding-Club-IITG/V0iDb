#pragma once

// Candidate postings for one vector.
//
// exhaustive: every posting, scored. This is the mode the repair-equivalence gate runs in
//             (design note section 7.1), so beam misses cannot masquerade as repair bugs.
// beam:       descent over the active segment's hierarchy. beam_descend below is a local
//             STAND-IN for routing::descend (static team).
//             It reads the same routing::HierarchyView and returns the same ordering, so the
//             swap is one call site.

#include "active_state.hpp"

#include "vdb/counters.hpp"

#include <cstddef>
#include <vector>

namespace vdb::inplace {

enum class RoutingMode { exhaustive, beam };

struct RoutingOptions {
    RoutingMode mode = RoutingMode::exhaustive;
    std::size_t beam = 16;
};

struct Scored {
    PostingId posting = invalid_posting;
    CentroidDistance distance = 0;
};

// Unique postings sorted by (distance, posting).
void route(const ActiveState& state, const std::uint8_t* x, const RoutingOptions& options,
           std::vector<Scored>& out, Counters& counters);

// Stand-in for routing::descend: unique leaves sorted by (distance, posting), at most `beam`.
void beam_descend(const routing::HierarchyView& hierarchy, const std::uint8_t* x, std::size_t beam,
                  std::vector<Scored>& out, Counters& counters);

// Adds posting p with its distance if it is missing, keeping the (distance, posting) order.
void ensure_candidate(const ActiveState& state, const std::uint8_t* x, PostingId p,
                      std::vector<Scored>& candidates, Counters& counters);

} // namespace vdb::inplace
