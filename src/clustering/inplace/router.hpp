#pragma once

// Candidate postings for one vector.
//
// exhaustive: every posting, scored. This is the mode the repair-equivalence gate runs in
//             (design note section 7.1), so beam misses cannot masquerade as repair bugs.
// beam: route_row selects production descent when linked and beam_descend otherwise.
// Insertion and repair both use this adapter. The old route and beam_descend entry
// points remain available for reference comparisons.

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

using Scored = routing::Candidate;

struct RouteResult {
    std::vector<routing::Candidate> candidates;
};

struct RoutingScratch {
    std::vector<std::uint8_t, detail::BlockAllocator<std::uint8_t>> query;
    std::vector<std::byte, detail::BlockAllocator<std::byte>> bytes;
    Counters counters{};
};

// Exported level zero is indexed by PostingId, including during staged repair.
struct RoutingView {
    const Hierarchy& hierarchy;
    std::size_t posting_count;
};

[[nodiscard]] Status prepare_scratch(RoutingView view, const RoutingOptions& options,
                                     std::span<RoutingScratch> slots);
[[nodiscard]] Status route_row(RoutingView view, VectorView input, const RoutingOptions& options,
                               RoutingScratch& slot, RouteResult& out);
[[nodiscard]] Status validate_route(std::span<const routing::Candidate> candidates,
                                    std::size_t posting_count);

// Work is charged even on error. Structural effects are applied by the publisher.
void add_work(Counters& total, const Counters& work) noexcept;

// Local reference implementation for differential tests. Unique postings sorted by (distance,
// posting).
void route(const ActiveState& state, const std::uint8_t* x, const RoutingOptions& options,
           std::vector<Scored>& out, Counters& counters);

// Stand-in for routing::descend: unique leaves sorted by (distance, posting), at most `beam`.
void beam_descend(const routing::HierarchyView& hierarchy, const std::uint8_t* x, std::size_t beam,
                  std::vector<Scored>& out, Counters& counters);

// Adds posting p with its distance if it is missing, keeping the (distance, posting) order.
void ensure_candidate(const ActiveState& state, const std::uint8_t* x, PostingId p,
                      std::vector<Scored>& candidates, Counters& counters);

} // namespace vdb::inplace
