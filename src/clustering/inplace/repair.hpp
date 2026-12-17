#pragma once

#include "inplace_state.hpp"
#include "split.hpp"
#include "vdb/counters.hpp"
#include "vdb/status.hpp"
#include "vdb/threading.hpp"
#include "vdb/types.hpp"

#include <vector>

namespace vdb::inplace {

// Repairs nearest-centroid tracking and posting overlap lists after a leaf split.
// Filters nearby postings, updates surviving rows in parallel, and rescores invalidated rows.
[[nodiscard]] Status repair_after_split(MutableSegmentState& state, const SplitResult& split,
                                        ExecutionContext& exec, Counters& counters);

// Triangle-inequality filter returning postings that might need overlap updates.
[[nodiscard]] StatusOr<std::vector<PostingId>>
filter_candidate_postings(const MutableSegmentState& state, const SplitResult& split,
                          Counters& counters);

} // namespace vdb::inplace
