#pragma once

#include "inplace_state.hpp"
#include "vdb/config.hpp"
#include "vdb/counters.hpp"
#include "vdb/status.hpp"
#include "vdb/storage.hpp"
#include "vdb/types.hpp"

#include <span>
#include <vector>

namespace vdb::inplace {

struct SplitResult {
    PostingId old_id = invalid_posting;
    PostingId left_id = invalid_posting;
    PostingId right_id = invalid_posting;
    std::vector<RowId> old_owned_rows;
    float left_radius = 0.0F;
    float right_radius = 0.0F;
};

// Splits target posting into two via deterministic 2-means.
// Reuses target for the left child and appends a new posting for the right child.
[[nodiscard]] StatusOr<SplitResult> split_posting(MutableSegmentState& state, PostingId target,
                                                  const Config& config, Counters& counters);

// Computes the exact mean centroid (zero-padded) and max unsquared Euclidean radius over owned.
[[nodiscard]] Status compute_centroid_and_radius(const VectorStore& vectors,
                                                 std::span<const RowId> owned,
                                                 std::span<float> centroid_out, float& radius_out,
                                                 Counters& counters);

} // namespace vdb::inplace
