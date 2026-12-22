#pragma once

// Posting split (design note section 4, steps 1-2) and the split -> patch -> repair sequence.
//
// two_means: deterministic 2-means over the owned rows. Seed from the split counter, k-means++
// choice of the second seed, Lloyd iterations with ties to child a, then centroids recomputed
// EXACTLY from integer sums (bit-identical on every compiler) and exact radii.
// Inseparable rows (all identical) leave the posting oversized: the cap is soft.

#include "active_state.hpp"
#include "repair.hpp"

#include "vdb/counters.hpp"
#include "vdb/status.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace vdb::inplace {

struct TwoMeans {
    bool separated = false;
    std::vector<RowId> a_rows; // sorted
    std::vector<RowId> b_rows; // sorted
    std::vector<float> a_centroid;
    std::vector<float> b_centroid;
    CentroidDistance a_radius_sq = 0;
    CentroidDistance b_radius_sq = 0;
};

TwoMeans two_means(const ActiveState& state, std::span<const RowId> rows, std::uint64_t seed,
                   Counters& counters);

// Exact mean of rows as float: integer sums, one double division, one rounding.
std::vector<float> exact_mean(const ActiveState& state, std::span<const RowId> rows);

struct SplitOptions {
    RepairOptions repair;
    bool allow_recursive = true; // a child still over the cap splits again, once per pass
};

struct SplitReport {
    std::size_t splits = 0;
    std::size_t recursive_splits = 0;
    std::size_t soft_cap_leaves = 0;
    std::vector<RepairStats> repairs;
};

// True when owned(p) exceeds the split threshold and the soft-cap back-off.
bool needs_split(const ActiveState& state, PostingId p) noexcept;

// Splits p (whatever its size), patches the hierarchy and repairs membership.
// Called by insert when needs_split(); tests call it directly to force splits.
[[nodiscard]] Status split_and_repair(ActiveState& state, PostingId p, const SplitOptions& options,
                                      SplitReport& report, Counters& counters);

} // namespace vdb::inplace
