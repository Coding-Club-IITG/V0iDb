#pragma once

#include "vdb/counters.hpp"
#include "vdb/status.hpp"
#include "vdb/storage.hpp"
#include "vdb/threading.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace vdb::clustering {

// Internal fitting controls, following the reference mini-batch schedule.
struct KMeansOptions {
    std::uint32_t centroid_count = 0;
    // Sampled rows per fitting step, not the parallel execution grain.
    std::size_t batch_size = 262144;
    // Number of sampled batch steps. Zero selects one sampled epoch:
    // ceil(N / min(batch_size, N)) steps. No convergence test.
    std::uint32_t max_iterations = 0;
    // NumPy RandomState's scalar seed is restricted to [0, 2^32 - 1].
    std::uint64_t seed = 0;
};

struct KMeansResult {
    // Owned, row-major centroid_count * stride floats. The tail after dimension
    // in each row is zero. centroid_count is cluster_counts.size().
    std::vector<float> centroids;
    std::uint32_t dimension = 0;
    std::uint32_t stride = 0;

    // Counts frozen during the last completed fitting pass, indexed by centroid
    // ID. If no epoch completes, these are initial uniform N/K estimates.
    // Refresh only between complete passes, never between batches. These are not
    // final posting memberships, nor counts newly computed by the last pass.
    std::vector<double> cluster_counts;
};

namespace detail {

struct KMeansUpdateState {
    // Actual sampled assignments accumulated across fitting steps. Empty means
    // no updates yet. Separate from the frozen population estimates used to score.
    std::vector<std::uint64_t> cumulative_counts;
};

// Accumulates assigned vectors in fixed 4096-row chunks, reduces in chunk order,
// and updates touched centers by c += (batch_count / cumulative_count) * (mean-c).
// Untouched centers and frozen cluster_counts stay unchanged. Returns this batch's
// counts for later pass accounting. Errors leave fitting and state unchanged.
[[nodiscard]] StatusOr<std::vector<std::uint64_t>>
update_minibatch_centroids(const VectorStore& vectors, std::span<const RowId> sampled_rows,
                           std::span<const PostingId> assignments, KMeansResult& fitting,
                           KMeansUpdateState& state, ExecutionContext& execution);

// Returns one centroid ID per sampled row, in the same order. Exhaustively
// scores squared L2 + Baseline::capacity_weight * (frozen_count - L) / L,
// with L = Baseline::target_posting_size. Exact score ties choose the lower ID.
// Leaves centroids and frozen counts unchanged; applies no hard capacity limit.
// Uses execution.background with fixed 4096-row chunks, disjoint output slices,
// and task-local counters reduced in chunk order after all started tasks join.
// Counts completed distance work, including work preceding a later read error.
[[nodiscard]] StatusOr<std::vector<PostingId>>
assign_minibatch(const VectorStore& vectors, std::span<const RowId> sampled_rows,
                 const KMeansResult& fitting, ExecutionContext& execution, Counters& counters);

// Continues random without reseeding. Returns min(batch_size, row_count) sorted,
// distinct row IDs, matching RandomState.choice(..., replace=False). Separate
// batches may contain the same rows. Does not read or change capacity counts.
[[nodiscard]] StatusOr<std::vector<RowId>>
sample_minibatch_rows(std::uint64_t row_count, std::size_t batch_size, std::mt19937& random);

// Seeds random and leaves it advanced past the initialization draws so fitting
// can continue the reference RNG stream. Chooses sorted input rows, with
// replacement only when K > N. No seed assignment is performed: counts are N/K.
// This helper initializes only; it does not run fitting or final assignment.
[[nodiscard]] StatusOr<KMeansResult> initialize_minibatch_kmeans(const VectorStore& vectors,
                                                                 const KMeansOptions& options,
                                                                 std::mt19937& random);

} // namespace detail

// Fits centroids from read-only vectors using the fixed Baseline capacity policy.
// Assignment uses frozen counts; parallel accumulation reduces in fixed order.
// An epoch is ceil(N / min(batch_size, N)) independently sampled batches, not
// guaranteed coverage of every row. At epoch boundaries, next-epoch counts are
// estimated as N * epoch_cluster_assignments / epoch_sampled_rows.
// Returns counts USED in the last completed epoch, not the refreshed estimates.
// A step limit may finish partway through a later epoch: its centroid updates
// are retained, while returned counts still come from the last completed epoch.
// No hard capacity limit is applied during static fitting.
// Records fitting work in counters (the caller supplies BuildCounters::fit).
// The result owns its storage and does not borrow the dataset.
[[nodiscard]] StatusOr<KMeansResult> fit_minibatch_kmeans(const VectorStore& vectors,
                                                          const KMeansOptions& options,
                                                          ExecutionContext& execution,
                                                          Counters& counters);

} // namespace vdb::clustering
