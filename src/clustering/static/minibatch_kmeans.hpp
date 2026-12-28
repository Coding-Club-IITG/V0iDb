#pragma once

#include "vdb/config.hpp"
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
    // Number of sampled batch steps. Zero runs `epochs` complete sampled epochs of
    // ceil(N / min(batch_size, N)) steps each. No convergence test.
    std::uint32_t max_iterations = 0;
    // Used only when max_iterations is zero. The first epoch scores with uniform
    // counts, so the capacity penalty needs at least two epochs to affect fitting.
    std::uint32_t epochs = 1;
    // NumPy RandomState's scalar seed is restricted to [0, 2^32 - 1].
    std::uint64_t seed = 0;
    // Lambda in the capacity score, in the units of the squared distances.
    double capacity_weight = Baseline::capacity_weight;
    // Share of the newly observed counts taken at each epoch boundary, in (0, 1].
    // One replaces the old counts outright, which makes posting sizes oscillate.
    double count_blend = 0.25;
};

struct KMeansResult {
    // Owned, row-major centroid_count * stride floats. The tail after dimension
    // in each row is zero. centroid_count is cluster_counts.size().
    std::vector<float> centroids;
    std::uint32_t dimension = 0;
    std::uint32_t stride = 0;

    // Population estimates indexed by centroid ID, for scoring the assignment that
    // follows. They include the last completed epoch's observed counts. If no epoch
    // completes, these are the initial uniform N/K estimates. Refreshed only between
    // epochs, never between batches. These are not final posting memberships.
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
// scores squared L2 + capacity_weight * (frozen_count - L) / L,
// with L = Baseline::target_posting_size. Exact score ties choose the lower ID.
// Leaves centroids and frozen counts unchanged; applies no hard capacity limit.
// Uses execution.background with fixed 4096-row chunks, disjoint output slices,
// and task-local counters reduced in chunk order after all started tasks join.
// Counts completed distance work, including work preceding a later read error.
[[nodiscard]] StatusOr<std::vector<PostingId>>
assign_minibatch(const VectorStore& vectors, std::span<const RowId> sampled_rows,
                 const KMeansResult& fitting, ExecutionContext& execution, Counters& counters,
                 double capacity_weight = Baseline::capacity_weight);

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

// Returns Baseline::capacity_weight in raw squared-distance units. The baseline was
// measured on data with squared lengths near one, so on raw uint8 vectors it is far
// smaller than any distance. This multiplies it by half the mean squared distance to
// the dataset mean. The half is empirical: the full value overshoots and leaves
// postings empty. Integer sums make the result independent of the thread count.
[[nodiscard]] StatusOr<double> scaled_capacity_weight(const VectorStore& vectors,
                                                      ExecutionContext& execution);

// Fits centroids from read-only vectors using a soft capacity penalty.
// Assignment uses frozen counts; parallel accumulation reduces in fixed order.
// An epoch is ceil(N / min(batch_size, N)) independently sampled batches, not
// guaranteed coverage of every row. At each epoch boundary the frozen counts become
// (1 - count_blend) * frozen + count_blend * observed, where observed is
// N * epoch_cluster_assignments / epoch_sampled_rows.
// Returns the counts refreshed after the last completed epoch. A step limit may
// finish partway through a later epoch: its centroid updates are retained, but its
// partial counts are not.
// No hard capacity limit is applied during static fitting.
// Records fitting work in counters (the caller supplies BuildCounters::fit).
// The result owns its storage and does not borrow the dataset.
[[nodiscard]] StatusOr<KMeansResult> fit_minibatch_kmeans(const VectorStore& vectors,
                                                          const KMeansOptions& options,
                                                          ExecutionContext& execution,
                                                          Counters& counters);

} // namespace vdb::clustering
