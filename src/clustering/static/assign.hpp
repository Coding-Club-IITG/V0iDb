#pragma once

#include "minibatch_kmeans.hpp"
#include "vdb/config.hpp"
#include "vdb/counters.hpp"
#include "vdb/routing.hpp"
#include "vdb/status.hpp"
#include "vdb/storage.hpp"
#include "vdb/threading.hpp"
#include "vdb/types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vdb::clustering {

inline constexpr std::size_t assignment_grain = 4096;
inline constexpr std::size_t retained_candidate_count = 8;

struct AssignOptions {
    // Two-stage CentroidIndex build parameters (used by the default assign_vectors overload).
    std::uint32_t branching_factor = 16;
    std::uint32_t index_max_iterations = 10;
    std::uint64_t seed = 0;
    std::uint32_t probes = Baseline::assignment_probes;

    // Capacity-aware scoring and overlap policy (defaults match vdb::Baseline).
    std::uint32_t target_posting_size = Baseline::target_posting_size;
    float capacity_weight = Baseline::capacity_weight;
    float overlap_tolerance = Baseline::overlap_tolerance;
};

// Optional hook for deterministic testing or alternative candidate selectors.
// Implementations must be thread-safe for concurrent calls across 4,096-row chunks
// using distinct scratch buffers and task-local counters.
// Each call writes unique leaf postings with finite nonnegative squared L2 distances
// into `out` (at most `out.size()` entries) and returns the number written.
class CandidateSelector {
  public:
    virtual ~CandidateSelector() = default;
    [[nodiscard]] virtual std::size_t max_candidates() const noexcept = 0;
    [[nodiscard]] virtual std::size_t scratch_bytes() const noexcept = 0;
    [[nodiscard]] virtual StatusOr<std::size_t> select(RowId row, VectorView query,
                                                       std::span<routing::Candidate> out,
                                                       std::span<std::byte> scratch,
                                                       Counters& counters) const = 0;
};

struct AssignmentResult {
    std::size_t row_count = 0;
    std::size_t posting_count = 0;

    // Per-row outputs (length == row_count).
    std::vector<PostingId> owners;    // Capacity-penalized winner (exactly one per row).
    std::vector<PostingId> nearest;   // Geometrically nearest candidate.
    std::vector<CentroidDistance> d1; // Nearest candidate squared L2 distance.
    // Second-nearest candidate squared L2 distance; +infinity when <2 candidates exist.
    std::vector<CentroidDistance> d2;

    // Nearest retained geometric candidates (at most retained_candidate_count == 8),
    // ordered by (distance, posting). Owner is included if within the nearest 8.
    std::vector<std::uint8_t> retained_counts;
    std::vector<routing::Candidate> retained_candidates;

    // SegmentIO-ready owned posting CSR: posting_count + 1 offsets, row_count entries.
    // Entries within each posting are sorted ascending by RowId, unique, covering [0, row_count).
    std::vector<std::uint64_t> owned_offsets;
    std::vector<RowId> owned_entries;

    // SegmentIO-ready overlap CSR: posting_count + 1 offsets; parallel row and squared-distance
    // arrays of equal length. Entries within each posting are sorted ascending by RowId,
    // unique, and exclude that posting's own owned rows.
    std::vector<std::uint64_t> overlap_offsets;
    std::vector<RowId> overlap_rows;
    std::vector<CentroidDistance> overlap_distances;

    [[nodiscard]] CsrView<RowId> owned_csr() const noexcept {
        return {owned_offsets, owned_entries};
    }

    [[nodiscard]] CsrView<RowId> overlap_rows_csr() const noexcept {
        return {overlap_offsets, overlap_rows};
    }

    [[nodiscard]] std::span<const routing::Candidate> retained_for(RowId row) const noexcept {
        const auto base = static_cast<std::size_t>(row) * retained_candidate_count;
        return std::span<const routing::Candidate>(retained_candidates)
            .subspan(base, retained_counts[row]);
    }
};

// Assigns every vector to one owner posting and computes overlap memberships using a two-stage
// vdb::routing::CentroidIndex built over `fitting.centroids` (which must not be mutated during
// assignment). CentroidIndex::build() distance counts accumulate into `counters` (the caller
// supplies BuildCounters::assign). Radii computation and empty-posting rejection are deferred
// to segment building (Part 4).
//
// Scoring uses frozen `fitting.cluster_counts`:
//   score(x, c) = d_sq(x, c) + capacity_weight * (frozen_count[c] - L) / L
// Exact ties choose the lower posting ID.
//
// Overlap checks non-owner entries among the nearest 8 geometric candidates (owner occupies a
// slot if it is among the nearest 8):
//   d_sq <= (1 + overlap_tolerance)^2 * d1_sq
// `counters.retained_candidates_exhausted` increments once per row when >8 candidates were
// returned and the 8th candidate satisfies the overlap threshold.
// `counters.boundary_checks` increments once per row with >=2 candidates.
// `counters.boundary_misses` increments once per row with >=2 candidates and owner != nearest.
[[nodiscard]] StatusOr<AssignmentResult>
assign_vectors(const VectorStore& vectors, const KMeansResult& fitting,
               const AssignOptions& options, ExecutionContext& execution, Counters& counters);

// Same assignment and overlap contract as above, using a caller-supplied CandidateSelector
// instead of building a CentroidIndex.
[[nodiscard]] StatusOr<AssignmentResult>
assign_vectors(const VectorStore& vectors, const KMeansResult& fitting,
               const AssignOptions& options, const CandidateSelector& selector,
               ExecutionContext& execution, Counters& counters);

} // namespace vdb::clustering
