#include "assign.hpp"

#include "centroid_index.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <vector>

namespace vdb::clustering {
namespace {

struct OverlapRecord {
    PostingId posting = 0;
    RowId row = 0;
    CentroidDistance distance = 0.0F;
};

struct AlignedScratch {
    std::unique_ptr<std::byte[]> storage;
    std::span<std::byte> view;

    explicit AlignedScratch(std::size_t bytes) {
        if (bytes == 0U) {
            return;
        }
        if (bytes > std::numeric_limits<std::size_t>::max() - block_alignment) {
            throw std::length_error("scratch buffer size overflows");
        }
        std::size_t space = bytes + block_alignment;
        storage = std::make_unique<std::byte[]>(space);
        void* ptr = storage.get();
        void* aligned = std::align(block_alignment, bytes, ptr, space);
        if (aligned == nullptr) {
            throw std::bad_alloc();
        }
        view = std::span<std::byte>(static_cast<std::byte*>(aligned), bytes);
    }
};

class CentroidIndexSelector final : public CandidateSelector {
  public:
    CentroidIndexSelector(const routing::CentroidIndex& index, std::size_t probes) noexcept
        : index_(index), probes_(probes) {}

    [[nodiscard]] std::size_t max_candidates() const noexcept override {
        return index_.max_probe_candidates(probes_);
    }

    [[nodiscard]] std::size_t scratch_bytes() const noexcept override {
        return index_.scratch_bytes(probes_);
    }

    [[nodiscard]] StatusOr<std::size_t> select(RowId /*row*/, VectorView query,
                                               std::span<routing::Candidate> out,
                                               std::span<std::byte> scratch,
                                               Counters& counters) const override {
        return index_.probe(query, probes_, out, scratch, counters);
    }

  private:
    const routing::CentroidIndex& index_;
    std::size_t probes_;
};

[[nodiscard]] constexpr bool candidate_less(const routing::Candidate& a,
                                            const routing::Candidate& b) noexcept {
    return a.distance < b.distance || (a.distance == b.distance && a.posting < b.posting);
}

Status add_counters(Counters& destination, const Counters& source) {
    constexpr std::uint64_t Counters::* fields[] = {&Counters::scan_distances,
                                                    &Counters::centroid_distances,
                                                    &Counters::pages_touched,
                                                    &Counters::vectors_scanned,
                                                    &Counters::postings_scanned,
                                                    &Counters::displaced_vectors,
                                                    &Counters::splits,
                                                    &Counters::repair_candidates,
                                                    &Counters::boundary_checks,
                                                    &Counters::boundary_misses,
                                                    &Counters::retained_candidates_exhausted};
    for (const auto field : fields) {
        if (source.*field > std::numeric_limits<std::uint64_t>::max() - destination.*field) {
            return Status(StatusCode::resource_exhausted, "assignment counter would overflow");
        }
    }
    for (const auto field : fields) {
        destination.*field += source.*field;
    }
    return {};
}

Status validate_inputs(const VectorStore& vectors, const KMeansResult& fitting,
                       const AssignOptions& options) {
    if (vectors.size() == 0U || vectors.size() > std::numeric_limits<RowId>::max()) {
        return Status(StatusCode::invalid_argument, "assignment requires 1 to 2^32-1 rows");
    }
    const auto dimension = vectors.dimension();
    if (dimension == 0U || dimension > max_dimension) {
        return Status(StatusCode::invalid_argument, "invalid assignment vector dimension");
    }
    const auto stride =
        ((dimension + dimension_multiple - 1U) / dimension_multiple) * dimension_multiple;
    if (vectors.stride() != stride) {
        return Status(StatusCode::invalid_argument, "assignment requires padded vector stride");
    }
    const auto count = fitting.cluster_counts.size();
    if (count == 0U || count > invalid_posting) {
        return Status(StatusCode::invalid_argument, "invalid fitting centroid count");
    }
    if (fitting.dimension != dimension || fitting.stride != stride ||
        count > std::vector<float>().max_size() / stride ||
        fitting.centroids.size() != count * static_cast<std::size_t>(stride)) {
        return Status(StatusCode::invalid_argument,
                      "fitting centroid shape does not match vectors");
    }
    for (std::size_t c = 0; c < count; ++c) {
        if (!std::isfinite(fitting.cluster_counts[c]) || fitting.cluster_counts[c] < 0.0) {
            return Status(StatusCode::invalid_argument,
                          "frozen counts must be finite and nonnegative");
        }
        for (std::uint32_t d = 0; d < stride; ++d) {
            const float value = fitting.centroids[c * stride + d];
            if (!std::isfinite(value) ||
                (d >= dimension && std::bit_cast<std::uint32_t>(value) != 0U)) {
                return Status(StatusCode::invalid_argument, "invalid centroid values or padding");
            }
        }
    }
    if (options.target_posting_size == 0U) {
        return Status(StatusCode::invalid_argument, "target_posting_size must be positive");
    }
    if (!std::isfinite(options.capacity_weight) || options.capacity_weight < 0.0F) {
        return Status(StatusCode::invalid_argument,
                      "capacity_weight must be finite and nonnegative");
    }
    if (!std::isfinite(options.overlap_tolerance) || options.overlap_tolerance < 0.0F) {
        return Status(StatusCode::invalid_argument,
                      "overlap_tolerance must be finite and nonnegative");
    }
    return {};
}

Status validate_and_sort_candidates(std::span<routing::Candidate> candidates,
                                    std::size_t posting_count, std::vector<PostingId>& seen_ids) {
    seen_ids.clear();
    for (auto& candidate : candidates) {
        if (candidate.posting >= posting_count) {
            return Status(StatusCode::failed_precondition, "candidate posting ID is out of range");
        }
        if (!std::isfinite(candidate.distance) || candidate.distance < 0.0F) {
            return Status(StatusCode::failed_precondition,
                          "candidate squared distance must be finite and nonnegative");
        }
        if (candidate.distance == 0.0F) {
            // Canonicalize -0.0F to +0.0F so negative zero never leaks into stored distances.
            candidate.distance = 0.0F;
        }
        seen_ids.push_back(candidate.posting);
    }
    if (seen_ids.size() > 1U) {
        std::sort(seen_ids.begin(), seen_ids.end());
        if (std::adjacent_find(seen_ids.begin(), seen_ids.end()) != seen_ids.end()) {
            return Status(StatusCode::failed_precondition, "duplicate candidate posting ID");
        }
    }
    if (!std::is_sorted(candidates.begin(), candidates.end(), candidate_less)) {
        std::sort(candidates.begin(), candidates.end(), candidate_less);
    }
    return {};
}

Status build_owned_csr(AssignmentResult& result) {
    const auto row_count = result.row_count;
    const auto posting_count = result.posting_count;
    result.owned_offsets.assign(posting_count + 1U, 0U);
    for (std::size_t row = 0; row < row_count; ++row) {
        ++result.owned_offsets[result.owners[row] + 1U];
    }
    for (std::size_t p = 0; p < posting_count; ++p) {
        result.owned_offsets[p + 1U] += result.owned_offsets[p];
    }
    result.owned_entries.resize(row_count);
    std::vector<std::uint64_t> cursor = result.owned_offsets;
    for (std::size_t row = 0; row < row_count; ++row) {
        const PostingId owner = result.owners[row];
        result.owned_entries[cursor[owner]++] = static_cast<RowId>(row);
    }
    return {};
}

Status build_overlap_csr(const std::vector<std::vector<OverlapRecord>>& chunk_overlaps,
                         AssignmentResult& result) {
    const auto posting_count = result.posting_count;
    result.overlap_offsets.assign(posting_count + 1U, 0U);
    std::uint64_t total_overlaps = 0U;
    for (const auto& chunk : chunk_overlaps) {
        for (const auto& rec : chunk) {
            if (total_overlaps == std::numeric_limits<std::uint64_t>::max()) {
                return Status(StatusCode::resource_exhausted, "overlap entry count overflows");
            }
            ++result.overlap_offsets[rec.posting + 1U];
            ++total_overlaps;
        }
    }
    for (std::size_t p = 0; p < posting_count; ++p) {
        result.overlap_offsets[p + 1U] += result.overlap_offsets[p];
    }
    if (total_overlaps > result.overlap_rows.max_size() ||
        total_overlaps > result.overlap_distances.max_size()) {
        return Status(StatusCode::resource_exhausted, "overlap storage is too large");
    }
    result.overlap_rows.resize(static_cast<std::size_t>(total_overlaps));
    result.overlap_distances.resize(static_cast<std::size_t>(total_overlaps));
    std::vector<std::uint64_t> cursor = result.overlap_offsets;
    for (const auto& chunk : chunk_overlaps) {
        for (const auto& rec : chunk) {
            const auto pos = static_cast<std::size_t>(cursor[rec.posting]++);
            result.overlap_rows[pos] = rec.row;
            result.overlap_distances[pos] = rec.distance;
        }
    }
    return {};
}

} // namespace

StatusOr<AssignmentResult> assign_vectors(const VectorStore& vectors, const KMeansResult& fitting,
                                          const AssignOptions& options,
                                          const CandidateSelector& selector,
                                          ExecutionContext& execution, Counters& counters) {
    if (const Status status = validate_inputs(vectors, fitting, options); !status.ok()) {
        return status;
    }
    const std::size_t max_candidates = selector.max_candidates();
    if (max_candidates == 0U) {
        return Status(StatusCode::invalid_argument, "candidate selector max_candidates must be >0");
    }
    const std::size_t row_count = static_cast<std::size_t>(vectors.size());
    const std::size_t posting_count = fitting.cluster_counts.size();
    const std::uint32_t dimension = fitting.dimension;
    const std::uint32_t stride = fitting.stride;
    if (row_count > std::vector<routing::Candidate>().max_size() / retained_candidate_count) {
        return Status(StatusCode::resource_exhausted, "retained candidate storage is too large");
    }

    try {
        std::vector<double> penalties(posting_count);
        const auto target = static_cast<double>(options.target_posting_size);
        const auto weight = static_cast<double>(options.capacity_weight);
        for (std::size_t c = 0; c < posting_count; ++c) {
            penalties[c] = weight * ((fitting.cluster_counts[c] - target) / target);
            if (!std::isfinite(penalties[c])) {
                return Status(StatusCode::invalid_argument, "capacity penalty overflows");
            }
        }
        const double overlap_factor = 1.0 + static_cast<double>(options.overlap_tolerance);
        const double overlap_scale = overlap_factor * overlap_factor;

        AssignmentResult result;
        result.row_count = row_count;
        result.posting_count = posting_count;
        result.owners.resize(row_count);
        result.nearest.resize(row_count);
        result.d1.resize(row_count);
        result.d2.resize(row_count, std::numeric_limits<CentroidDistance>::infinity());
        result.retained_counts.resize(row_count);
        result.retained_candidates.resize(row_count * retained_candidate_count);

        const std::size_t chunk_count = 1U + (row_count - 1U) / assignment_grain;
        std::vector<Counters> chunk_counters(chunk_count);
        std::vector<std::vector<OverlapRecord>> chunk_overlaps(chunk_count);
        const std::size_t scratch_size = selector.scratch_bytes();

        const Status parallel_status = execution.background.parallel_for(
            row_count, assignment_grain,
            [&](std::size_t begin, std::size_t end, std::size_t chunk_index) -> Status {
                try {
                    auto& local_counters = chunk_counters[chunk_index];
                    auto& local_overlaps = chunk_overlaps[chunk_index];
                    std::vector<routing::Candidate> candidate_buf(max_candidates);
                    std::vector<PostingId> seen_ids;
                    seen_ids.reserve(max_candidates);
                    AlignedScratch scratch(scratch_size);

                    for (std::size_t i = begin; i < end; ++i) {
                        const auto row = static_cast<RowId>(i);
                        auto row_status = vectors.at(row);
                        if (!row_status.ok()) {
                            return row_status.status();
                        }
                        const VectorView values = row_status.value();
                        if (values.size() != stride ||
                            !std::all_of(values.begin() + dimension, values.end(),
                                         [](std::uint8_t value) { return value == 0U; })) {
                            return Status(StatusCode::invalid_argument,
                                          "invalid vector shape or padding during assignment");
                        }

                        auto selected_count_or = selector.select(row, values, candidate_buf,
                                                                 scratch.view, local_counters);
                        if (!selected_count_or.ok()) {
                            return selected_count_or.status();
                        }
                        const std::size_t selected_count = selected_count_or.value();
                        if (selected_count == 0U || selected_count > candidate_buf.size()) {
                            return Status(StatusCode::failed_precondition,
                                          "candidate selector returned an invalid count");
                        }

                        std::span<routing::Candidate> candidates(candidate_buf.data(),
                                                                 selected_count);
                        if (const Status valid =
                                validate_and_sort_candidates(candidates, posting_count, seen_ids);
                            !valid.ok()) {
                            return valid;
                        }

                        // Capacity-penalized owner across all returned candidates (lower ID wins
                        // exact ties).
                        double best_score = std::numeric_limits<double>::infinity();
                        PostingId owner = invalid_posting;
                        for (const auto& candidate : candidates) {
                            const double score = static_cast<double>(candidate.distance) +
                                                 penalties[candidate.posting];
                            if (!std::isfinite(score)) {
                                return Status(StatusCode::invalid_argument,
                                              "capacity-penalized score overflows");
                            }
                            if (score < best_score ||
                                (score == best_score && candidate.posting < owner)) {
                                best_score = score;
                                owner = candidate.posting;
                            }
                        }

                        const PostingId nearest_id = candidates[0].posting;
                        const CentroidDistance d1 = candidates[0].distance;
                        const CentroidDistance d2 =
                            selected_count >= 2U
                                ? candidates[1].distance
                                : std::numeric_limits<CentroidDistance>::infinity();

                        result.owners[i] = owner;
                        result.nearest[i] = nearest_id;
                        result.d1[i] = d1;
                        result.d2[i] = d2;

                        const std::size_t keep = std::min(selected_count, retained_candidate_count);
                        result.retained_counts[i] = static_cast<std::uint8_t>(keep);
                        const std::size_t retain_base = i * retained_candidate_count;
                        for (std::size_t j = 0; j < keep; ++j) {
                            result.retained_candidates[retain_base + j] = candidates[j];
                        }

                        if (selected_count >= 2U) {
                            ++local_counters.boundary_checks;
                            if (owner != nearest_id) {
                                ++local_counters.boundary_misses;
                            }
                        }

                        const double overlap_threshold = overlap_scale * static_cast<double>(d1);
                        for (std::size_t j = 0; j < keep; ++j) {
                            const auto& candidate = candidates[j];
                            if (candidate.posting == owner) {
                                continue;
                            }
                            if (static_cast<double>(candidate.distance) <= overlap_threshold) {
                                local_overlaps.push_back(
                                    OverlapRecord{candidate.posting, row, candidate.distance});
                            }
                        }

                        if (selected_count > retained_candidate_count &&
                            static_cast<double>(
                                candidates[retained_candidate_count - 1U].distance) <=
                                overlap_threshold) {
                            ++local_counters.retained_candidates_exhausted;
                        }
                    }
                    return {};
                } catch (const std::bad_alloc&) {
                    return Status(StatusCode::resource_exhausted,
                                  "assignment chunk allocation failed");
                } catch (const std::length_error&) {
                    return Status(StatusCode::resource_exhausted,
                                  "assignment chunk storage is too large");
                }
            });

        // parallel_for joins all started tasks even on failure, so completed work is reduced
        // deterministically in chunk order without racing any worker.
        for (const auto& local_counters : chunk_counters) {
            if (const Status counter_status = add_counters(counters, local_counters);
                !counter_status.ok()) {
                return counter_status;
            }
        }
        if (!parallel_status.ok()) {
            return parallel_status;
        }

        if (const Status owned_status = build_owned_csr(result); !owned_status.ok()) {
            return owned_status;
        }
        if (const Status overlap_status = build_overlap_csr(chunk_overlaps, result);
            !overlap_status.ok()) {
            return overlap_status;
        }
        return result;
    } catch (const std::bad_alloc&) {
        return Status(StatusCode::resource_exhausted, "assignment allocation failed");
    } catch (const std::length_error&) {
        return Status(StatusCode::resource_exhausted, "assignment storage is too large");
    }
}

StatusOr<AssignmentResult> assign_vectors(const VectorStore& vectors, const KMeansResult& fitting,
                                          const AssignOptions& options, ExecutionContext& execution,
                                          Counters& counters) {
    if (const Status status = validate_inputs(vectors, fitting, options); !status.ok()) {
        return status;
    }
    if (options.branching_factor < 2U) {
        return Status(StatusCode::invalid_argument, "branching_factor must be at least 2");
    }
    if (options.probes == 0U) {
        return Status(StatusCode::invalid_argument, "probes must be positive");
    }

    const std::size_t leaf_count = fitting.cluster_counts.size();
    const std::size_t parent_count = 1U + (leaf_count - 1U) / options.branching_factor;
    const std::size_t build_iters =
        parent_count == 1U ? 1U : std::max<std::uint32_t>(1U, options.index_max_iterations);
    const std::uint64_t available =
        std::numeric_limits<std::uint64_t>::max() - counters.centroid_distances;
    const auto leaf_u64 = static_cast<std::uint64_t>(leaf_count);
    const auto parent_u64 = static_cast<std::uint64_t>(parent_count);
    const auto iters_u64 = static_cast<std::uint64_t>(build_iters);
    if (leaf_u64 > available / parent_u64 || iters_u64 > available / (leaf_u64 * parent_u64)) {
        return Status(StatusCode::resource_exhausted,
                      "centroid index build distance counter would overflow");
    }

    try {
        const CentroidBlock leaves{
            .data = fitting.centroids,
            .rows = leaf_count,
            .dimension = fitting.dimension,
            .stride = fitting.stride,
        };
        const routing::CentroidIndexOptions index_options{
            .branching_factor = options.branching_factor,
            .max_iterations = options.index_max_iterations,
            .seed = options.seed,
        };
        auto index_or = routing::CentroidIndex::build(leaves, index_options, counters);
        if (!index_or.ok()) {
            return index_or.status();
        }
        const CentroidIndexSelector selector(index_or.value(), options.probes);
        return assign_vectors(vectors, fitting, options, selector, execution, counters);
    } catch (const std::bad_alloc&) {
        return Status(StatusCode::resource_exhausted, "centroid index allocation failed");
    } catch (const std::length_error&) {
        return Status(StatusCode::resource_exhausted, "centroid index storage is too large");
    }
}

} // namespace vdb::clustering
