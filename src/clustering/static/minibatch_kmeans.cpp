#include "minibatch_kmeans.hpp"

#include "vdb/config.hpp"
#include "vdb/distance.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace vdb::clustering {
namespace {

constexpr std::size_t assignment_grain = 4096;
constexpr double capacity_spread_fraction = 0.5;

struct ChunkCentroidSums {
    // Store only centroids touched by this chunk, at most 4096. A dense K*D
    // accumulator per chunk would waste memory when K is much larger than that.
    std::vector<PostingId> ids;
    std::vector<std::uint64_t> counts;
    std::vector<double> sums;
};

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
            return Status(StatusCode::resource_exhausted, "fitting counter would overflow");
        }
    }
    for (const auto field : fields) {
        destination.*field += source.*field;
    }
    return {};
}

// NumPy RandomState's legacy bounded draw: mask and reject, rather than modulo
// or std::uniform_int_distribution (whose mapping varies by standard library).
std::uint32_t random_interval(std::mt19937& random, std::uint32_t maximum) {
    if (maximum == 0) {
        return 0;
    }
    auto mask = maximum;
    mask |= mask >> 1;
    mask |= mask >> 2;
    mask |= mask >> 4;
    mask |= mask >> 8;
    mask |= mask >> 16;
    std::uint32_t value;
    do {
        value = static_cast<std::uint32_t>(random()) & mask;
    } while (value > maximum);
    return value;
}

std::vector<RowId> sample_without_replacement(RowId rows, std::mt19937& random, std::size_t count) {
    // RandomState takes a prefix of a full Fisher-Yates permutation. Keep its
    // draw order even for small samples or a sample containing all input rows.
    std::vector<RowId> selected(rows);
    std::iota(selected.begin(), selected.end(), RowId{0});
    for (auto i = rows - 1; i > 0; --i) {
        const auto j = random_interval(random, i);
        std::swap(selected[i], selected[j]);
    }
    selected.resize(count);
    std::sort(selected.begin(), selected.end());
    return selected;
}

Status validate_initialization(const VectorStore& vectors, const KMeansOptions& options) {
    if (vectors.size() == 0 || vectors.size() > std::numeric_limits<RowId>::max()) {
        return Status(StatusCode::invalid_argument, "K-means requires 1 to 2^32-1 rows");
    }
    if (options.centroid_count == 0 || options.batch_size == 0 || options.epochs == 0) {
        return Status(StatusCode::invalid_argument,
                      "centroid count, batch size and epochs must be positive");
    }
    if (!std::isfinite(options.capacity_weight) || options.capacity_weight < 0.0 ||
        !(options.count_blend > 0.0 && options.count_blend <= 1.0)) {
        return Status(StatusCode::invalid_argument, "invalid capacity weight or count blend");
    }
    if (options.seed > std::numeric_limits<std::uint32_t>::max()) {
        return Status(StatusCode::invalid_argument, "RandomState seed must fit uint32");
    }
    const auto dimension = vectors.dimension();
    if (dimension == 0 || dimension > max_dimension) {
        return Status(StatusCode::invalid_argument, "invalid K-means vector dimension");
    }
    const auto stride =
        ((dimension + dimension_multiple - 1) / dimension_multiple) * dimension_multiple;
    if (vectors.stride() != stride) {
        return Status(StatusCode::invalid_argument, "K-means requires the padded vector stride");
    }
    if (options.centroid_count > std::vector<float>().max_size() / stride) {
        return Status(StatusCode::resource_exhausted, "centroid storage is too large");
    }
    return {};
}

Status validate_fitting(const VectorStore& vectors, const KMeansResult& fitting) {
    const auto count = fitting.cluster_counts.size();
    if (count == 0 || count > invalid_posting) {
        return Status(StatusCode::invalid_argument, "invalid fitting centroid count");
    }
    KMeansOptions validation_options;
    validation_options.centroid_count = static_cast<std::uint32_t>(count);
    auto status = validate_initialization(vectors, validation_options);
    if (!status.ok()) {
        return status;
    }
    if (fitting.dimension != vectors.dimension() || fitting.stride != vectors.stride() ||
        fitting.centroids.size() != count * static_cast<std::size_t>(fitting.stride)) {
        return Status(StatusCode::invalid_argument,
                      "fitting centroid shape does not match vectors");
    }
    for (std::size_t c = 0; c < count; ++c) {
        if (!std::isfinite(fitting.cluster_counts[c]) || fitting.cluster_counts[c] < 0.0) {
            return Status(StatusCode::invalid_argument,
                          "frozen counts must be finite and nonnegative");
        }
        for (std::uint32_t d = 0; d < fitting.stride; ++d) {
            const auto value = fitting.centroids[c * fitting.stride + d];
            if (!std::isfinite(value) || (d >= fitting.dimension && value != 0.0F)) {
                return Status(StatusCode::invalid_argument, "invalid centroid values or padding");
            }
        }
    }
    return {};
}

} // namespace

StatusOr<std::vector<std::uint64_t>>
detail::update_minibatch_centroids(const VectorStore& vectors, std::span<const RowId> sampled_rows,
                                   std::span<const PostingId> assignments, KMeansResult& fitting,
                                   KMeansUpdateState& state, ExecutionContext& execution) {
    const auto status = validate_fitting(vectors, fitting);
    if (!status.ok()) {
        return status;
    }
    const auto count = fitting.cluster_counts.size();
    if (assignments.size() != sampled_rows.size() ||
        (!state.cumulative_counts.empty() && state.cumulative_counts.size() != count)) {
        return Status(StatusCode::invalid_argument, "invalid centroid update state or assignments");
    }
    for (std::size_t i = 0; i < sampled_rows.size(); ++i) {
        if (sampled_rows[i] >= vectors.size() || assignments[i] >= count) {
            return Status(StatusCode::invalid_argument,
                          "invalid centroid update row or centroid ID");
        }
    }
    try {
        std::vector<std::uint64_t> batch_counts(count, 0);
        if (sampled_rows.empty()) {
            return batch_counts;
        }
        const auto chunk_count = 1 + (sampled_rows.size() - 1) / assignment_grain;
        std::vector<ChunkCentroidSums> chunks(chunk_count);
        const auto accumulation_status = execution.background.parallel_for(
            sampled_rows.size(), assignment_grain,
            [&](std::size_t begin, std::size_t end, std::size_t chunk_index) -> Status {
                try {
                    auto& chunk = chunks[chunk_index];
                    const auto chunk_assignments = assignments.subspan(begin, end - begin);
                    chunk.ids.assign(chunk_assignments.begin(), chunk_assignments.end());
                    std::sort(chunk.ids.begin(), chunk.ids.end());
                    chunk.ids.erase(std::unique(chunk.ids.begin(), chunk.ids.end()),
                                    chunk.ids.end());
                    if (chunk.ids.size() > chunk.sums.max_size() / fitting.dimension) {
                        return Status(StatusCode::resource_exhausted,
                                      "centroid chunk is too large");
                    }
                    chunk.counts.assign(chunk.ids.size(), 0);
                    chunk.sums.assign(chunk.ids.size() * fitting.dimension, 0.0);
                    for (auto i = begin; i < end; ++i) {
                        auto row = vectors.at(sampled_rows[i]);
                        if (!row.ok()) {
                            return row.status();
                        }
                        const auto values = row.value();
                        if (values.size() != fitting.stride ||
                            !std::all_of(values.begin() + fitting.dimension, values.end(),
                                         [](std::uint8_t value) { return value == 0; })) {
                            return Status(StatusCode::invalid_argument,
                                          "invalid centroid update vector shape or padding");
                        }
                        const auto local = static_cast<std::size_t>(
                            std::lower_bound(chunk.ids.begin(), chunk.ids.end(), assignments[i]) -
                            chunk.ids.begin());
                        ++chunk.counts[local];
                        for (std::uint32_t d = 0; d < fitting.dimension; ++d) {
                            chunk.sums[local * fitting.dimension + d] += values[d];
                        }
                    }
                    return {};
                } catch (const std::bad_alloc&) {
                    return Status(StatusCode::resource_exhausted,
                                  "centroid chunk allocation failed");
                } catch (const std::length_error&) {
                    return Status(StatusCode::resource_exhausted,
                                  "centroid chunk storage is too large");
                }
            });
        if (!accumulation_status.ok()) {
            return accumulation_status;
        }
        std::vector<double> sums;
        if (count > sums.max_size() / fitting.dimension) {
            return Status(StatusCode::resource_exhausted, "centroid sums are too large");
        }
        sums.assign(count * fitting.dimension, 0.0);
        for (const auto& chunk : chunks) {
            for (std::size_t local = 0; local < chunk.ids.size(); ++local) {
                const auto c = chunk.ids[local];
                batch_counts[c] += chunk.counts[local];
                for (std::uint32_t d = 0; d < fitting.dimension; ++d) {
                    sums[static_cast<std::size_t>(c) * fitting.dimension + d] +=
                        chunk.sums[local * fitting.dimension + d];
                }
            }
        }
        auto cumulative = state.cumulative_counts;
        if (cumulative.empty()) {
            cumulative.assign(count, 0);
        }
        auto centroids = fitting.centroids;
        for (std::size_t c = 0; c < count; ++c) {
            if (batch_counts[c] == 0) {
                continue;
            }
            if (batch_counts[c] > std::numeric_limits<std::uint64_t>::max() - cumulative[c]) {
                return Status(StatusCode::resource_exhausted,
                              "cumulative fitting count would overflow");
            }
            cumulative[c] += batch_counts[c];
            const auto rate =
                static_cast<double>(batch_counts[c]) / static_cast<double>(cumulative[c]);
            for (std::uint32_t d = 0; d < fitting.dimension; ++d) {
                const auto mean =
                    sums[c * fitting.dimension + d] / static_cast<double>(batch_counts[c]);
                const auto previous = static_cast<double>(centroids[c * fitting.stride + d]);
                centroids[c * fitting.stride + d] =
                    static_cast<float>(previous + rate * (mean - previous));
            }
        }
        fitting.centroids.swap(centroids);
        state.cumulative_counts.swap(cumulative);
        return batch_counts;
    } catch (const std::bad_alloc&) {
        return Status(StatusCode::resource_exhausted, "centroid update allocation failed");
    } catch (const std::length_error&) {
        return Status(StatusCode::resource_exhausted, "centroid update storage is too large");
    }
}

StatusOr<std::vector<PostingId>>
detail::assign_minibatch(const VectorStore& vectors, std::span<const RowId> sampled_rows,
                         const KMeansResult& fitting, ExecutionContext& execution,
                         Counters& counters, double capacity_weight) {
    const auto status = validate_fitting(vectors, fitting);
    if (!status.ok()) {
        return status;
    }
    if (!std::isfinite(capacity_weight) || capacity_weight < 0.0) {
        return Status(StatusCode::invalid_argument,
                      "capacity weight must be finite and nonnegative");
    }
    const auto count = fitting.cluster_counts.size();
    for (const auto row : sampled_rows) {
        if (row >= vectors.size()) {
            return Status(StatusCode::invalid_argument, "sampled row is outside the dataset");
        }
    }
    const auto available = std::numeric_limits<std::uint64_t>::max() - counters.centroid_distances;
    if (sampled_rows.size() > available / count) {
        return Status(StatusCode::resource_exhausted, "fitting distance counter would overflow");
    }

    try {
        std::vector<PostingId> assignments(sampled_rows.size());
        if (sampled_rows.empty()) {
            return assignments;
        }
        const auto chunk_count = 1 + (sampled_rows.size() - 1) / assignment_grain;
        std::vector<Counters> chunk_counters(chunk_count);
        std::vector<double> penalties(count);
        const auto target = static_cast<double>(Baseline::target_posting_size);
        for (std::size_t c = 0; c < count; ++c) {
            penalties[c] = capacity_weight * ((fitting.cluster_counts[c] - target) / target);
        }
        const CentroidBlock centroids{fitting.centroids, count, fitting.dimension, fitting.stride};
        const auto assignment_status = execution.background.parallel_for(
            sampled_rows.size(), assignment_grain,
            [&](std::size_t begin, std::size_t end, std::size_t chunk_index) -> Status {
                try {
                    std::vector<CentroidDistance> distances(count);
                    auto& local_counters = chunk_counters[chunk_index];
                    for (auto i = begin; i < end; ++i) {
                        auto row = vectors.at(sampled_rows[i]);
                        if (!row.ok()) {
                            return row.status();
                        }
                        const auto values = row.value();
                        if (values.size() != fitting.stride ||
                            !std::all_of(values.begin() + fitting.dimension, values.end(),
                                         [](std::uint8_t value) { return value == 0; })) {
                            return Status(StatusCode::invalid_argument,
                                          "invalid sampled vector shape or padding");
                        }
                        auto distance_status =
                            distance::l2_one_to_many(values, centroids, distances, local_counters);
                        if (!distance_status.ok()) {
                            return distance_status;
                        }
                        double best_score = std::numeric_limits<double>::infinity();
                        PostingId best = 0;
                        for (std::size_t c = 0; c < count; ++c) {
                            if (!std::isfinite(distances[c]) || distances[c] < 0.0F) {
                                return Status(
                                    StatusCode::failed_precondition,
                                    "distance kernel returned an invalid squared distance");
                            }
                            const auto score = static_cast<double>(distances[c]) + penalties[c];
                            // Strict comparison in ID order preserves the lower ID on ties.
                            if (score < best_score) {
                                best_score = score;
                                best = static_cast<PostingId>(c);
                            }
                        }
                        assignments[i] = best;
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
        // parallel_for joins started tasks even on failure, so their completed
        // work can be counted without racing any worker or sharing accumulators.
        for (const auto& local_counters : chunk_counters) {
            const auto counter_status = add_counters(counters, local_counters);
            if (!counter_status.ok()) {
                return counter_status;
            }
        }
        if (!assignment_status.ok()) {
            return assignment_status;
        }
        return assignments;
    } catch (const std::bad_alloc&) {
        return Status(StatusCode::resource_exhausted, "batch assignment allocation failed");
    } catch (const std::length_error&) {
        return Status(StatusCode::resource_exhausted, "batch assignment storage is too large");
    }
}

StatusOr<std::vector<RowId>> detail::sample_minibatch_rows(std::uint64_t row_count,
                                                           std::size_t batch_size,
                                                           std::mt19937& random) {
    if (row_count == 0 || row_count > std::numeric_limits<RowId>::max() || batch_size == 0) {
        return Status(StatusCode::invalid_argument,
                      "sampling requires 1 to 2^32-1 rows and a positive batch size");
    }
    try {
        const auto rows = static_cast<RowId>(row_count);
        const auto count = std::min(batch_size, static_cast<std::size_t>(rows));
        return sample_without_replacement(rows, random, count);
    } catch (const std::bad_alloc&) {
        return Status(StatusCode::resource_exhausted, "batch sampling allocation failed");
    } catch (const std::length_error&) {
        return Status(StatusCode::resource_exhausted, "batch sampling storage is too large");
    }
}

StatusOr<KMeansResult> detail::initialize_minibatch_kmeans(const VectorStore& vectors,
                                                           const KMeansOptions& options,
                                                           std::mt19937& random) {
    const auto status = validate_initialization(vectors, options);
    if (!status.ok()) {
        return status;
    }

    try {
        const auto rows = static_cast<RowId>(vectors.size());
        const auto count = options.centroid_count;
        random.seed(static_cast<std::uint32_t>(options.seed));
        std::vector<RowId> selected;
        if (count > rows) {
            selected.resize(count);
            for (auto& row : selected) {
                row = random_interval(random, rows - 1);
            }
        } else {
            selected = sample_without_replacement(rows, random, count);
        }
        std::sort(selected.begin(), selected.end());

        KMeansResult result;
        result.dimension = vectors.dimension();
        result.stride = vectors.stride();
        result.centroids.resize(static_cast<std::size_t>(count) * result.stride, 0.0F);
        result.cluster_counts.assign(count, static_cast<double>(rows) / count);
        for (std::size_t c = 0; c < selected.size(); ++c) {
            auto row = vectors.at(selected[c]);
            if (!row.ok()) {
                return row.status();
            }
            const auto values = row.value();
            if (values.size() != result.stride ||
                !std::all_of(values.begin() + result.dimension, values.end(),
                             [](std::uint8_t value) { return value == 0; })) {
                return Status(StatusCode::invalid_argument, "invalid seed vector shape or padding");
            }
            for (std::uint32_t d = 0; d < result.dimension; ++d) {
                result.centroids[c * result.stride + d] = static_cast<float>(values[d]);
            }
        }
        return result;
    } catch (const std::bad_alloc&) {
        return Status(StatusCode::resource_exhausted, "K-means initialization allocation failed");
    } catch (const std::length_error&) {
        return Status(StatusCode::resource_exhausted,
                      "K-means initialization storage is too large");
    }
}

StatusOr<double> scaled_capacity_weight(const VectorStore& vectors, ExecutionContext& execution) {
    if (const auto status = validate_initialization(vectors, {.centroid_count = 1}); !status.ok()) {
        return status;
    }
    struct ChunkSums {
        std::vector<std::uint64_t> values;
        std::uint64_t squares = 0;
    };
    const auto rows = static_cast<std::size_t>(vectors.size());
    const auto dimension = vectors.dimension();
    try {
        std::vector<ChunkSums> chunks(1 + (rows - 1) / assignment_grain);
        const auto status = execution.background.parallel_for(
            rows, assignment_grain,
            [&](std::size_t begin, std::size_t end, std::size_t chunk_index) -> Status {
                try {
                    auto& chunk = chunks[chunk_index];
                    chunk.values.assign(dimension, 0);
                    for (auto i = begin; i < end; ++i) {
                        const auto row = vectors.at(static_cast<RowId>(i));
                        if (!row.ok()) {
                            return row.status();
                        }
                        const auto values = row.value();
                        if (values.size() != vectors.stride()) {
                            return Status(StatusCode::invalid_argument,
                                          "vector row size does not match stride");
                        }
                        for (std::uint32_t d = 0; d < dimension; ++d) {
                            const std::uint64_t value = values[d];
                            chunk.values[d] += value;
                            chunk.squares += value * value;
                        }
                    }
                    return {};
                } catch (const std::bad_alloc&) {
                    return Status(StatusCode::resource_exhausted,
                                  "capacity scale allocation failed");
                }
            });
        if (!status.ok()) {
            return status;
        }
        std::vector<std::uint64_t> values(dimension, 0);
        std::uint64_t squares = 0;
        for (const auto& chunk : chunks) {
            squares += chunk.squares;
            for (std::uint32_t d = 0; d < dimension; ++d) {
                values[d] += chunk.values[d];
            }
        }
        const auto count = static_cast<double>(rows);
        double spread = static_cast<double>(squares) / count;
        for (const auto value : values) {
            const auto mean = static_cast<double>(value) / count;
            spread -= mean * mean;
        }
        return static_cast<double>(Baseline::capacity_weight) * capacity_spread_fraction *
               std::max(spread, 0.0);
    } catch (const std::bad_alloc&) {
        return Status(StatusCode::resource_exhausted, "capacity scale allocation failed");
    }
}

StatusOr<KMeansResult> fit_minibatch_kmeans(const VectorStore& vectors,
                                            const KMeansOptions& options,
                                            ExecutionContext& execution, Counters& counters) {
    try {
        std::mt19937 random;
        auto initial = detail::initialize_minibatch_kmeans(vectors, options, random);
        if (!initial.ok()) {
            return initial.status();
        }
        auto fitting = std::move(initial).value();
        detail::KMeansUpdateState update_state;
        const auto rows = vectors.size();
        const auto batch_rows = std::min<std::uint64_t>(options.batch_size, rows);
        const auto steps_per_epoch = 1 + (rows - 1) / batch_rows;
        const auto steps = options.max_iterations == 0
                               ? steps_per_epoch * options.epochs
                               : static_cast<std::uint64_t>(options.max_iterations);
        std::vector<std::uint64_t> epoch_counts(options.centroid_count, 0);
        std::uint64_t epoch_rows = 0;
        for (std::uint64_t step = 0; step < steps; ++step) {
            auto sampled = detail::sample_minibatch_rows(rows, options.batch_size, random);
            if (!sampled.ok()) {
                return sampled.status();
            }
            auto assignments = detail::assign_minibatch(
                vectors, sampled.value(), fitting, execution, counters, options.capacity_weight);
            if (!assignments.ok()) {
                return assignments.status();
            }
            auto batch_counts = detail::update_minibatch_centroids(
                vectors, sampled.value(), assignments.value(), fitting, update_state, execution);
            if (!batch_counts.ok()) {
                return batch_counts.status();
            }
            epoch_rows += sampled.value().size();
            for (std::size_t c = 0; c < epoch_counts.size(); ++c) {
                epoch_counts[c] += batch_counts.value()[c];
            }
            if ((step + 1) % steps_per_epoch == 0) {
                for (std::size_t c = 0; c < epoch_counts.size(); ++c) {
                    const auto observed = static_cast<double>(rows) *
                                          static_cast<double>(epoch_counts[c]) /
                                          static_cast<double>(epoch_rows);
                    fitting.cluster_counts[c] =
                        (1.0 - options.count_blend) * fitting.cluster_counts[c] +
                        options.count_blend * observed;
                }
                std::fill(epoch_counts.begin(), epoch_counts.end(), 0);
                epoch_rows = 0;
            }
        }
        return fitting;
    } catch (const std::bad_alloc&) {
        return Status(StatusCode::resource_exhausted, "K-means fitting allocation failed");
    } catch (const std::length_error&) {
        return Status(StatusCode::resource_exhausted, "K-means fitting storage is too large");
    }
}

} // namespace vdb::clustering
