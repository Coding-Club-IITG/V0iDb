#include "split.hpp"

#include "vdb/distance.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <utility>
#include <vector>

namespace vdb::inplace {
namespace {

constexpr int max_two_means_iters = 12;

Status invalid(const char* message) {
    return {StatusCode::invalid_argument, message};
}

struct RowShape {
    std::uint32_t dimension;
    std::uint32_t stride;
};

void copy_row_to_float(const std::uint8_t* source, RowShape shape, float* target) {
    for (std::uint32_t d = 0; d < shape.dimension; ++d) {
        target[d] = static_cast<float>(source[d]);
    }
    for (std::uint32_t d = shape.dimension; d < shape.stride; ++d) {
        target[d] = 0.0F;
    }
}

void average_staged_rows(const std::vector<std::uint8_t>& buffer,
                         const std::vector<std::size_t>& indices, RowShape shape, float* target) {
    std::vector<double> sum(shape.dimension, 0.0);
    for (const auto index : indices) {
        const auto* row = buffer.data() + index * shape.stride;
        for (std::uint32_t d = 0; d < shape.dimension; ++d) {
            sum[d] += static_cast<double>(row[d]);
        }
    }
    const auto count = static_cast<double>(indices.size());
    for (std::uint32_t d = 0; d < shape.dimension; ++d) {
        target[d] = static_cast<float>(sum[d] / count);
    }
    for (std::uint32_t d = shape.dimension; d < shape.stride; ++d) {
        target[d] = 0.0F;
    }
}

} // namespace

Status compute_centroid_and_radius(const VectorStore& vectors, std::span<const RowId> owned,
                                   std::span<float> centroid_out, float& radius_out,
                                   Counters& counters) {
    if (owned.empty()) {
        return invalid("owned rows cannot be empty");
    }
    const auto dimension = vectors.dimension();
    const auto stride = vectors.stride();

    // Average all owned vectors in double to avoid float drift.
    std::vector<double> sum(dimension, 0.0);
    for (const auto row : owned) {
        const auto vector = vectors.at(row);
        if (!vector.ok()) {
            return vector.status();
        }
        for (std::uint32_t d = 0; d < dimension; ++d) {
            sum[d] += static_cast<double>(vector.value()[d]);
        }
    }
    const auto count = static_cast<double>(owned.size());
    for (std::uint32_t d = 0; d < dimension; ++d) {
        centroid_out[d] = static_cast<float>(sum[d] / count);
    }
    for (std::uint32_t d = dimension; d < stride; ++d) {
        centroid_out[d] = 0.0F;
    }

    // Find max unsquared Euclidean distance from any owned vector to the centroid.
    const CentroidBlock one_centroid{centroid_out, 1, dimension, stride};
    float max_radius = 0.0F;
    std::array<CentroidDistance, 1> distance{0.0F};
    for (const auto row : owned) {
        const auto vector = vectors.at(row);
        if (!vector.ok()) {
            return vector.status();
        }
        auto status = distance::l2_one_to_many(vector.value(), one_centroid, distance, counters);
        if (!status.ok()) {
            return status;
        }
        const auto radius = std::sqrt(std::max(0.0F, distance[0]));
        if (radius > max_radius) {
            max_radius = radius;
        }
    }
    radius_out = max_radius;
    return {};
}

StatusOr<SplitResult> split_posting(MutableSegmentState& state, PostingId target,
                                    const Config& config, Counters& counters) {
    if (state.vectors == nullptr || target >= state.postings.size()) {
        return invalid("invalid segment state or target posting");
    }
    const auto& source_owned = state.postings[target].owned;
    const auto n = source_owned.size();
    if (n < 2) {
        return Status{StatusCode::failed_precondition, "need at least 2 owned rows to split"};
    }

    const auto dimension = state.dimension;
    const auto stride = state.stride;

    // Sort rows so the split is deterministic regardless of insertion order.
    std::vector<RowId> old_owned = source_owned;
    std::sort(old_owned.begin(), old_owned.end());

    // Copy owned vectors into a flat buffer for batch distance computation.
    std::vector<std::uint8_t> buffer(n * stride, 0);
    for (std::size_t i = 0; i < n; ++i) {
        const auto vector = state.vectors->at(old_owned[i]);
        if (!vector.ok()) {
            return vector.status();
        }
        for (std::uint32_t d = 0; d < dimension; ++d) {
            buffer[i * stride + d] = vector.value()[d];
        }
    }

    // Pick two distinct starting centroids deterministically.
    const auto seed =
        config.seed ^ (static_cast<std::uint64_t>(target) << 32U) ^ state.split_counter;
    std::mt19937_64 rng(seed);
    const auto first = static_cast<std::size_t>(rng() % n);
    auto second = static_cast<std::size_t>(rng() % (n - 1));
    if (second >= first) {
        second += 1;
    }

    const RowShape shape{dimension, stride};
    std::vector<float> two_centroids(std::size_t{2} * stride, 0.0F);
    copy_row_to_float(buffer.data() + first * stride, shape, two_centroids.data());
    copy_row_to_float(buffer.data() + second * stride, shape, two_centroids.data() + stride);

    const VectorBlock vector_block{buffer, n, dimension, stride};
    const CentroidBlock centroid_block{two_centroids, 2, dimension, stride};
    std::vector<CentroidDistance> distances(n * 2, 0.0F);
    std::vector<int> previous_side(n, -1);
    std::vector<std::size_t> left_indices;
    std::vector<std::size_t> right_indices;
    left_indices.reserve(n);
    right_indices.reserve(n);

    // Standard 2-means loop.
    for (int iter = 0; iter < max_two_means_iters; ++iter) {
        auto status = distance::l2_many_to_many(vector_block, centroid_block, distances, counters);
        if (!status.ok()) {
            return status;
        }

        left_indices.clear();
        right_indices.clear();
        bool changed = false;

        for (std::size_t i = 0; i < n; ++i) {
            const int side = (distances[2 * i] <= distances[2 * i + 1]) ? 0 : 1;
            if (side != previous_side[i]) {
                changed = true;
                previous_side[i] = side;
            }
            if (side == 0) {
                left_indices.push_back(i);
            } else {
                right_indices.push_back(i);
            }
        }

        // If all vectors ended up on one side, split them evenly so both children are nonempty.
        if (left_indices.empty() || right_indices.empty()) {
            left_indices.clear();
            right_indices.clear();
            for (std::size_t i = 0; i < n / 2; ++i) {
                left_indices.push_back(i);
            }
            for (std::size_t i = n / 2; i < n; ++i) {
                right_indices.push_back(i);
            }
            break;
        }

        average_staged_rows(buffer, left_indices, shape, two_centroids.data());
        average_staged_rows(buffer, right_indices, shape, two_centroids.data() + stride);
        if (!changed && iter > 0) {
            break;
        }
    }

    std::vector<RowId> left_rows;
    left_rows.reserve(left_indices.size());
    for (const auto index : left_indices) {
        left_rows.push_back(old_owned[index]);
    }
    std::vector<RowId> right_rows;
    right_rows.reserve(right_indices.size());
    for (const auto index : right_indices) {
        right_rows.push_back(old_owned[index]);
    }

    // Recompute exact centroids and bounding radii for both children.
    std::vector<float> left_centroid(stride, 0.0F);
    std::vector<float> right_centroid(stride, 0.0F);
    float left_radius = 0.0F;
    float right_radius = 0.0F;

    auto status = compute_centroid_and_radius(*state.vectors, left_rows, left_centroid, left_radius,
                                              counters);
    if (!status.ok()) {
        return status;
    }
    status = compute_centroid_and_radius(*state.vectors, right_rows, right_centroid, right_radius,
                                         counters);
    if (!status.ok()) {
        return status;
    }

    // Drop stale overlap references to the old posting before repair rebuilds overlaps.
    for (const auto row : state.postings[target].overlap_rows) {
        if (row < state.routing.overlaps.size()) {
            auto& entries = state.routing.overlaps[row];
            entries.erase(std::remove_if(entries.begin(), entries.end(),
                                         [target](const RowOverlapEntry& entry) {
                                             return entry.posting == target;
                                         }),
                          entries.end());
        }
    }

    // Reuse target slot for the left child and append a new slot for the right child.
    const PostingId left_id = target;
    const auto right_id = static_cast<PostingId>(state.centroids.add_row());

    auto left_dst = state.centroids.mutable_row(left_id);
    std::copy(left_centroid.begin(), left_centroid.end(), left_dst.begin());
    auto right_dst = state.centroids.mutable_row(right_id);
    std::copy(right_centroid.begin(), right_centroid.end(), right_dst.begin());

    auto& left_slot = state.postings[left_id];
    left_slot.id = left_id;
    left_slot.version += 1;
    left_slot.owned = std::move(left_rows);
    left_slot.overlap_rows.clear();
    left_slot.overlap_distances.clear();
    left_slot.radius = left_radius;
    left_slot.running_updates = 0;

    PostingSlot right_slot;
    right_slot.id = right_id;
    right_slot.version = 1;
    right_slot.owned = std::move(right_rows);
    right_slot.radius = right_radius;
    state.postings.push_back(std::move(right_slot));

    for (const auto row : state.postings[left_id].owned) {
        if (row < state.routing.owner.size()) {
            state.routing.owner[row] = left_id;
        }
    }
    for (const auto row : state.postings[right_id].owned) {
        if (row < state.routing.owner.size()) {
            state.routing.owner[row] = right_id;
        }
    }

    state.hierarchy.refresh_views();
    state.split_counter += 1;
    counters.splits += 1;

    return SplitResult{
        target, left_id, right_id, std::move(old_owned), left_radius, right_radius,
    };
}

} // namespace vdb::inplace
