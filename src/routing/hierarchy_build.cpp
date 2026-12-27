#include "hierarchy_build.hpp"

#include "vdb/distance.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace vdb::routing {
namespace {

constexpr std::size_t overlap_grain = 4096;
constexpr std::size_t overlap_tile_rows = 64;
constexpr auto no_parent = std::numeric_limits<NodeId>::max();
constexpr double overlap_scale = 1.0 + static_cast<double>(Baseline::overlap_tolerance);

BuiltHierarchyLevel pack_parents(const CentroidIndex& index) {
    BuiltHierarchyLevel level;
    const auto parents = index.parents();
    const auto children = index.children_csr();
    for (std::size_t parent = 0; parent < parents.rows; ++parent) {
        if (children.offsets[parent] == children.offsets[parent + 1]) {
            continue;
        }
        const auto centroid = parents.data.subspan(parent * parents.stride, parents.stride);
        level.centroids.insert(level.centroids.end(), centroid.begin(), centroid.end());
        level.owned_offsets.push_back(children.offsets[parent + 1]);
    }
    // Empty parents consume no entries. The packed offsets still index this same child order.
    level.owned_children.assign(children.entries.begin(), children.entries.end());
    return level;
}

NodeId overlap_parent(std::span<const CentroidDistance> distances, NodeId owner) {
    std::size_t nearest = 0;
    std::size_t second = 1;
    if (distances[second] < distances[nearest]) {
        std::swap(nearest, second);
    }
    for (std::size_t parent = 2; parent < distances.size(); ++parent) {
        if (distances[parent] < distances[nearest]) {
            second = nearest;
            nearest = parent;
        } else if (distances[parent] < distances[second]) {
            second = parent;
        }
    }
    if (second != owner &&
        distances[second] <= overlap_scale * overlap_scale * distances[nearest]) {
        return static_cast<NodeId>(second);
    }
    return no_parent;
}

Status build_overlap(CentroidBlock children, BuiltHierarchyLevel& level,
                     ExecutionContext& execution, Counters& counters) {
    const auto parents = level.view(children).centroids;
    level.overlap_offsets.resize(parents.rows + 1, 0);
    if (parents.rows == 1) {
        return {};
    }
    const auto available = std::numeric_limits<std::uint64_t>::max() - counters.centroid_distances;
    if (children.rows > available / parents.rows) {
        return {StatusCode::resource_exhausted, "routing overlap distance counter would overflow"};
    }

    std::vector<NodeId> owners(children.rows);
    for (std::size_t parent = 0; parent < parents.rows; ++parent) {
        for (auto i = level.owned_offsets[parent]; i < level.owned_offsets[parent + 1]; ++i) {
            owners[level.owned_children[i]] = static_cast<NodeId>(parent);
        }
    }
    std::vector<NodeId> overlaps(children.rows, no_parent);
    std::vector<Counters> chunk_counters(1 + (children.rows - 1) / overlap_grain);
    auto status = execution.background.parallel_for(
        children.rows, overlap_grain, [&](std::size_t begin, std::size_t end, std::size_t chunk) {
            try {
                std::vector<CentroidDistance> scratch(std::min(end - begin, overlap_tile_rows) *
                                                      parents.rows);
                for (auto first = begin; first < end; first += overlap_tile_rows) {
                    const auto count = std::min(end - first, overlap_tile_rows);
                    const CentroidBlock tile{
                        children.data.subspan(first * children.stride, count * children.stride),
                        count, children.dimension, children.stride};
                    const auto distances = std::span(scratch).first(count * parents.rows);
                    if (auto scored = distance::l2_many_to_many(tile, parents, distances,
                                                                chunk_counters[chunk]);
                        !scored.ok()) {
                        return scored;
                    }
                    for (std::size_t i = 0; i < count; ++i) {
                        overlaps[first + i] = overlap_parent(
                            distances.subspan(i * parents.rows, parents.rows), owners[first + i]);
                    }
                }
                return Status{};
            } catch (const std::bad_alloc&) {
                return Status{StatusCode::resource_exhausted, "routing overlap allocation failed"};
            } catch (const std::length_error&) {
                return Status{StatusCode::resource_exhausted, "routing overlap storage too large"};
            }
        });
    for (const auto& chunk : chunk_counters) {
        counters.centroid_distances += chunk.centroid_distances;
    }
    if (!status.ok()) {
        return status;
    }

    for (const auto parent : overlaps) {
        if (parent != no_parent) {
            ++level.overlap_offsets[static_cast<std::size_t>(parent) + 1];
        }
    }
    std::partial_sum(level.overlap_offsets.begin(), level.overlap_offsets.end(),
                     level.overlap_offsets.begin());
    level.overlap_children.resize(level.overlap_offsets.back());
    auto cursor = level.overlap_offsets;
    for (std::size_t child = 0; child < overlaps.size(); ++child) {
        if (const auto parent = overlaps[child]; parent != no_parent) {
            level.overlap_children[cursor[parent]++] = static_cast<NodeId>(child);
        }
    }
    return {};
}

} // namespace

HierarchyLevelView BuiltHierarchyLevel::view(CentroidBlock children) const {
    return {{centroids, owned_offsets.size() - 1, children.dimension, children.stride},
            {owned_offsets, owned_children},
            {overlap_offsets, overlap_children}};
}

StatusOr<std::vector<BuiltHierarchyLevel>> build_hierarchy(CentroidBlock leaves,
                                                           const CentroidIndexOptions& options,
                                                           ExecutionContext& execution,
                                                           Counters& counters) {
    if (options.branching_factor < 2 || leaves.rows == 0 || leaves.rows > no_parent ||
        leaves.dimension == 0 || leaves.dimension > max_dimension ||
        leaves.stride !=
            (leaves.dimension + dimension_multiple - 1) / dimension_multiple * dimension_multiple ||
        leaves.data.size() % leaves.stride != 0 ||
        leaves.data.size() / leaves.stride != leaves.rows) {
        return Status{StatusCode::invalid_argument, "invalid hierarchy leaf shape or branching"};
    }
    try {
        std::vector<BuiltHierarchyLevel> upper;
        auto children = leaves;
        while (children.rows > 1) {
            const auto parents = 1 + (children.rows - 1) / options.branching_factor;
            const auto iterations = parents == 1 ? 1U : std::max(1U, options.max_iterations);
            const auto available =
                std::numeric_limits<std::uint64_t>::max() - counters.centroid_distances;
            if (children.rows > std::vector<CentroidDistance>().max_size() / parents ||
                children.rows > available / parents / iterations) {
                return Status{StatusCode::resource_exhausted, "hierarchy fit exceeds build limits"};
            }
            auto index = CentroidIndex::build(children, options, counters);
            if (!index.ok()) {
                return index.status();
            }
            auto level = pack_parents(index.value());
            if (auto status = build_overlap(children, level, execution, counters); !status.ok()) {
                return status;
            }
            upper.push_back(std::move(level));
            children = upper.back().view(leaves).centroids;
        }
        return upper;
    } catch (const std::bad_alloc&) {
        return Status{StatusCode::resource_exhausted, "routing hierarchy allocation failed"};
    } catch (const std::length_error&) {
        return Status{StatusCode::resource_exhausted, "routing hierarchy storage too large"};
    }
}

} // namespace vdb::routing
