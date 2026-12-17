#include "hierarchy_patch.hpp"

#include "vdb/distance.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <utility>
#include <vector>

namespace vdb::inplace {
namespace {

constexpr int max_two_means_iters = 12;

struct ChildSplit {
    NodeId old_id;
    NodeId left_id;
    NodeId right_id;
};

struct NodeRef {
    std::size_t level;
    NodeId id;
};

void average_centroids(CentroidBlock source, std::span<const NodeId> ids, std::span<float> target) {
    std::vector<double> sum(source.dimension, 0.0);
    for (const auto id : ids) {
        const auto offset = static_cast<std::size_t>(id) * source.stride;
        for (std::uint32_t d = 0; d < source.dimension; ++d) {
            sum[d] += static_cast<double>(source.data[offset + d]);
        }
    }
    const auto count = static_cast<double>(ids.size());
    for (std::uint32_t d = 0; d < source.dimension; ++d) {
        target[d] = static_cast<float>(sum[d] / count);
    }
    for (std::uint32_t d = source.dimension; d < source.stride; ++d) {
        target[d] = 0.0F;
    }
}

StatusOr<NodeId> find_parent(const MutableHierarchyLevel& level, NodeId child) {
    for (std::size_t p = 0; p < level.owned_children.size(); ++p) {
        const auto& owned = level.owned_children[p];
        if (std::find(owned.begin(), owned.end(), child) != owned.end()) {
            return static_cast<NodeId>(p);
        }
    }
    return Status{StatusCode::not_found, "child has no parent in hierarchy"};
}

Status rebuild_csrs(MutableHierarchyLevel& level) {
    const auto nodes = level.centroids.rows;
    std::vector<std::uint64_t> owned_offsets;
    owned_offsets.reserve(nodes + 1);
    owned_offsets.push_back(0);
    std::vector<NodeId> owned_entries;
    std::vector<std::uint64_t> overlap_offsets;
    overlap_offsets.reserve(nodes + 1);
    overlap_offsets.push_back(0);
    std::vector<NodeId> overlap_entries;

    for (std::size_t p = 0; p < nodes; ++p) {
        auto& owned = level.owned_children[p];
        std::sort(owned.begin(), owned.end());
        owned.erase(std::unique(owned.begin(), owned.end()), owned.end());
        owned_entries.insert(owned_entries.end(), owned.begin(), owned.end());
        owned_offsets.push_back(static_cast<std::uint64_t>(owned_entries.size()));

        auto& overlap = level.overlap_children[p];
        std::sort(overlap.begin(), overlap.end());
        overlap.erase(std::unique(overlap.begin(), overlap.end()), overlap.end());
        // Keep overlap disjoint from owned.
        overlap.erase(std::remove_if(overlap.begin(), overlap.end(),
                                     [&owned](NodeId id) {
                                         return std::binary_search(owned.begin(), owned.end(), id);
                                     }),
                      overlap.end());
        overlap_entries.insert(overlap_entries.end(), overlap.begin(), overlap.end());
        overlap_offsets.push_back(static_cast<std::uint64_t>(overlap_entries.size()));
    }

    auto owned_csr = CsrArray<NodeId>::create(std::move(owned_offsets), std::move(owned_entries));
    if (!owned_csr.ok()) {
        return owned_csr.status();
    }
    auto overlap_csr =
        CsrArray<NodeId>::create(std::move(overlap_offsets), std::move(overlap_entries));
    if (!overlap_csr.ok()) {
        return overlap_csr.status();
    }
    level.owned_csr = std::move(owned_csr).value();
    level.overlap_csr = std::move(overlap_csr).value();
    return {};
}

// Recomputes routing overlap at level (>= 1):
// child u overlaps parent p if p != owner(u) and d^2(u, p) <= (1 + delta)^2 * min_d^2(u).
Status refresh_overlap(MutableHierarchy& hierarchy, std::size_t level, Counters& counters) {
    const auto children = hierarchy.centroids_at(level - 1);
    auto& upper = hierarchy.upper_levels[level - 1];
    const auto parents = upper.centroids.view();

    for (auto& overlap : upper.overlap_children) {
        overlap.clear();
    }
    if (parents.rows <= 1 || children.rows == 0) {
        return {};
    }

    std::vector<NodeId> owner_of(children.rows, invalid_posting);
    for (std::size_t p = 0; p < parents.rows; ++p) {
        for (const auto child : upper.owned_children[p]) {
            owner_of[child] = static_cast<NodeId>(p);
        }
    }

    std::vector<CentroidDistance> distances(children.rows * parents.rows, 0.0F);
    const auto status = distance::l2_many_to_many(children, parents, distances, counters);
    if (!status.ok()) {
        return status;
    }

    const float scale = 1.0F + Baseline::overlap_tolerance;
    const float factor = scale * scale;

    for (std::size_t u = 0; u < children.rows; ++u) {
        const auto row_offset = u * parents.rows;
        float best = distances[row_offset];
        for (std::size_t p = 1; p < parents.rows; ++p) {
            best = std::min(best, distances[row_offset + p]);
        }
        const float limit = factor * best;
        for (std::size_t p = 0; p < parents.rows; ++p) {
            if (static_cast<NodeId>(p) != owner_of[u] && distances[row_offset + p] <= limit) {
                upper.overlap_children[p].push_back(static_cast<NodeId>(u));
            }
        }
    }
    return {};
}

StatusOr<MutableHierarchyLevel> make_root_level(CentroidBlock children) {
    MutableHierarchyLevel root;
    auto status = root.centroids.init(children.dimension);
    if (!status.ok()) {
        return status;
    }
    const auto root_row = root.centroids.add_row();
    (void)root_row;

    std::vector<NodeId> all(children.rows);
    for (std::size_t i = 0; i < children.rows; ++i) {
        all[i] = static_cast<NodeId>(i);
    }
    root.owned_children.push_back(std::move(all));
    root.overlap_children.emplace_back();

    average_centroids(children, root.owned_children[0], root.centroids.mutable_row(0));
    status = rebuild_csrs(root);
    if (!status.ok()) {
        return status;
    }
    return root;
}

// Replaces old_id with {left_id, right_id} in its owning parent at level.
StatusOr<NodeId> replace_child(MutableHierarchy& hierarchy, std::size_t level, ChildSplit split,
                               Counters& counters) {
    auto& upper = hierarchy.upper_levels[level - 1];
    const auto parent_or = find_parent(upper, split.old_id);
    if (!parent_or.ok()) {
        return parent_or.status();
    }
    const auto parent = parent_or.value();

    auto& owned = upper.owned_children[parent];
    owned.erase(std::remove(owned.begin(), owned.end(), split.old_id), owned.end());
    for (auto& overlap : upper.overlap_children) {
        overlap.erase(std::remove(overlap.begin(), overlap.end(), split.old_id), overlap.end());
    }
    owned.push_back(split.left_id);
    owned.push_back(split.right_id);
    std::sort(owned.begin(), owned.end());
    owned.erase(std::unique(owned.begin(), owned.end()), owned.end());

    average_centroids(hierarchy.centroids_at(level - 1), owned,
                      upper.centroids.mutable_row(parent));

    auto status = refresh_overlap(hierarchy, level, counters);
    if (!status.ok()) {
        return status;
    }
    status = rebuild_csrs(upper);
    if (!status.ok()) {
        return status;
    }
    return parent;
}

Status refresh_ancestors(MutableHierarchy& hierarchy, NodeRef start, Counters& counters) {
    NodeId current = start.id;
    for (std::size_t level = start.level + 1; level < hierarchy.level_count(); ++level) {
        auto& upper = hierarchy.upper_levels[level - 1];
        const auto parent_or = find_parent(upper, current);
        if (!parent_or.ok()) {
            return parent_or.status();
        }
        const auto parent = parent_or.value();
        average_centroids(hierarchy.centroids_at(level - 1), upper.owned_children[parent],
                          upper.centroids.mutable_row(parent));
        auto status = refresh_overlap(hierarchy, level, counters);
        if (!status.ok()) {
            return status;
        }
        status = rebuild_csrs(upper);
        if (!status.ok()) {
            return status;
        }
        current = parent;
    }
    return {};
}

Status split_internal_node(MutableHierarchy& hierarchy, NodeRef node, const Config& config,
                           Counters& counters, PatchReport& report) {
    const auto level = node.level;
    const auto parent_id = node.id;
    const auto child_block = hierarchy.centroids_at(level - 1);
    const auto dimension = child_block.dimension;
    const auto stride = child_block.stride;

    std::vector<NodeId> children = hierarchy.upper_levels[level - 1].owned_children[parent_id];
    std::sort(children.begin(), children.end());
    const auto m = children.size();

    // Copy child centroids into a flat buffer for 2-means.
    std::vector<float> staged(m * stride, 0.0F);
    for (std::size_t i = 0; i < m; ++i) {
        const auto source_offset = static_cast<std::size_t>(children[i]) * stride;
        for (std::uint32_t d = 0; d < dimension; ++d) {
            staged[i * stride + d] = child_block.data[source_offset + d];
        }
    }

    // Pick two distinct starting centroids deterministically.
    const auto seed = config.seed ^ (static_cast<std::uint64_t>(level) << 32U) ^
                      static_cast<std::uint64_t>(parent_id) ^ m;
    std::mt19937_64 rng(seed);
    const auto first = static_cast<std::size_t>(rng() % m);
    auto second = static_cast<std::size_t>(rng() % (m - 1));
    if (second >= first) {
        second += 1;
    }

    std::vector<float> two_centroids(std::size_t{2} * stride, 0.0F);
    for (std::uint32_t d = 0; d < dimension; ++d) {
        two_centroids[d] = staged[first * stride + d];
        two_centroids[stride + d] = staged[second * stride + d];
    }

    const CentroidBlock staged_block{staged, m, dimension, stride};
    const CentroidBlock two_block{two_centroids, 2, dimension, stride};
    std::vector<CentroidDistance> distances(m * 2, 0.0F);
    std::vector<int> previous_side(m, -1);
    std::vector<NodeId> left_indices;
    std::vector<NodeId> right_indices;
    left_indices.reserve(m);
    right_indices.reserve(m);

    for (int iter = 0; iter < max_two_means_iters; ++iter) {
        const auto status = distance::l2_many_to_many(staged_block, two_block, distances, counters);
        if (!status.ok()) {
            return status;
        }
        left_indices.clear();
        right_indices.clear();
        bool changed = false;

        for (std::size_t i = 0; i < m; ++i) {
            const int side = (distances[2 * i] <= distances[2 * i + 1]) ? 0 : 1;
            if (side != previous_side[i]) {
                changed = true;
                previous_side[i] = side;
            }
            if (side == 0) {
                left_indices.push_back(static_cast<NodeId>(i));
            } else {
                right_indices.push_back(static_cast<NodeId>(i));
            }
        }

        if (left_indices.empty() || right_indices.empty()) {
            left_indices.clear();
            right_indices.clear();
            for (std::size_t i = 0; i < m / 2; ++i) {
                left_indices.push_back(static_cast<NodeId>(i));
            }
            for (std::size_t i = m / 2; i < m; ++i) {
                right_indices.push_back(static_cast<NodeId>(i));
            }
            break;
        }

        average_centroids(staged_block, left_indices,
                          std::span<float>(two_centroids).subspan(0, stride));
        average_centroids(staged_block, right_indices,
                          std::span<float>(two_centroids).subspan(stride, stride));
        if (!changed && iter > 0) {
            break;
        }
    }

    std::vector<NodeId> left_children;
    left_children.reserve(left_indices.size());
    for (const auto index : left_indices) {
        left_children.push_back(children[index]);
    }
    std::vector<NodeId> right_children;
    right_children.reserve(right_indices.size());
    for (const auto index : right_indices) {
        right_children.push_back(children[index]);
    }

    // Reuse parent_id for the left half and append a new node for the right half.
    auto& upper = hierarchy.upper_levels[level - 1];
    const NodeId left_parent = parent_id;
    const auto right_parent = static_cast<NodeId>(upper.centroids.add_row());
    upper.owned_children[left_parent] = std::move(left_children);
    upper.owned_children.push_back(std::move(right_children));
    upper.overlap_children.emplace_back();

    average_centroids(child_block, upper.owned_children[left_parent],
                      upper.centroids.mutable_row(left_parent));
    average_centroids(child_block, upper.owned_children[right_parent],
                      upper.centroids.mutable_row(right_parent));
    report.internal_splits += 1;

    auto status = refresh_overlap(hierarchy, level, counters);
    if (!status.ok()) {
        return status;
    }
    status = rebuild_csrs(upper);
    if (!status.ok()) {
        return status;
    }

    // If we just split the top level, add a new single-node root level above it.
    if (level == hierarchy.upper_levels.size()) {
        auto new_root = make_root_level(hierarchy.centroids_at(level));
        if (!new_root.ok()) {
            return new_root.status();
        }
        hierarchy.upper_levels.push_back(std::move(new_root).value());
        report.root_promoted = true;
        return {};
    }

    // Otherwise attach the two halves to their grandparent and recurse if it overflows.
    const auto grandparent_or = replace_child(
        hierarchy, level + 1, ChildSplit{parent_id, left_parent, right_parent}, counters);
    if (!grandparent_or.ok()) {
        return grandparent_or.status();
    }
    const auto grandparent = grandparent_or.value();
    if (hierarchy.upper_levels[level].owned_children[grandparent].size() >
        config.branching_factor) {
        return split_internal_node(hierarchy, NodeRef{level + 1, grandparent}, config, counters,
                                   report);
    }
    return refresh_ancestors(hierarchy, NodeRef{level + 1, grandparent}, counters);
}

} // namespace

StatusOr<PatchReport> patch_hierarchy_after_split(MutableHierarchy& hierarchy,
                                                  const SplitResult& split, const Config& config,
                                                  Counters& counters) {
    if (hierarchy.leaf_centroids == nullptr || config.branching_factor < 2) {
        return Status{StatusCode::invalid_argument, "hierarchy not initialized or invalid config"};
    }

    PatchReport report{};
    const auto leaves = hierarchy.leaf_centroids->view();

    // First split when there were no upper levels yet: create level 1 owning all leaves.
    if (hierarchy.upper_levels.empty()) {
        auto root = make_root_level(leaves);
        if (!root.ok()) {
            return root.status();
        }
        hierarchy.upper_levels.push_back(std::move(root).value());
        report.root_promoted = true;

        if (hierarchy.upper_levels[0].owned_children[0].size() > config.branching_factor) {
            const auto status =
                split_internal_node(hierarchy, NodeRef{1, 0}, config, counters, report);
            if (!status.ok()) {
                return status;
            }
        }
        hierarchy.refresh_views();
        return report;
    }

    const auto parent_or =
        replace_child(hierarchy, 1, ChildSplit{split.old_id, split.left_id, split.right_id},
                      counters);
    if (!parent_or.ok()) {
        return parent_or.status();
    }
    const auto parent = parent_or.value();

    Status status;
    if (hierarchy.upper_levels[0].owned_children[parent].size() > config.branching_factor) {
        status = split_internal_node(hierarchy, NodeRef{1, parent}, config, counters, report);
    } else {
        status = refresh_ancestors(hierarchy, NodeRef{1, parent}, counters);
    }
    if (!status.ok()) {
        return status;
    }

    hierarchy.refresh_views();
    return report;
}

} // namespace vdb::inplace
