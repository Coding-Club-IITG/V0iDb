#pragma once

#include "csr_array.hpp"
#include "vdb/config.hpp"
#include "vdb/counters.hpp"
#include "vdb/routing.hpp"
#include "vdb/segment.hpp"
#include "vdb/status.hpp"
#include "vdb/storage.hpp"
#include "vdb/types.hpp"

#include <cstddef>
#include <cstdint>
#include <shared_mutex>
#include <span>
#include <vector>

namespace vdb::inplace {

// One mutable leaf posting.
struct PostingSlot {
    PostingId id = invalid_posting;
    std::uint64_t version = 0; // Incremented whenever this posting splits.
    std::vector<RowId> owned;
    std::vector<RowId> overlap_rows;                 // Sorted ascending, excludes owned.
    std::vector<CentroidDistance> overlap_distances; // Parallel squared L2 distances.
    float radius = 0.0F;                             // Max unsquared Euclidean distance over owned.
    std::uint32_t running_updates = 0;
};

// Flat row-major table of centroids, with each row zero-padded up to stride.
struct CentroidTable {
    std::uint32_t dimension = 0;
    std::uint32_t stride = 0;
    std::size_t rows = 0;
    std::vector<float> values;

    [[nodiscard]] Status init(std::uint32_t target_dimension) {
        const auto padded = padded_dimension(target_dimension);
        if (!padded.ok()) {
            return padded.status();
        }
        dimension = target_dimension;
        stride = padded.value();
        rows = 0;
        values.clear();
        return {};
    }

    [[nodiscard]] CentroidBlock view() const noexcept {
        return CentroidBlock{values, rows, dimension, stride};
    }

    [[nodiscard]] std::span<const float> row(std::size_t index) const {
        return std::span<const float>(values).subspan(index * stride, stride);
    }

    [[nodiscard]] std::span<float> mutable_row(std::size_t index) {
        return std::span<float>(values).subspan(index * stride, stride);
    }

    // Appends one zero-initialized centroid row and returns its index.
    [[nodiscard]] std::size_t add_row() {
        const auto index = rows;
        rows += 1;
        values.resize(rows * stride, 0.0F);
        return index;
    }
};

struct RowOverlapEntry {
    PostingId posting = invalid_posting;
    CentroidDistance distance = 0.0F;
};

// Per-vector routing metadata indexed by RowId.
struct VectorRoutingState {
    std::vector<PostingId> owner;
    std::vector<PostingId> nearest;
    std::vector<CentroidDistance> d1_sq;
    std::vector<std::vector<RowOverlapEntry>> overlaps;

    [[nodiscard]] std::size_t size() const noexcept { return owner.size(); }

    void resize(std::size_t count) {
        owner.resize(count, invalid_posting);
        nearest.resize(count, invalid_posting);
        d1_sq.resize(count, 0.0F);
        overlaps.resize(count);
    }
};

// Maps each posting to the rows whose nearest centroid is that posting.
// Uses swap-and-pop so moving a row between postings is O(1).
struct NearestIndex {
    std::vector<std::vector<RowId>> by_posting;
    std::vector<std::size_t> positions;
    std::vector<PostingId> tracked;

    [[nodiscard]] std::span<const RowId> rows_for(PostingId posting) const {
        if (posting >= by_posting.size()) {
            return {};
        }
        return by_posting[posting];
    }

    void set(RowId row, PostingId new_posting) {
        const auto row_index = static_cast<std::size_t>(row);
        const auto posting_index = static_cast<std::size_t>(new_posting);
        if (row_index >= tracked.size()) {
            tracked.resize(row_index + 1, invalid_posting);
            positions.resize(row_index + 1, 0);
        }
        if (posting_index >= by_posting.size()) {
            by_posting.resize(posting_index + 1);
        }

        const auto old_posting = tracked[row];
        if (old_posting == new_posting) {
            return;
        }

        // Remove from the old posting list by swapping with its last element.
        if (old_posting != invalid_posting) {
            auto& old_list = by_posting[old_posting];
            const auto pos = positions[row];
            const auto last = old_list.back();
            old_list[pos] = last;
            positions[last] = pos;
            old_list.pop_back();
        }

        auto& new_list = by_posting[new_posting];
        positions[row] = new_list.size();
        tracked[row] = new_posting;
        new_list.push_back(row);
    }

    void clear() noexcept {
        by_posting.clear();
        positions.clear();
        tracked.clear();
    }
};

// One upper routing level (level >= 1).
struct MutableHierarchyLevel {
    CentroidTable centroids;
    std::vector<std::vector<NodeId>> owned_children;
    std::vector<std::vector<NodeId>> overlap_children;
    CsrArray<NodeId> owned_csr;
    CsrArray<NodeId> overlap_csr;
};

// Multi-level routing tree. Level 0 reuses the leaf posting centroids directly.
struct MutableHierarchy {
    const CentroidTable* leaf_centroids = nullptr;
    std::vector<MutableHierarchyLevel> upper_levels; // upper_levels[i] is level i + 1.
    std::vector<routing::HierarchyLevelView> level_views;

    void init(const CentroidTable& leaves) {
        leaf_centroids = &leaves;
        upper_levels.clear();
        refresh_views();
    }

    [[nodiscard]] std::size_t level_count() const noexcept {
        return leaf_centroids == nullptr ? 0 : 1 + upper_levels.size();
    }

    [[nodiscard]] CentroidBlock centroids_at(std::size_t level) const {
        if (level == 0) {
            return leaf_centroids->view();
        }
        return upper_levels[level - 1].centroids.view();
    }

    void refresh_views() {
        level_views.clear();
        if (leaf_centroids == nullptr) {
            return;
        }
        level_views.push_back(routing::HierarchyLevelView{leaf_centroids->view(), CsrView<NodeId>{},
                                                          CsrView<NodeId>{}});
        for (const auto& level : upper_levels) {
            level_views.push_back(routing::HierarchyLevelView{
                level.centroids.view(), level.owned_csr.view(), level.overlap_csr.view()});
        }
    }

    [[nodiscard]] routing::HierarchyView view() const noexcept {
        return routing::HierarchyView{level_views};
    }
};

inline void add_counters(Counters& target, const Counters& source) noexcept {
    target.scan_distances += source.scan_distances;
    target.centroid_distances += source.centroid_distances;
    target.pages_touched += source.pages_touched;
    target.vectors_scanned += source.vectors_scanned;
    target.postings_scanned += source.postings_scanned;
    target.displaced_vectors += source.displaced_vectors;
    target.splits += source.splits;
    target.repair_candidates += source.repair_candidates;
    target.boundary_checks += source.boundary_checks;
    target.boundary_misses += source.boundary_misses;
    target.retained_candidates_exhausted += source.retained_candidates_exhausted;
}

// Shared mutable segment state used by split, hierarchy patching, and repair.
struct MutableSegmentState {
    mutable std::shared_mutex mutex;
    std::uint32_t dimension = 0;
    std::uint32_t stride = 0;
    const VectorStore* vectors = nullptr;

    std::vector<PostingSlot> postings;
    CentroidTable centroids;
    VectorRoutingState routing;
    NearestIndex nearest_index;
    MutableHierarchy hierarchy;

    std::uint64_t split_counter = 0;
    bool exact_rescore = false; // If true, rescore checks all centroids instead of tree descent.
    std::size_t rescore_beam = std::size_t{Baseline::assignment_probes} * 2;

    [[nodiscard]] Status init(std::uint32_t target_dimension, const VectorStore& store) {
        auto status = centroids.init(target_dimension);
        if (!status.ok()) {
            return status;
        }
        if (store.dimension() != target_dimension || store.stride() != centroids.stride) {
            return {StatusCode::invalid_argument, "vector store dimensions do not match"};
        }
        dimension = target_dimension;
        stride = centroids.stride;
        vectors = &store;
        postings.clear();
        routing = VectorRoutingState{};
        nearest_index.clear();
        hierarchy.init(centroids);
        split_counter = 0;
        return {};
    }

    [[nodiscard]] StatusOr<PostingView> posting_view(PostingId id) const {
        if (id >= postings.size()) {
            return Status{StatusCode::not_found, "posting id out of range"};
        }
        const auto& slot = postings[id];
        return PostingView{
            slot.id,           centroids.row(id),      slot.owned,
            slot.overlap_rows, slot.overlap_distances, slot.radius,
        };
    }
};

} // namespace vdb::inplace
