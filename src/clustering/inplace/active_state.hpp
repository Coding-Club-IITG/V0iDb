#pragma once

// The active segment's in-memory state, as split repair reads and writes it.
//
// OWNERSHIP: this header is the contract between the two in-place halves
// (insert side: mutable_segment / insert / nearest_index; restructuring side:
// split / repair / hierarchy_patch). The field list follows the team plan
// ("Per-vector state, and why each field is there"). Changing a field needs both halves.
//
// Distances: every stored distance is a float SQUARED L2 (vdb::CentroidDistance).
// The overlap rule d <= (1+delta)*d1 is applied as d_sq <= (1+delta)^2 * d1_sq
// (docs/interfaces.md). Radii are stored squared here; PostingView exposes sqrt.
//
// Centroids are FROZEN between restructures (design note section 3, Option A):
// a centroid is the exact mean of its owned vectors as of the split that created it,
// or the vector that created it. Insert only raises the radius.

#include "vdb/config.hpp"
#include "vdb/routing.hpp"
#include "vdb/segment.hpp"
#include "vdb/status.hpp"
#include "vdb/types.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <vector>

namespace vdb::inplace {

namespace detail {

// Row strides can be 32 bytes. Only the start of the full block is guaranteed
// to have block_alignment, including after vector growth or an ActiveState copy.
template <class T> struct BlockAllocator {
    using value_type = T;

    BlockAllocator() = default;
    template <class U> BlockAllocator(const BlockAllocator<U>&) noexcept {}

    [[nodiscard]] T* allocate(std::size_t count) {
        static_assert(alignof(T) <= block_alignment);
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::bad_array_new_length();
        }
        return static_cast<T*>(
            ::operator new(count * sizeof(T), std::align_val_t{block_alignment}));
    }
    void deallocate(T* ptr, std::size_t) noexcept {
        ::operator delete(ptr, std::align_val_t{block_alignment});
    }
    bool operator==(const BlockAllocator&) const noexcept = default;
};

} // namespace detail

inline constexpr NodeId invalid_node = std::numeric_limits<NodeId>::max();

struct Params {
    std::uint32_t dimension = 0;
    std::uint32_t target_size = Baseline::target_posting_size; // L
    std::uint32_t split_threshold = Baseline::split_threshold; // split when owned > this
    float capacity_weight = Baseline::capacity_weight;         // lambda
    float overlap_tolerance = Baseline::overlap_tolerance;     // delta
    std::uint32_t branching = 16;                              // hierarchy fan-out target
    std::uint32_t two_means_iterations = 16;
    std::uint64_t seed = 0;
};

[[nodiscard]] Status validate(const Params& params);

// One entry of a vector's overlap list. Sorted by posting id; never contains the owner.
struct VecOverlap {
    PostingId posting = invalid_posting;
    CentroidDistance distance = 0;
};

struct VectorState {
    PostingId owner = invalid_posting;
    PostingId nearest = invalid_posting; // may differ from owner (capacity displacement)
    CentroidDistance d1 = 0;             // squared distance to nearest
    std::vector<VecOverlap> overlap;     // every p != owner with d <= (1+delta)^2 * d1
};

struct Posting {
    std::vector<float> centroid; // stride floats, zero padded
    std::vector<RowId> owned;    // sorted ascending
    std::vector<RowId> overlap_rows;
    std::vector<CentroidDistance> overlap_distances;
    std::vector<RowId> nearest_of;  // reverse index R[p]: rows whose nearest is p, sorted
    CentroidDistance radius_sq = 0; // exact max over owned of d(x, centroid) (I4)
    std::uint64_t generation = 0;   // bumped every time this posting splits
    std::size_t soft_cap_until = 0; // do not retry a failed split until owned > this

    void append_overlap(OverlapEntry entry);
    // Borrowed spans require the caller to hold the active segment read lock.
    [[nodiscard]] PostingView view(PostingId id) const noexcept;
};

struct HierarchyNode {
    std::vector<float> centroid;         // stride floats
    std::vector<NodeId> children;        // sorted; empty for a leaf
    std::vector<NodeId> parents;         // sorted; one, or two with routing overlap
    PostingId posting = invalid_posting; // leaves only
    NodeId primary = invalid_node;       // parents is sorted by ID, not by distance
    std::uint32_t level = 0;             // 0 = leaf
};

// Mutable routing hierarchy. Posting IDs are stable. Internal IDs are snapshot-local.
// export_view() lays it out as the routing::HierarchyView the static team's descent reads.
struct Hierarchy {
    std::vector<HierarchyNode> nodes;
    NodeId root = invalid_node;
    std::vector<NodeId> leaf_of; // posting -> leaf node

    // A snapshot owns both the level descriptors and their backing arrays.
    // Sharing an immutable snapshot keeps spans valid when ActiveState is copied.
    struct Level {
        std::vector<float> centers;
        std::vector<std::uint64_t> owned_offsets{0}, overlap_offsets{0};
        std::vector<NodeId> owned, overlap;
    };
    struct Snapshot {
        std::vector<Level> data;
        std::vector<routing::HierarchyLevelView> views;
    };
    std::shared_ptr<const Snapshot> snapshot;

    [[nodiscard]] routing::HierarchyView view() const noexcept;
};

class ActiveState {
  public:
    explicit ActiveState(const Params& params);

    const Params& params() const noexcept { return params_; }
    std::uint32_t stride() const noexcept { return stride_; }
    // (1 + delta)^2, computed once so every comparison uses identical bits.
    float overlap_factor() const noexcept { return overlap_factor_; }

    std::size_t row_count() const noexcept { return ids_.size(); }
    const std::uint8_t* row(RowId r) const noexcept {
        return vectors_.data() + std::size_t{r} * stride_;
    }
    VecId external_id(RowId r) const noexcept { return ids_[r]; }
    // May invalidate all row views. Reserve before appending under exclusive access.
    void reserve_rows(std::size_t capacity);
    // Copies `dimension` values, zero-pads to stride, appends a default VectorState.
    RowId append_vector(std::span<const std::uint8_t> vector, VecId id);

    std::size_t posting_count() const noexcept { return postings.size(); }
    PostingId add_posting(std::span<const float> centroid);

    std::vector<VectorState> rows;
    std::vector<Posting> postings;
    Hierarchy hierarchy;
    std::uint64_t split_counter = 0; // seeds two-means; counts attempted splits

    // Repair scratch: per-row role stamps, valid when stamp == epoch.
    std::vector<std::uint32_t> scratch_stamp;
    std::vector<std::uint8_t> scratch_role;
    std::uint32_t scratch_epoch = 0;

  private:
    Params params_;
    std::uint32_t stride_ = 0;
    float overlap_factor_ = 0;
    std::vector<std::uint8_t, detail::BlockAllocator<std::uint8_t>> vectors_;
    std::vector<VecId> ids_;
};

// Lexicographic (distance, posting) order used for "nearest" everywhere: ties go to the lower id.
inline bool closer(CentroidDistance d, PostingId p, CentroidDistance best_d,
                   PostingId best_p) noexcept {
    return d < best_d || (d == best_d && p < best_p);
}

inline bool within_overlap(CentroidDistance d, CentroidDistance d1, float factor) noexcept {
    return d <= factor * d1;
}

} // namespace vdb::inplace
