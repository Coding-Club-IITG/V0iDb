#pragma once

#include "vdb/config.hpp"
#include "vdb/counters.hpp"
#include "vdb/routing.hpp"
#include "vdb/status.hpp"
#include "vdb/storage.hpp"
#include "vdb/types.hpp"

#include <memory>
#include <span>

namespace vdb {

struct PostingView {
    PostingId id = 0;
    std::span<const float> centroid;
    std::span<const RowId> owned;
    // Parallel spans of equal length; distances are squared L2.
    std::span<const RowId> overlap_rows;
    std::span<const CentroidDistance> overlap_distances;
    float radius = 0; // Maximum Euclidean distance over owned rows (unsquared).
};

// Pins mappings and holds the active segment's read lock. Views expire with the guard.
class SegmentRead {
  public:
    virtual ~SegmentRead() = default;
    virtual const VectorStore& vectors() const noexcept = 0;
    virtual const MetadataStore& metadata() const noexcept = 0;
    virtual routing::HierarchyView hierarchy() const noexcept = 0;
    virtual std::size_t posting_count() const noexcept = 0;
    virtual StatusOr<PostingView> posting(PostingId id) const = 0;
};

class Segment {
  public:
    virtual ~Segment() = default;
    virtual SegmentId id() const noexcept = 0;
    virtual StatusOr<std::unique_ptr<SegmentRead>> read() const = 0;
};

class MutableSegment : public Segment {
  public:
    // LSM must append to the WAL before this call. Input is copied before returning.
    virtual Status insert(VectorView vector, VecId id, Blob metadata, Counters& counters) = 0;
    // Follows the Index batch contract.
    // Any routes invalidated by a split must be recomputed.
    virtual Status insert_batch(std::span<const std::uint8_t> vectors, std::span<const VecId> ids,
                                std::span<const Blob> metadata, Counters& counters) = 0;
    // Seals without reading vectors or computing distances.
    // Existing read guards remain valid.
    virtual StatusOr<std::shared_ptr<const Segment>> finalize() = 0;
};

} // namespace vdb
