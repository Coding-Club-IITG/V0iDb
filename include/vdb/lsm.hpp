#pragma once

#include "vdb/config.hpp"
#include "vdb/counters.hpp"
#include "vdb/segment.hpp"
#include "vdb/status.hpp"
#include "vdb/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace vdb {

class Tombstones {
  public:
    virtual ~Tombstones() = default;
    virtual bool contains(VecId id) const noexcept = 0;
};

struct LiveUnit {
    std::shared_ptr<const Segment> segment;
    std::uint64_t live_vectors = 0;
    std::uint32_t level = 0;
    bool active = false;
};

// Pins one coherent segment set and tombstone view for the query's lifetime.
struct LsmSnapshot {
    std::vector<LiveUnit> units;
    std::shared_ptr<const Tombstones> tombstones; // Non-null even when empty.
};

struct QueryAllocation {
    std::size_t unit_index = 0;
    std::size_t postings = 0;
    std::size_t beam = 0; // ceil(5 * postings / 4)
};

class QueryPlan {
  public:
    // One posting per nonempty unit, then proportional allocation. Rounding ties use SegmentId.
    static StatusOr<std::vector<QueryAllocation>> allocate(std::span<const LiveUnit> units,
                                                           const SearchParams& params);
};

class LsmIndex {
  public:
    virtual ~LsmIndex() = default;
    virtual Status insert(VectorView vector, VecId id, Blob metadata = {}) = 0;
    virtual Status insert_batch(std::span<const std::uint8_t> vectors, std::span<const VecId> ids,
                                std::span<const Blob> metadata = {}) = 0;
    virtual Status remove(VecId id) = 0;
    virtual StatusOr<LsmSnapshot> snapshot() const = 0;
    virtual StatusOr<std::vector<std::byte>> metadata_copy(VecId id) const = 0;
    virtual Counters counters() const = 0;
    virtual Status flush() = 0;
};

} // namespace vdb
