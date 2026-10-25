#pragma once

#include "vdb/status.hpp"
#include "vdb/types.hpp"

#include <cstddef>
#include <span>

namespace vdb {

// Each query owns a TopK. Duplicate IDs retain their smallest distance.
// Equal distances are ordered by ID.
class TopK {
  public:
    virtual ~TopK() = default;
    virtual Status reset(std::size_t k, std::size_t max_candidates) = 0;
    virtual Status push(Result candidate) = 0;
    virtual Status merge(std::span<const Result> candidates) = 0;
    // Writes sorted results into an output span of at least k elements.
    // Returns the number written.
    virtual StatusOr<std::size_t> sorted(std::span<Result> out) const = 0;
};

} // namespace vdb
