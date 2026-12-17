#pragma once

#include "inplace_state.hpp"
#include "split.hpp"
#include "vdb/config.hpp"
#include "vdb/counters.hpp"
#include "vdb/status.hpp"

#include <cstdint>

namespace vdb::inplace {

struct PatchReport {
    std::uint32_t internal_splits = 0;
    bool root_promoted = false;
};

// Updates the routing hierarchy after a leaf split: replaces old_id with {left_id, right_id},
// refreshes routing overlaps, splits overflowing parents upward, and rebuilds CSR views.
[[nodiscard]] StatusOr<PatchReport> patch_hierarchy_after_split(MutableHierarchy& hierarchy,
                                                                const SplitResult& split,
                                                                const Config& config,
                                                                Counters& counters);

} // namespace vdb::inplace
