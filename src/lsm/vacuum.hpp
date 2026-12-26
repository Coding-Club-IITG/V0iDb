#pragma once

// Vacuum candidate selection and standalone rebuild scheduling
// (Rishabh's vacuum lifecycle module).

#include "lsm_index.hpp"
#include "tombstones.hpp"

#include "vdb/lsm.hpp"
#include "vdb/status.hpp"
#include "vdb/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace vdb::lsm {

struct VacuumPolicy {
    double deletion_threshold = 0.25;
    std::size_t max_jobs_per_pass = 1;
};

struct VacuumCandidate {
    SegmentId segment_id = 0;
    std::uint32_t level = 0;
    DeletionStats stats;
};

// Evaluates unreserved sealed segments against policy.deletion_threshold and
// returns eligible candidates ranked by (deleted_fraction DESC, level ASC, segment_id ASC).
[[nodiscard]] StatusOr<std::vector<VacuumCandidate>>
select_vacuum_candidates(const CoreLsmIndex& index, const Tombstones& tombstones,
                         const VacuumPolicy& policy);

// Selects eligible vacuum candidates from a coherent snapshot and submits up to
// policy.max_jobs_per_pass standalone rebuild jobs through CoreLsmIndex::schedule_vacuum().
// Never collides with ordinary merge reservations.
[[nodiscard]] StatusOr<std::size_t> run_vacuum_pass(CoreLsmIndex& index,
                                                    const VacuumPolicy& policy);

} // namespace vdb::lsm
