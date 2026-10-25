#pragma once

#include <cstdint>

namespace vdb {

// Aggregate task-local counters in chunk order after joining.
struct Counters {
    std::uint64_t scan_distances = 0;
    std::uint64_t centroid_distances = 0;
    std::uint64_t pages_touched = 0; // Logical page touches, not physical reads.
    std::uint64_t vectors_scanned = 0;
    std::uint64_t postings_scanned = 0;
    std::uint64_t displaced_vectors = 0;
    std::uint64_t splits = 0;
    std::uint64_t repair_candidates = 0;
    std::uint64_t boundary_checks = 0;
    std::uint64_t boundary_misses = 0;
    std::uint64_t retained_candidates_exhausted = 0;
};

struct BuildCounters {
    Counters fit;
    Counters assign;
    Counters hierarchy;
};

} // namespace vdb
