#include "vacuum.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace vdb::lsm {

StatusOr<std::vector<VacuumCandidate>> select_vacuum_candidates(const CoreLsmIndex& index,
                                                                const Tombstones& tombstones,
                                                                const VacuumPolicy& policy) {
    if (!std::isfinite(policy.deletion_threshold) || policy.deletion_threshold < 0.0 ||
        policy.deletion_threshold > 1.0) {
        return Status{StatusCode::invalid_argument,
                      "vacuum deletion_threshold must be finite and in [0, 1]"};
    }

    const std::vector<SealedSegmentSummary> summaries = index.sealed_segment_summaries();
    std::vector<VacuumCandidate> candidates;
    for (const auto& seg : summaries) {
        if (seg.reserved) {
            continue;
        }
        auto stats_or = deletion_stats(tombstones, seg.physical_ids);
        if (!stats_or.ok()) {
            return stats_or.status();
        }
        auto hit_or = deletion_threshold_reached(stats_or.value(), policy.deletion_threshold);
        if (!hit_or.ok()) {
            return hit_or.status();
        }
        if (hit_or.value()) {
            candidates.push_back(VacuumCandidate{
                .segment_id = seg.id,
                .level = seg.level,
                .stats = stats_or.value(),
            });
        }
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const VacuumCandidate& a, const VacuumCandidate& b) {
                  const double frac_a = a.stats.fraction();
                  const double frac_b = b.stats.fraction();
                  if (frac_a != frac_b) {
                      return frac_a > frac_b;
                  }
                  if (a.level != b.level) {
                      return a.level < b.level;
                  }
                  return a.segment_id < b.segment_id;
              });
    return candidates;
}

StatusOr<std::size_t> run_vacuum_pass(CoreLsmIndex& index, const VacuumPolicy& policy) {
    if (policy.max_jobs_per_pass == 0U) {
        return std::size_t{0};
    }
    auto snap_or = index.snapshot();
    if (!snap_or.ok()) {
        return snap_or.status();
    }
    if (!snap_or.value().tombstones) {
        return Status{StatusCode::internal, "snapshot returned null tombstones"};
    }

    auto candidates_or = select_vacuum_candidates(index, *snap_or.value().tombstones, policy);
    if (!candidates_or.ok()) {
        return candidates_or.status();
    }

    std::size_t scheduled = 0;
    for (const auto& cand : candidates_or.value()) {
        if (scheduled >= policy.max_jobs_per_pass) {
            break;
        }
        const Status st = index.schedule_vacuum(cand.segment_id);
        if (st.ok()) {
            ++scheduled;
            continue;
        }
        if (st.code() == StatusCode::failed_precondition || st.code() == StatusCode::not_found) {
            // Segment became reserved or was replaced by a concurrent merge; try next candidate.
            continue;
        }
        if (st.code() == StatusCode::unavailable) {
            // Pending merge limit or shutdown reached; stop pass cleanly.
            break;
        }
        return st;
    }
    return scheduled;
}

} // namespace vdb::lsm
