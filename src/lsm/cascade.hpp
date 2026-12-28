#pragma once

// Tiered LSM cascade state machine (Priyangshu's module).
//
// Synchronization contract:
//   Cascade is NOT internally synchronized. Callers must serialize all access externally
//   (for example, under CoreLsmIndex's state mutex). Cascade never spawns threads, never
//   performs disk I/O, and never invokes a SegmentBuilder. Never hold the caller's lock
//   while running a builder or waiting on a merge future.
//
// Ownership contract:
//   Cascade tracks only segment IDs, levels, reservation ownership, deterministic
//   registration order, and vector counts recorded at seal/commit time for private
//   rewrite-amplification accounting. CoreLsmIndex remains the sole authoritative owner
//   of std::shared_ptr<const Segment> handles and tombstone-adjusted live counts.

#include "vdb/status.hpp"
#include "vdb/types.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <unordered_map>
#include <vector>

namespace vdb::lsm {

using MergeJobId = std::uint64_t; // Strictly positive; 0 denotes unreserved/invalid.

enum class JobKind : std::uint8_t {
    merge,  // Exactly merge_factor inputs at level -> one output at level + 1.
    vacuum, // Exactly one input at level -> one output at level (same-level rebuild).
};

struct CascadeOptions {
    std::uint32_t merge_factor = 2;                                             // Must be >= 2.
    std::uint32_t max_pending_jobs = std::numeric_limits<std::uint32_t>::max(); // Must be >= 1.
};

struct CascadeEntry {
    SegmentId id = 0;
    std::uint32_t level = 0;
    // Vector count recorded at registration/commit for rewrite-amplification accounting.
    // Does not affect merge eligibility; levels are determined strictly by history.
    std::uint64_t vector_count = 0;
    MergeJobId reserved_by = 0; // 0 when unreserved.
    std::uint64_t registration_seq = 0;
};

struct MergeJob {
    MergeJobId job_id = 0;
    JobKind kind = JobKind::merge;
    std::vector<SegmentId> input_ids; // In deterministic oldest-first registration_seq order.
    std::uint32_t input_level = 0;
    std::uint32_t output_level = 0;
};

struct CommitRequest {
    MergeJobId job_id = 0;
    SegmentId replacement_id = 0;
    std::uint32_t output_level = 0;
    std::uint64_t replacement_vectors = 0;
};

// Private cascade metrics (vdb::Counters has no write-amplification fields).
struct CascadeMetrics {
    std::uint64_t sealed_segments = 0;        // Count of register_sealed() calls.
    std::uint64_t restored_segments = 0;      // Count of restore_segment() calls.
    std::uint64_t committed_merges = 0;       // Includes merge, vacuum, and empty replacements.
    std::uint64_t aborted_merges = 0;         // Count of abort_job() calls.
    std::uint64_t empty_replacements = 0;     // Count of commit_empty_replacement() calls.
    std::uint64_t sealed_vectors = 0;         // Sum of vector_count passed to register_sealed().
    std::uint64_t input_vectors_merged = 0;   // Sum of input vector_count across committed jobs.
    std::uint64_t output_vectors_written = 0; // Sum of replacement_vectors across commits.

    // Merge rewrite amplification excluding the original write at seal.
    // Under no deletions and full seals of size M, matches WA(s, T) exactly.
    [[nodiscard]] double write_amplification() const noexcept {
        if (sealed_vectors == 0) {
            return 0.0;
        }
        return static_cast<double>(output_vectors_written) / static_cast<double>(sealed_vectors);
    }
};

class Cascade {
  public:
    static StatusOr<Cascade> create(const CascadeOptions& options);

    Cascade(const Cascade&) = delete;
    Cascade& operator=(const Cascade&) = delete;
    Cascade(Cascade&&) noexcept = default;
    Cascade& operator=(Cascade&&) noexcept = default;
    ~Cascade() = default;

    // Registers a newly sealed segment at level 0. Rejects duplicate live IDs.
    [[nodiscard]] Status register_sealed(SegmentId id, std::uint64_t vector_count);

    // Distinct recovery path: restores an existing segment at an arbitrary level without
    // counting it as a new seal in WA metrics. Rejects duplicate live IDs.
    [[nodiscard]] Status restore_segment(SegmentId id, std::uint32_t level,
                                         std::uint64_t vector_count);

    // Atomically reserves exactly merge_factor unreserved entries from the lowest level
    // holding >= merge_factor unreserved entries (oldest registration_seq first).
    // Returns nullopt if at max_pending_jobs or if no level is eligible.
    // Returns resource_exhausted if the only eligible level is UINT32_MAX (level overflow).
    [[nodiscard]] StatusOr<std::optional<MergeJob>> reserve_next_merge();

    // Atomically reserves one unreserved segment for a same-level vacuum rebuild.
    // Shares the exact same exclusion state (reserved_by) as reserve_next_merge().
    [[nodiscard]] StatusOr<MergeJob> reserve_single(SegmentId id);

    // Commits a durably published replacement segment, atomically removing the reserved
    // inputs and inserting the replacement at output_level. On any validation error,
    // state is unchanged and the job remains pending.
    [[nodiscard]] Status commit_job(const CommitRequest& request);

    // Draft seam pending persistence-owner sign-off: atomically removes a pending job's
    // reserved inputs without inserting a replacement (when all rows were tombstoned and
    // the manifest durably dropped the empty group).
    [[nodiscard]] Status commit_empty_replacement(MergeJobId job_id);

    // Releases reservations for a pending job and retains all original input segments.
    // Rejects stale or duplicate job IDs with not_found.
    [[nodiscard]] Status abort_job(MergeJobId job_id);

    [[nodiscard]] std::uint32_t merge_factor() const noexcept { return options_.merge_factor; }
    [[nodiscard]] std::uint32_t max_pending_jobs() const noexcept {
        return options_.max_pending_jobs;
    }
    [[nodiscard]] std::size_t pending_count() const noexcept { return pending_jobs_.size(); }
    [[nodiscard]] std::size_t total_live_segments() const noexcept { return id_to_level_.size(); }
    [[nodiscard]] std::size_t level_count(std::uint32_t level) const noexcept;
    [[nodiscard]] bool empty() const noexcept { return id_to_level_.empty(); }
    [[nodiscard]] bool contains(SegmentId id) const noexcept;
    [[nodiscard]] bool has_eligible_merge() const noexcept;
    [[nodiscard]] bool has_level_overflow() const noexcept;

    // Returns all live entries ordered deterministically by (level, registration_seq).
    [[nodiscard]] std::vector<CascadeEntry> live_entries() const;
    [[nodiscard]] std::vector<MergeJob> pending_jobs() const;
    [[nodiscard]] std::optional<MergeJob> find_pending(MergeJobId job_id) const;
    [[nodiscard]] const CascadeMetrics& metrics() const noexcept { return metrics_; }

  private:
    explicit Cascade(const CascadeOptions& options) : options_(options) {}

    [[nodiscard]] Status check_can_insert_id(SegmentId id) const;
    [[nodiscard]] StatusOr<std::uint64_t> compute_input_vectors(const MergeJob& job) const;
    void erase_inputs_locked(const MergeJob& job);

    CascadeOptions options_;
    // Sparse map keeps empty intermediate levels zero-cost even near UINT32_MAX.
    // Each bucket vector stays sorted by ascending registration_seq.
    std::map<std::uint32_t, std::vector<CascadeEntry>> levels_;
    std::unordered_map<SegmentId, std::uint32_t> id_to_level_;
    std::map<MergeJobId, MergeJob> pending_jobs_;
    MergeJobId next_job_id_ = 1;
    std::uint64_t next_seq_ = 1;
    CascadeMetrics metrics_;
};

} // namespace vdb::lsm
