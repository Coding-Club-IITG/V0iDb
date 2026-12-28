#pragma once

// Global LSM manifest encoding, durable atomic publication, and deferred
// obsolete-segment retirement (Rishabh's persistence module).

#include "lsm_index.hpp"
#include "tombstones.hpp"

#include "vdb/config.hpp"
#include "vdb/status.hpp"
#include "vdb/types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace vdb::lsm {

struct GlobalSegmentEntry {
    SegmentId id = 0;
    std::uint32_t level = 0;
    std::uint64_t vector_count = 0;
    std::uint64_t live_vectors = 0;
    std::string relative_dir;
};

struct CheckpointEntry {
    std::uint64_t checkpoint_id = 0;
    std::uint64_t manifest_generation = 0;
    Lsn wal_lsn = 0;
    std::string relative_path;
};

struct ReclaimedWatermark {
    VecId id = 0;
    Lsn wal_lsn = 0;
};

struct GlobalManifest {
    std::uint32_t format_version = 1;
    std::uint64_t generation = 1;
    Config config;
    SegmentId next_segment_id = 1;
    Lsn wal_checkpoint_lsn = 0;
    Lsn wal_truncated_through = 0;
    std::vector<GlobalSegmentEntry> segments;
    std::vector<std::byte> tombstone_blob;
    std::vector<CheckpointEntry> checkpoints;
    std::vector<std::string> pending_obsolete_dirs;
    std::vector<ReclaimedWatermark> reclaimed_watermarks;
};

enum class DurableWritePhase : std::uint8_t {
    not_started_or_before_replace,
    replaced_on_disk,
};

struct DurableWriteResult {
    Status status;
    DurableWritePhase phase = DurableWritePhase::not_started_or_before_replace;

    [[nodiscard]] bool replaced_on_disk() const noexcept {
        return phase == DurableWritePhase::replaced_on_disk;
    }
};

struct MergeCommitResult {
    Status status;
    MergeOutcomeState outcome = MergeOutcomeState::failed_before_commit;
};

// Fault injection hook invoked during atomic durable writes for crash testing.
// Stages: "before_write", "before_replace", "after_replace".
using ManifestFaultHook = std::function<Status(std::string_view stage)>;

[[nodiscard]] Status validate_relative_path(std::string_view rel);
[[nodiscard]] Status validate_lsm_config(const Config& config);
[[nodiscard]] StatusOr<std::uint32_t> lsm_padded_dimension(std::uint32_t dimension);
[[nodiscard]] Status validate_persistent_config(const Config& expected, const Config& loaded);
[[nodiscard]] StatusOr<std::vector<std::byte>>
encode_global_manifest(const GlobalManifest& manifest);
[[nodiscard]] StatusOr<GlobalManifest> decode_global_manifest(Blob bytes);

[[nodiscard]] DurableWriteResult
write_file_atomic_durable_with_outcome(const std::filesystem::path& target, Blob bytes,
                                       const ManifestFaultHook& fault_hook = {});
[[nodiscard]] Status write_file_atomic_durable(const std::filesystem::path& target, Blob bytes,
                                               const ManifestFaultHook& fault_hook = {});
[[nodiscard]] StatusOr<std::vector<std::byte>> read_file_bytes(const std::filesystem::path& path);

struct PersistenceCoordinatorOptions {
    std::filesystem::path index_dir;
    Config config;
    std::optional<GlobalManifest> initial_manifest;
    std::size_t max_retained_checkpoints = 4;
    // Production mode verifies on-disk segment files before committing manifest entries.
    bool require_on_disk_segments = true;
};

struct SealToken {
    std::uint64_t generation_at_start = 0;
};

struct MergePublishRequest {
    MergeJobId job_id = 0;
    std::vector<SegmentId> retired_input_ids;
    std::optional<GlobalSegmentEntry> replacement;
    std::vector<VecId> reclaimed_ids;
    Lsn reclaimed_through_lsn = 0;
    SegmentId next_segment_id_hint = 0;
};

// Serializes all manifest transitions (seals, merges, vacuums, checkpoints) and
// defers filesystem deletion of retired segment directories until both live
// Segment handles and SegmentRead guards are released.
class PersistenceCoordinator final {
  public:
    static StatusOr<std::shared_ptr<PersistenceCoordinator>>
    create(PersistenceCoordinatorOptions options);

    PersistenceCoordinator(const PersistenceCoordinator&) = delete;
    PersistenceCoordinator& operator=(const PersistenceCoordinator&) = delete;

    [[nodiscard]] std::filesystem::path index_dir() const;
    [[nodiscard]] std::filesystem::path manifest_path() const;
    [[nodiscard]] std::filesystem::path segment_path(SegmentId id) const;
    [[nodiscard]] std::string segment_relative_dir(SegmentId id) const;
    [[nodiscard]] bool require_on_disk_segments() const noexcept;
    [[nodiscard]] bool is_poisoned() const;

    [[nodiscard]] SealToken begin_seal() const;
    [[nodiscard]] Status commit_seal(const SealCommit& commit, std::string relative_dir,
                                     std::optional<SealToken> token = std::nullopt);
    [[nodiscard]] MergeCommitResult commit_merge_with_outcome(const MergePublishRequest& request);
    [[nodiscard]] Status commit_merge(const MergePublishRequest& request);
    void acknowledge_merge_published(MergeJobId job_id);
    [[nodiscard]] StatusOr<CheckpointEntry> create_checkpoint();
    [[nodiscard]] StatusOr<CheckpointEntry> create_checkpoint(Lsn wal_lsn);
    // Persists a conservative WAL truncation boundary BEFORE calling Wal::truncate().
    // Once replaced on disk, history <= through may be unavailable even if truncation fails.
    [[nodiscard]] Status mark_wal_truncated(Lsn through);

    [[nodiscard]] std::shared_ptr<const Segment>
    track_segment_lifetime(std::shared_ptr<const Segment> segment,
                           const std::filesystem::path& segment_dir);

    [[nodiscard]] GlobalManifest manifest_snapshot() const;
    [[nodiscard]] std::vector<std::string> protected_checkpoint_segment_dirs() const;
    [[nodiscard]] StatusOr<std::shared_ptr<const TombstoneSnapshot>> tombstone_snapshot() const;

    void set_fault_hook(ManifestFaultHook hook);

  private:
    struct RetirementToken {
        std::filesystem::path dir;
        std::atomic<bool> armed{false};
        ~RetirementToken();
    };

    struct MergeRetirementRecord {
        std::uint64_t fence_epoch = 0;
        std::vector<VecId> reclaimed_ids;
    };

    PersistenceCoordinator(
        std::filesystem::path index_dir, GlobalManifest manifest,
        std::unique_ptr<TombstoneSet> tombstones, std::size_t max_retained_checkpoints,
        bool require_on_disk_segments,
        std::unordered_map<std::uint64_t, std::vector<std::string>> checkpoint_segment_dirs);

    [[nodiscard]] DurableWriteResult persist_manifest_locked(const GlobalManifest& next_manifest,
                                                             const ManifestFaultHook& hook);
    void latch_post_replace_poison_locked(const Status& status,
                                          const GlobalManifest& committed_manifest);
    void prune_deleted_obsolete_dirs_locked(GlobalManifest& manifest) const;
    [[nodiscard]] bool is_protected_by_checkpoint_locked(std::string_view relative_dir,
                                                         std::uint64_t ignore_ckpt_id = 0) const;

    std::filesystem::path index_dir_;
    std::size_t max_retained_checkpoints_;
    bool require_on_disk_segments_;
    mutable std::mutex mu_;
    GlobalManifest manifest_;
    std::unique_ptr<TombstoneSet> durable_tombstones_;
    bool persistence_poisoned_ = false;
    Status persistence_poison_status_;
    std::uint64_t retirement_fence_epoch_ = 1;
    std::uint64_t min_retained_fence_epoch_ = 0;
    std::unordered_map<MergeJobId, std::vector<VecId>> pending_publication_retirements_;
    std::deque<MergeRetirementRecord> recent_retirements_;
    std::unordered_map<SegmentId, std::weak_ptr<RetirementToken>> tracked_segments_;
    std::unordered_map<std::uint64_t, std::vector<std::string>> checkpoint_segment_dirs_;
    std::unordered_map<std::string, std::weak_ptr<RetirementToken>> checkpoint_held_tokens_;
    std::uint64_t next_checkpoint_id_ = 1;
    ManifestFaultHook fault_hook_;
};

} // namespace vdb::lsm
