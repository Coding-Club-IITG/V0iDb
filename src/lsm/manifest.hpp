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

[[nodiscard]] Status write_file_atomic_durable(const std::filesystem::path& target, Blob bytes,
                                               const ManifestFaultHook& fault_hook = {});
[[nodiscard]] StatusOr<std::vector<std::byte>> read_file_bytes(const std::filesystem::path& path);

struct PersistenceCoordinatorOptions {
    std::filesystem::path index_dir;
    Config config;
    std::optional<GlobalManifest> initial_manifest;
    std::size_t max_retained_checkpoints = 4;
};

struct SealToken {
    std::uint64_t generation_at_start = 0;
};

struct MergePublishRequest {
    std::vector<SegmentId> retired_input_ids;
    std::optional<GlobalSegmentEntry> replacement;
    std::vector<VecId> reclaimed_ids;
    SegmentId next_segment_id_hint = 0;
};

// Serializes all manifest transitions (seals, merges, vacuums, checkpoints) and
// defers filesystem deletion of retired segment directories until all live
// std::shared_ptr<const Segment> snapshot pins are released.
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

    [[nodiscard]] SealToken begin_seal() const;
    [[nodiscard]] Status commit_seal(const SealCommit& commit, std::string relative_dir,
                                     std::optional<SealToken> token = std::nullopt);
    [[nodiscard]] Status commit_merge(const MergePublishRequest& request);
    [[nodiscard]] StatusOr<CheckpointEntry> create_checkpoint(Lsn wal_lsn);
    [[nodiscard]] Status mark_wal_truncated(Lsn through);

    [[nodiscard]] std::shared_ptr<const Segment>
    track_segment_lifetime(std::shared_ptr<const Segment> segment,
                           const std::filesystem::path& segment_dir);

    [[nodiscard]] GlobalManifest manifest_snapshot() const;
    [[nodiscard]] StatusOr<std::shared_ptr<const TombstoneSnapshot>> tombstone_snapshot() const;

    void set_fault_hook(ManifestFaultHook hook);

  private:
    struct RetirementToken {
        std::filesystem::path dir;
        std::atomic<bool> armed{false};
        ~RetirementToken();
    };

    struct MergeRetirementRecord {
        std::uint64_t generation = 0;
        std::vector<VecId> reclaimed_ids;
    };

    PersistenceCoordinator(std::filesystem::path index_dir, GlobalManifest manifest,
                           std::unique_ptr<TombstoneSet> tombstones,
                           std::size_t max_retained_checkpoints);

    [[nodiscard]] Status persist_manifest_locked(const GlobalManifest& next_manifest,
                                                 const ManifestFaultHook& hook);
    void prune_deleted_obsolete_dirs_locked(GlobalManifest& manifest) const;

    std::filesystem::path index_dir_;
    std::size_t max_retained_checkpoints_;
    mutable std::mutex mu_;
    GlobalManifest manifest_;
    std::unique_ptr<TombstoneSet> durable_tombstones_;
    std::deque<MergeRetirementRecord> recent_retirements_;
    std::unordered_map<SegmentId, std::weak_ptr<RetirementToken>> tracked_segments_;
    std::uint64_t next_checkpoint_id_ = 1;
    ManifestFaultHook fault_hook_;
};

} // namespace vdb::lsm
