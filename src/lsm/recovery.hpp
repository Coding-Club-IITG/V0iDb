#pragma once

// Crash recovery, orphaned-storage cleanup, WAL replay, and checkpoint management
// (Rishabh's recovery module).

#include "lsm_index.hpp"
#include "manifest.hpp"
#include "merge.hpp"

#include "vdb/clustering.hpp"
#include "vdb/config.hpp"
#include "vdb/segment.hpp"
#include "vdb/status.hpp"
#include "vdb/threading.hpp"
#include "vdb/types.hpp"
#include "vdb/wal.hpp"

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace vdb::lsm {

using SegmentOpener = std::function<StatusOr<std::shared_ptr<const Segment>>(
    const std::filesystem::path& segment_dir, SegmentId expected_id)>;

struct RecoveryOptions {
    std::filesystem::path index_dir;
    Config config;
    MutableSegmentFactory active_factory;
    std::shared_ptr<Wal> wal;
    ThreadPool* foreground_pool = nullptr;
    ThreadPool* background_pool = nullptr;
    std::shared_ptr<SegmentBuilder> segment_builder;
    // Optional override (for tests); if null, builds PersistentMergeBackend.
    std::shared_ptr<MergeBackend> custom_merge_backend;
    // Optional override (for tests); if null, opens on-disk segments via segment_io.
    SegmentOpener segment_opener;
    // Optional extra hook called on each seal after manifest commit.
    std::function<Status(const SealCommit&)> on_seal_hook;
    bool verify_segments_on_open = true;
    std::size_t max_retained_checkpoints = 4;
    std::optional<std::uint64_t> restore_checkpoint_id;
};

struct RecoveredIndex {
    std::shared_ptr<PersistenceCoordinator> coordinator;
    std::shared_ptr<MergeBackend> merge_backend;
    std::unique_ptr<CoreLsmIndex> index;
    GlobalManifest loaded_manifest;
    std::size_t replayed_wal_records = 0;
    std::size_t cleaned_orphans = 0;
};

// Removes orphaned .tmp files, unpublished staging directories, pending obsolete
// directories, and unreferenced segment directories absent from committed_manifest.
[[nodiscard]] StatusOr<std::size_t>
cleanup_orphaned_storage(const std::filesystem::path& index_dir,
                         const GlobalManifest& committed_manifest);

// Opens or recovers an index from index_dir, validates persistent configuration,
// cleans orphaned outputs, restores segments + tombstones + cascade, and replays
// outstanding WAL records without re-logging them.
[[nodiscard]] StatusOr<RecoveredIndex> recover_lsm_index(RecoveryOptions options);

// Creates a retained checkpoint of the durable manifest state. WAL truncation
// is only performed up to safe_durable_lsn (never past unsealed active writes).
[[nodiscard]] StatusOr<CheckpointEntry>
create_durable_checkpoint(PersistenceCoordinator& coordinator, Wal& wal, Lsn safe_durable_lsn,
                          bool truncate_wal_to_safe_lsn = false);

} // namespace vdb::lsm
