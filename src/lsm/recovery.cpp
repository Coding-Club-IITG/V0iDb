#include "recovery.hpp"

#include "internals/platform/platform.h"
#include "internals/segment_store.hpp"

#include <algorithm>
#include <limits>
#include <system_error>
#include <unordered_set>
#include <utility>

namespace vdb::lsm {
namespace {

class RecoveryFileAccess final : public vdb::segment_io::FileAccess {
  public:
    StatusOr<std::unique_ptr<WritableFile>> create_new(const std::filesystem::path& path) override {
        return WritableFile::create_new(path);
    }
    StatusOr<std::unique_ptr<MappedFile>>
    open_readonly(const std::filesystem::path& path) override {
        return MappedFile::open_readonly(path);
    }
};

StatusOr<std::vector<VecId>> read_segment_physical_ids(const Segment& segment) {
    auto read_or = segment.read();
    if (!read_or.ok()) {
        return read_or.status();
    }
    const VectorStore& vectors = read_or.value()->vectors();
    if (vectors.size() > std::numeric_limits<RowId>::max()) {
        return Status{StatusCode::corrupt_data, "segment row count exceeds RowId"};
    }
    std::vector<VecId> ids;
    ids.reserve(static_cast<std::size_t>(vectors.size()));
    for (std::uint64_t r = 0; r < vectors.size(); ++r) {
        auto id_or = vectors.id(static_cast<RowId>(r));
        if (!id_or.ok()) {
            return id_or.status();
        }
        ids.push_back(id_or.value());
    }
    return ids;
}

StatusOr<std::vector<VecId>> extract_tombstone_ids(const TombstoneSet& set) {
    auto snap_or = set.snapshot();
    if (!snap_or.ok()) {
        return snap_or.status();
    }
    return snap_or.value()->to_vector();
}

} // namespace

StatusOr<std::size_t>
cleanup_orphaned_storage(const std::filesystem::path& index_dir,
                         const GlobalManifest& committed_manifest,
                         std::span<const std::string> protected_relative_dirs) {
    std::size_t cleaned = 0;
    std::error_code ec;

    if (std::filesystem::exists(index_dir, ec)) {
        if (auto st = vdb::internals::platform::cleanup_orphaned_tmp_files(index_dir); !st.ok()) {
            return st;
        }
    }
    const std::filesystem::path ckpts_dir = index_dir / "checkpoints";
    if (std::filesystem::exists(ckpts_dir, ec)) {
        if (auto st = vdb::internals::platform::cleanup_orphaned_tmp_files(ckpts_dir); !st.ok()) {
            return st;
        }
    }

    const std::filesystem::path staging_dir = index_dir / "staging";
    if (std::filesystem::exists(staging_dir, ec)) {
        for (const auto& entry : std::filesystem::directory_iterator(staging_dir, ec)) {
            std::filesystem::remove_all(entry.path(), ec);
            if (!ec) {
                ++cleaned;
            }
        }
    }

    std::unordered_set<std::string> live_rel_dirs;
    live_rel_dirs.reserve(committed_manifest.segments.size() + protected_relative_dirs.size());
    for (const auto& seg : committed_manifest.segments) {
        live_rel_dirs.insert(seg.relative_dir);
    }
    for (const auto& prot : protected_relative_dirs) {
        live_rel_dirs.insert(prot);
    }
    for (const auto& ckpt : committed_manifest.checkpoints) {
        auto ckpt_bytes_or = read_file_bytes(index_dir / ckpt.relative_path);
        if (!ckpt_bytes_or.ok()) {
            continue;
        }
        auto ckpt_manifest_or = decode_global_manifest(ckpt_bytes_or.value());
        if (!ckpt_manifest_or.ok()) {
            continue;
        }
        for (const auto& seg : ckpt_manifest_or.value().segments) {
            live_rel_dirs.insert(seg.relative_dir);
        }
    }

    for (const auto& obs_rel : committed_manifest.pending_obsolete_dirs) {
        if (live_rel_dirs.contains(obs_rel)) {
            continue;
        }
        const std::filesystem::path obs_path = index_dir / obs_rel;
        if (std::filesystem::exists(obs_path, ec)) {
            std::filesystem::remove_all(obs_path, ec);
            if (!ec) {
                ++cleaned;
            }
        }
    }

    const std::filesystem::path segments_dir = index_dir / "segments";
    if (std::filesystem::exists(segments_dir, ec)) {
        for (const auto& entry : std::filesystem::directory_iterator(segments_dir, ec)) {
            const std::string rel = "segments/" + entry.path().filename().string();
            if (!live_rel_dirs.contains(rel)) {
                std::filesystem::remove_all(entry.path(), ec);
                if (!ec) {
                    ++cleaned;
                }
            }
        }
    }

    return cleaned;
}

StatusOr<RecoveredIndex> recover_lsm_index(RecoveryOptions options) {
    if (options.index_dir.empty()) {
        return Status{StatusCode::invalid_argument, "index_dir is required"};
    }
    if (auto st = validate_lsm_config(options.config); !st.ok()) {
        return st;
    }
    if (!options.active_factory) {
        return Status{StatusCode::invalid_argument, "active_factory is required"};
    }
    if (!options.wal) {
        return Status{StatusCode::invalid_argument, "wal is required"};
    }
    if (options.foreground_pool == nullptr || options.background_pool == nullptr) {
        return Status{StatusCode::invalid_argument, "foreground and background pools are required"};
    }
    if (!options.custom_merge_backend && !options.segment_builder) {
        return Status{StatusCode::invalid_argument,
                      "segment_builder or custom_merge_backend is required"};
    }

    const bool require_disk = !options.allow_virtual_segments_for_testing;
    if (require_disk && options.segment_opener) {
        return Status{StatusCode::invalid_argument,
                      "custom segment_opener requires allow_virtual_segments_for_testing"};
    }

    std::optional<GlobalManifest> initial_override;
    std::optional<GlobalManifest> latest_before_restore;
    const std::filesystem::path manifest_file = options.index_dir / "MANIFEST";
    if (options.restore_checkpoint_id.has_value()) {
        auto primary_bytes_or = read_file_bytes(manifest_file);
        if (!primary_bytes_or.ok()) {
            return primary_bytes_or.status();
        }
        auto primary_or = decode_global_manifest(primary_bytes_or.value());
        if (!primary_or.ok()) {
            return primary_or.status();
        }
        if (auto st = validate_persistent_config(options.config, primary_or.value().config);
            !st.ok()) {
            return st;
        }
        const auto& ckpts = primary_or.value().checkpoints;
        const auto it = std::find_if(ckpts.begin(), ckpts.end(), [&](const CheckpointEntry& c) {
            return c.checkpoint_id == *options.restore_checkpoint_id;
        });
        if (it == ckpts.end()) {
            return Status{StatusCode::not_found, "requested checkpoint id not found in manifest"};
        }
        auto ckpt_bytes_or = read_file_bytes(options.index_dir / it->relative_path);
        if (!ckpt_bytes_or.ok()) {
            return ckpt_bytes_or.status();
        }
        auto ckpt_manifest_or = decode_global_manifest(ckpt_bytes_or.value());
        if (!ckpt_manifest_or.ok()) {
            return ckpt_manifest_or.status();
        }
        if (auto st = validate_persistent_config(options.config, ckpt_manifest_or.value().config);
            !st.ok()) {
            return st;
        }
        if (primary_or.value().wal_truncated_through >
            ckpt_manifest_or.value().wal_checkpoint_lsn) {
            return Status{StatusCode::failed_precondition,
                          "cannot restore checkpoint: required WAL history has already been "
                          "truncated past checkpoint LSN"};
        }
        // Carry over retained checkpoint metadata and ensure generation monotonicity once
        // restored manifest is published after full validation and WAL replay.
        ckpt_manifest_or.value().generation =
            std::max(ckpt_manifest_or.value().generation, primary_or.value().generation + 1U);
        latest_before_restore = std::move(primary_or).value();
        initial_override = std::move(ckpt_manifest_or).value();
    }

    auto coord_or = PersistenceCoordinator::create(PersistenceCoordinatorOptions{
        .index_dir = options.index_dir,
        .config = options.config,
        .initial_manifest = initial_override,
        .max_retained_checkpoints = options.max_retained_checkpoints,
        .require_on_disk_segments = require_disk,
    });
    if (!coord_or.ok()) {
        return coord_or.status();
    }
    std::shared_ptr<PersistenceCoordinator> coordinator = std::move(coord_or).value();
    GlobalManifest manifest = coordinator->manifest_snapshot();

    std::shared_ptr<MergeBackend> merge_backend = options.custom_merge_backend;
    if (!merge_backend) {
        auto backend_or = PersistentMergeBackend::create(PersistentMergeBackendOptions{
            .config = options.config,
            .builder = options.segment_builder,
            .foreground_pool = options.foreground_pool,
            .background_pool = options.background_pool,
            .coordinator = coordinator,
            .verify_on_disk_output = options.verify_segments_on_open || require_disk,
            .require_on_disk_segments = require_disk,
        });
        if (!backend_or.ok()) {
            return backend_or.status();
        }
        merge_backend = std::move(backend_or).value();
    }

    auto tomb_set_or = TombstoneSet::deserialize(manifest.tombstone_blob);
    if (!tomb_set_or.ok()) {
        return tomb_set_or.status();
    }
    auto tomb_ids_or = extract_tombstone_ids(*tomb_set_or.value());
    if (!tomb_ids_or.ok()) {
        return tomb_ids_or.status();
    }

    CoreLsmRestoreState restore_state;
    restore_state.next_segment_id = manifest.next_segment_id;
    restore_state.wal_checkpoint_lsn = manifest.wal_checkpoint_lsn;
    restore_state.wal_flushed_lsn = manifest.wal_checkpoint_lsn;
    restore_state.tombstone_ids = std::move(tomb_ids_or).value();
    restore_state.sealed_segments.reserve(manifest.segments.size());
    restore_state.reclaimed_watermarks.reserve(manifest.reclaimed_watermarks.size());
    for (const auto& wm : manifest.reclaimed_watermarks) {
        restore_state.reclaimed_watermarks.push_back(
            CoreLsmRestoredReclaimWatermark{wm.id, wm.wal_lsn});
    }

    RecoveryFileAccess files;
    for (const auto& entry : manifest.segments) {
        const std::filesystem::path seg_dir = options.index_dir / entry.relative_dir;
        std::shared_ptr<const Segment> opened;
        if (options.segment_opener) {
            auto seg_or = options.segment_opener(seg_dir, entry.id);
            if (!seg_or.ok()) {
                return seg_or.status();
            }
            opened = std::move(seg_or).value();
        } else {
            if (options.verify_segments_on_open || require_disk) {
                if (auto st = vdb::segment_io::verify_segment_files(seg_dir, files); !st.ok()) {
                    return st;
                }
            }
            auto seg_or = vdb::segment_io::open_segment(seg_dir);
            if (!seg_or.ok()) {
                return seg_or.status();
            }
            opened = std::move(seg_or).value();
        }
        if (!opened || opened->id() != entry.id) {
            return Status{StatusCode::corrupt_data,
                          "opened segment id mismatch against global manifest"};
        }
        const std::filesystem::path tracked_path = require_disk ? seg_dir : std::filesystem::path{};
        opened = coordinator->track_segment_lifetime(std::move(opened), tracked_path);

        auto phys_or = read_segment_physical_ids(*opened);
        if (!phys_or.ok()) {
            return phys_or.status();
        }
        if (phys_or.value().size() != entry.vector_count) {
            return Status{StatusCode::corrupt_data,
                          "segment vector count mismatch against global manifest"};
        }

        restore_state.sealed_segments.push_back(CoreLsmRestoredSegment{
            .id = entry.id,
            .level = entry.level,
            .segment = std::move(opened),
            .physical_ids = std::move(phys_or).value(),
        });
    }

    auto on_seal_hook = options.on_seal_hook;
    CoreLsmDependencies deps;
    deps.config = options.config;
    deps.active_factory = std::move(options.active_factory);
    deps.wal = options.wal;
    deps.background_pool = options.background_pool;
    deps.merge_backend = merge_backend;

    CoreLsmPersistenceHooks hooks;
    hooks.begin_seal_token = [coordinator]() -> std::uint64_t {
        return coordinator->begin_seal().generation_at_start;
    };
    hooks.seal_persistence_with_token =
        [coordinator, on_seal_hook](const SealCommit& commit, std::uint64_t seal_token) -> Status {
        if (on_seal_hook) {
            if (auto st = on_seal_hook(commit); !st.ok()) {
                return st;
            }
        }
        return coordinator->commit_seal(
            commit, coordinator->segment_relative_dir(commit.segment_id), SealToken{seal_token});
    };
    hooks.seal_segment_tracker =
        [coordinator, require_disk](
            SegmentId id,
            std::shared_ptr<const Segment> sealed) -> StatusOr<std::shared_ptr<const Segment>> {
        const std::filesystem::path tracked_dir =
            require_disk ? coordinator->segment_path(id) : std::filesystem::path{};
        return coordinator->track_segment_lifetime(std::move(sealed), tracked_dir);
    };
    hooks.on_merge_published = [coordinator](MergeJobId job_id) {
        coordinator->acknowledge_merge_published(job_id);
    };
    hooks.prepare_wal_truncation = [coordinator](Lsn through) -> Status {
        return coordinator->mark_wal_truncated(through);
    };

    auto index_or =
        CoreLsmIndex::restore(std::move(deps), std::move(restore_state), std::move(hooks));
    if (!index_or.ok()) {
        return index_or.status();
    }
    std::unique_ptr<CoreLsmIndex> index = std::move(index_or).value();

    // Replay outstanding WAL operations (wal_checkpoint_lsn, tail] without re-logging.
    // Perform orphan cleanup only AFTER segment validation and WAL replay succeed so
    // failed recovery or failed checkpoint restore never deletes committed segments.
    std::size_t replayed = 0;
    auto replay_or = options.wal->replay(manifest.wal_checkpoint_lsn);
    if (!replay_or.ok()) {
        return replay_or.status();
    }
    const std::unique_ptr<WalReplay>& iter = replay_or.value();
    while (true) {
        auto next_or = iter->next();
        if (!next_or.ok()) {
            return next_or.status();
        }
        const auto& record = next_or.value();
        if (!record.has_value()) {
            break;
        }
        if (auto st = index->replay_record(*record); !st.ok()) {
            return st;
        }
        ++replayed;
    }

    if (latest_before_restore.has_value()) {
        const GlobalManifest current_snap = coordinator->manifest_snapshot();
        auto enc_or = encode_global_manifest(current_snap);
        if (!enc_or.ok()) {
            return enc_or.status();
        }
        if (auto st = write_file_atomic_durable(coordinator->manifest_path(), enc_or.value());
            !st.ok()) {
            return st;
        }
        manifest = current_snap;
    } else {
        manifest = coordinator->manifest_snapshot();
    }

    const std::vector<std::string> protected_dirs =
        coordinator->protected_checkpoint_segment_dirs();
    auto cleaned_or = cleanup_orphaned_storage(options.index_dir, manifest, protected_dirs);
    if (!cleaned_or.ok()) {
        return cleaned_or.status();
    }

    RecoveredIndex out;
    out.coordinator = std::move(coordinator);
    out.merge_backend = std::move(merge_backend);
    out.index = std::move(index);
    out.loaded_manifest = std::move(manifest);
    out.replayed_wal_records = replayed;
    out.cleaned_orphans = cleaned_or.value();
    return out;
}

StatusOr<CheckpointEntry> create_durable_checkpoint(PersistenceCoordinator& coordinator, Wal& wal,
                                                    Lsn safe_durable_lsn,
                                                    bool truncate_wal_to_safe_lsn) {
    const GlobalManifest current = coordinator.manifest_snapshot();
    if (safe_durable_lsn > current.wal_checkpoint_lsn) {
        return Status{StatusCode::failed_precondition,
                      "cannot advance checkpoint or truncate WAL past durable manifest "
                      "wal_checkpoint_lsn"};
    }
    if (safe_durable_lsn > 0U) {
        if (auto st = wal.flush(safe_durable_lsn); !st.ok()) {
            return st;
        }
    }
    auto ckpt_or = coordinator.create_checkpoint(safe_durable_lsn);
    if (!ckpt_or.ok()) {
        return ckpt_or.status();
    }
    if (truncate_wal_to_safe_lsn && safe_durable_lsn > 0U) {
        // Persist the conservative truncation boundary BEFORE reclaiming WAL bytes so an
        // uncertain or failed boundary update never truncates history needed by retained
        // checkpoints, and a subsequent truncate failure keeps older restores rejected.
        if (auto st = coordinator.mark_wal_truncated(safe_durable_lsn); !st.ok()) {
            return st;
        }
        if (auto st = wal.truncate(safe_durable_lsn); !st.ok()) {
            return st;
        }
    }
    return ckpt_or;
}

StatusOr<CheckpointEntry> create_durable_checkpoint(PersistenceCoordinator& coordinator, Wal& wal,
                                                    const CoreLsmIndex& index,
                                                    bool truncate_wal_to_durable_lsn) {
    const Lsn safe_lsn =
        std::min(index.durable_wal_lsn(), coordinator.manifest_snapshot().wal_checkpoint_lsn);
    return create_durable_checkpoint(coordinator, wal, safe_lsn, truncate_wal_to_durable_lsn);
}

} // namespace vdb::lsm
