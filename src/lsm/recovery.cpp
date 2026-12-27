#include "recovery.hpp"

#include "internals/platform/platform.h"
#include "internals/segment_store.hpp"

#include <algorithm>
#include <charconv>
#include <limits>
#include <system_error>
#include <unordered_map>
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

void fold_manifest_high_water(const GlobalManifest& m, SegmentId& next_id) noexcept {
    next_id = std::max(next_id, m.next_segment_id);
    for (const auto& seg : m.segments) {
        if (seg.id < std::numeric_limits<SegmentId>::max()) {
            next_id = std::max(next_id, seg.id + 1U);
        }
    }
}

void fold_checkpoint_manifests_high_water(const std::filesystem::path& index_dir,
                                          std::span<const CheckpointEntry> checkpoints,
                                          SegmentId& next_id) {
    for (const auto& ckpt : checkpoints) {
        auto bytes_or = read_file_bytes(index_dir / ckpt.relative_path);
        if (!bytes_or.ok()) {
            continue;
        }
        auto decoded_or = decode_global_manifest(bytes_or.value());
        if (!decoded_or.ok()) {
            continue;
        }
        fold_manifest_high_water(decoded_or.value(), next_id);
    }
}

void fold_existing_segment_dirs_high_water(const std::filesystem::path& index_dir,
                                           SegmentId& next_id) {
    std::error_code ec;
    const std::filesystem::path segs_dir = index_dir / "segments";
    if (!std::filesystem::exists(segs_dir, ec)) {
        return;
    }
    for (const auto& entry : std::filesystem::directory_iterator(segs_dir, ec)) {
        if (ec) {
            break;
        }
        const std::string name = entry.path().filename().string();
        constexpr std::string_view kPrefix = "seg_";
        if (!name.starts_with(kPrefix) || name.size() == kPrefix.size()) {
            continue;
        }
        SegmentId parsed = 0;
        const char* begin = name.data() + kPrefix.size();
        const char* end = name.data() + name.size();
        const auto [ptr, conv_ec] = std::from_chars(begin, end, parsed);
        if (conv_ec == std::errc{} && ptr == end &&
            parsed < std::numeric_limits<SegmentId>::max()) {
            next_id = std::max(next_id, parsed + 1U);
        }
    }
}

Status promote_staged_segment_dir(const std::filesystem::path& staging_dir,
                                  const std::filesystem::path& final_dir) {
    std::error_code ec;
    if (std::filesystem::exists(final_dir, ec)) {
        return {StatusCode::already_exists,
                "staged recovery target segment directory already exists: " + final_dir.string()};
    }
    if (!final_dir.parent_path().empty()) {
        std::filesystem::create_directories(final_dir.parent_path(), ec);
        if (ec) {
            return {StatusCode::io_error, "failed to create segments directory: " + ec.message()};
        }
    }
    std::filesystem::rename(staging_dir, final_dir, ec);
    if (ec) {
        return {StatusCode::io_error, "failed to promote staged recovery segment: " + ec.message()};
    }
    if (!final_dir.parent_path().empty()) {
        if (auto st = vdb::internals::platform::sync_directory(final_dir.parent_path()); !st.ok()) {
            return st;
        }
    }
    return {};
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

    std::optional<GlobalManifest> latest_before_restore;
    GlobalManifest manifest;
    const std::filesystem::path manifest_file = options.index_dir / "MANIFEST";
    std::error_code exists_ec;
    const bool manifest_existed = std::filesystem::exists(manifest_file, exists_ec);
    if (exists_ec) {
        return Status{StatusCode::io_error,
                      "failed to inspect manifest path: " + exists_ec.message()};
    }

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
        // Carry over retained checkpoint metadata and conservative truncation boundary; do not
        // write MANIFEST until all segments are validated and full WAL replay succeeds.
        manifest = std::move(ckpt_manifest_or).value();
        latest_before_restore = std::move(primary_or).value();
        manifest.wal_truncated_through =
            std::max(manifest.wal_truncated_through, latest_before_restore->wal_truncated_through);
        manifest.checkpoints = latest_before_restore->checkpoints;
        manifest.generation = std::max(manifest.generation, latest_before_restore->generation + 1U);
    } else if (manifest_existed) {
        auto bytes_or = read_file_bytes(manifest_file);
        if (!bytes_or.ok()) {
            return bytes_or.status();
        }
        auto decoded_or = decode_global_manifest(bytes_or.value());
        if (!decoded_or.ok()) {
            return decoded_or.status();
        }
        manifest = std::move(decoded_or).value();
        if (auto st = validate_persistent_config(options.config, manifest.config); !st.ok()) {
            return st;
        }
    } else {
        TombstoneSet empty_tombstones;
        auto snap_or = empty_tombstones.snapshot();
        if (!snap_or.ok()) {
            return snap_or.status();
        }
        auto blob_or = TombstoneSet::serialize(*snap_or.value());
        if (!blob_or.ok()) {
            return blob_or.status();
        }
        manifest.format_version = 1U;
        manifest.generation = 1U;
        manifest.config = options.config;
        manifest.next_segment_id = 1U;
        manifest.wal_checkpoint_lsn = 0U;
        manifest.wal_truncated_through = 0U;
        manifest.tombstone_blob = std::move(blob_or).value();
    }

    // Compute a collision-free high-water mark strictly above the active manifest, the
    // pre-restore latest manifest, every retained checkpoint, and existing segment directories.
    SegmentId next_segment_id = 1U;
    fold_manifest_high_water(manifest, next_segment_id);
    fold_checkpoint_manifests_high_water(options.index_dir, manifest.checkpoints, next_segment_id);
    if (latest_before_restore.has_value()) {
        fold_manifest_high_water(*latest_before_restore, next_segment_id);
        fold_checkpoint_manifests_high_water(options.index_dir, latest_before_restore->checkpoints,
                                             next_segment_id);
    }
    fold_existing_segment_dirs_high_water(options.index_dir, next_segment_id);

    auto staged_tombstones_or = TombstoneSet::deserialize(manifest.tombstone_blob);
    if (!staged_tombstones_or.ok()) {
        return staged_tombstones_or.status();
    }
    std::unique_ptr<TombstoneSet> staged_tombstones = std::move(staged_tombstones_or).value();
    auto initial_tomb_ids_or = extract_tombstone_ids(*staged_tombstones);
    if (!initial_tomb_ids_or.ok()) {
        return initial_tomb_ids_or.status();
    }
    std::unordered_set<VecId> staged_tomb_cache(initial_tomb_ids_or.value().begin(),
                                                initial_tomb_ids_or.value().end());
    std::vector<std::byte> sealed_tombstone_blob = manifest.tombstone_blob;

    // Declare cleanup guard BEFORE segment handles so Windows releases mapped files before
    // remove_all() deletes any unpublished directories created by a failed replay.
    struct StagedDirCleanup {
        std::vector<std::filesystem::path> paths;
        bool armed = true;
        ~StagedDirCleanup() {
            if (!armed) {
                return;
            }
            try {
                std::error_code ec;
                for (const auto& p : paths) {
                    std::filesystem::remove_all(p, ec);
                }
            } catch (...) { // NOLINT(bugprone-empty-catch)
                // Unwinding cleanup must not throw.
            }
        }
    } staged_cleanup;

    std::vector<CoreLsmRestoredSegment> staged_sealed;
    staged_sealed.reserve(manifest.segments.size());
    std::vector<GlobalSegmentEntry> staged_manifest_segments = manifest.segments;
    std::unordered_map<VecId, SegmentId> staged_id_owner;
    std::unordered_map<VecId, Lsn> staged_watermarks;
    for (const auto& wm : manifest.reclaimed_watermarks) {
        if (wm.wal_lsn > manifest.wal_checkpoint_lsn) {
            auto& slot = staged_watermarks[wm.id];
            slot = std::max(slot, wm.wal_lsn);
        }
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
        auto phys_or = read_segment_physical_ids(*opened);
        if (!phys_or.ok()) {
            return phys_or.status();
        }
        if (phys_or.value().size() != entry.vector_count) {
            return Status{StatusCode::corrupt_data,
                          "segment vector count mismatch against global manifest"};
        }
        for (const VecId ext_id : phys_or.value()) {
            if (!staged_id_owner.emplace(ext_id, entry.id).second) {
                return Status{StatusCode::corrupt_data,
                              "duplicate physical vector id across recovered segments"};
            }
        }
        staged_sealed.push_back(CoreLsmRestoredSegment{
            .id = entry.id,
            .level = entry.level,
            .segment = std::move(opened),
            .physical_ids = std::move(phys_or).value(),
        });
    }

    // Stage WAL replay (wal_checkpoint_lsn, tail] completely outside live manifest publication,
    // WAL truncation, orphan cleanup, and background merge scheduling.
    struct StagedNewSeal {
        SegmentId id = 0;
        std::size_t sealed_index = 0;
        SealCommit commit;
        std::filesystem::path staging_dir;
        std::filesystem::path final_dir;
    };
    std::vector<StagedNewSeal> newly_sealed;

    std::shared_ptr<MutableSegment> active;
    SegmentId active_id = 0;
    std::vector<VecId> active_physical_ids;
    std::uint64_t active_live = 0;
    Lsn last_seq = manifest.wal_checkpoint_lsn;
    Lsn last_wal_lsn = manifest.wal_checkpoint_lsn;
    Lsn durable_lsn = manifest.wal_checkpoint_lsn;
    std::size_t replayed = 0;
    std::uint64_t recovery_stage_attempt = 1;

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
        const auto& opt_rec = next_or.value();
        if (!opt_rec.has_value()) {
            break;
        }
        const WalRecordView& record = *opt_rec;
        if (record.sequence == 0U || record.sequence <= last_seq) {
            return Status{StatusCode::corrupt_data, "WAL sequence out of order during replay"};
        }

        if (record.operation == WalOperation::insert) {
            if (record.vector.size() != options.config.dimension) {
                return Status{StatusCode::corrupt_data, "replayed WAL insert has wrong dimension"};
            }
            if (record.metadata.size() > options.config.metadata_size_cap) {
                return Status{StatusCode::corrupt_data, "replayed WAL insert metadata exceeds cap"};
            }
            if (staged_id_owner.contains(record.id)) {
                return Status{StatusCode::already_exists,
                              "vector id already present during replay: " +
                                  std::to_string(record.id)};
            }
            if (!active) {
                active_id = next_segment_id++;
                auto active_or = options.active_factory(active_id);
                if (!active_or.ok()) {
                    return active_or.status();
                }
                if (!active_or.value() || active_or.value()->id() != active_id) {
                    return Status{StatusCode::internal,
                                  "active_factory returned null or unexpected segment id"};
                }
                active = std::move(active_or).value();
            }
            Counters local_counters;
            if (auto st = active->insert(record.vector, record.id, record.metadata, local_counters);
                !st.ok()) {
                return st;
            }
            staged_id_owner.emplace(record.id, active_id);
            active_physical_ids.push_back(record.id);
            ++active_live;
            last_seq = record.sequence;
            last_wal_lsn = record.sequence;

            if (active_physical_ids.size() >= options.config.seal_threshold) {
                auto sealed_or = active->finalize();
                if (!sealed_or.ok()) {
                    return sealed_or.status();
                }
                std::shared_ptr<const Segment> sealed = std::move(sealed_or).value();
                if (!sealed || sealed->id() != active_id) {
                    return Status{StatusCode::internal, "finalize() returned invalid segment"};
                }
                active.reset();

                const std::string rel_dir = "segments/seg_" + std::to_string(active_id);
                const std::filesystem::path final_dir = options.index_dir / rel_dir;
                std::filesystem::path staging_dir;

                if (options.seal_segment_persister) {
                    staging_dir = options.index_dir / "staging" /
                                  ("recovery_seg_" + std::to_string(active_id) + "_" +
                                   std::to_string(recovery_stage_attempt++));
                    std::error_code dir_ec;
                    std::filesystem::create_directories(staging_dir, dir_ec);
                    if (dir_ec) {
                        return Status{StatusCode::io_error,
                                      "failed to create recovery staging dir: " + dir_ec.message()};
                    }
                    staged_cleanup.paths.push_back(staging_dir);
                    auto persisted_or = options.seal_segment_persister(*sealed, active_id,
                                                                       staging_dir, options.config);
                    if (!persisted_or.ok() || !persisted_or.value() ||
                        persisted_or.value()->id() != active_id) {
                        return !persisted_or.ok()
                                   ? persisted_or.status()
                                   : Status{StatusCode::internal,
                                            "seal_segment_persister returned invalid segment"};
                    }
                    sealed = std::move(persisted_or).value();
                    if (require_disk) {
                        if (auto st = vdb::segment_io::verify_segment_files(staging_dir, files);
                            !st.ok()) {
                            return st;
                        }
                    }
                } else if (require_disk) {
                    std::error_code seg_ec;
                    if (!std::filesystem::exists(final_dir / "manifest.json", seg_ec)) {
                        return Status{StatusCode::failed_precondition,
                                      "production recovery seal requires on-disk segment files"};
                    }
                    // active_id >= high-water mark, so final_dir is newly created by this replay
                    // and safe to delete if replay fails before manifest replacement.
                    staged_cleanup.paths.push_back(final_dir);
                    if (auto st = vdb::segment_io::verify_segment_files(final_dir, files);
                        !st.ok()) {
                        return st;
                    }
                }

                auto tomb_snap_or = staged_tombstones->snapshot();
                if (!tomb_snap_or.ok()) {
                    return tomb_snap_or.status();
                }
                auto tomb_blob_or = TombstoneSet::serialize(*tomb_snap_or.value());
                if (!tomb_blob_or.ok()) {
                    return tomb_blob_or.status();
                }
                sealed_tombstone_blob = std::move(tomb_blob_or).value();
                durable_lsn = record.sequence;
                std::erase_if(staged_watermarks,
                              [durable_lsn](const auto& kv) { return kv.second <= durable_lsn; });

                const std::size_t vec_count = active_physical_ids.size();
                staged_manifest_segments.push_back(GlobalSegmentEntry{
                    .id = active_id,
                    .level = 0U,
                    .vector_count = vec_count,
                    .live_vectors = active_live,
                    .relative_dir = rel_dir,
                });
                const std::size_t sealed_idx = staged_sealed.size();
                staged_sealed.push_back(CoreLsmRestoredSegment{
                    .id = active_id,
                    .level = 0U,
                    .segment = sealed,
                    .physical_ids = std::move(active_physical_ids),
                });
                newly_sealed.push_back(StagedNewSeal{
                    .id = active_id,
                    .sealed_index = sealed_idx,
                    .commit = SealCommit{active_id, sealed, durable_lsn, active_live,
                                         std::move(tomb_snap_or).value()},
                    .staging_dir = std::move(staging_dir),
                    .final_dir = final_dir,
                });
                active_id = 0;
                active_physical_ids.clear();
                active_live = 0;
            }
        } else if (record.operation == WalOperation::remove) {
            if (!record.vector.empty() || !record.metadata.empty()) {
                return Status{StatusCode::corrupt_data,
                              "replayed WAL remove must not carry vector or metadata"};
            }
            const auto owner_it = staged_id_owner.find(record.id);
            if (owner_it == staged_id_owner.end()) {
                const auto wm_it = staged_watermarks.find(record.id);
                if (wm_it != staged_watermarks.end() && record.sequence <= wm_it->second) {
                    last_seq = record.sequence;
                    last_wal_lsn = record.sequence;
                    ++replayed;
                    continue;
                }
                return Status{StatusCode::not_found,
                              "replayed remove references unknown vector id"};
            }
            if (!staged_tomb_cache.contains(record.id)) {
                if (auto st = staged_tombstones->add(record.id); !st.ok()) {
                    return st;
                }
                staged_tomb_cache.insert(record.id);
                if (owner_it->second == active_id && active) {
                    if (active_live == 0U) {
                        return Status{StatusCode::internal,
                                      "active live count already zero during replay remove"};
                    }
                    --active_live;
                } else {
                    const auto seg_it = std::find_if(
                        staged_manifest_segments.begin(), staged_manifest_segments.end(),
                        [&](const GlobalSegmentEntry& e) { return e.id == owner_it->second; });
                    if (seg_it == staged_manifest_segments.end() || seg_it->live_vectors == 0U) {
                        return Status{StatusCode::internal,
                                      "sealed live count missing or zero during replay remove"};
                    }
                    --seg_it->live_vectors;
                }
            }
            last_seq = record.sequence;
            last_wal_lsn = record.sequence;
        } else {
            return Status{StatusCode::corrupt_data, "unknown WAL operation during replay"};
        }
        ++replayed;
    }

    // All replay records validated and staged. Promote staged segment dirs, invoke on_seal_hook,
    // and publish ONE atomic MANIFEST update when creating a fresh manifest, restoring a
    // checkpoint, or sealing one or more segments during replay.
    const bool need_manifest_write =
        !manifest_existed || latest_before_restore.has_value() || !newly_sealed.empty();
    GlobalManifest committed_manifest = manifest;
    if (need_manifest_write) {
        if (!manifest_existed && newly_sealed.empty()) {
            committed_manifest.generation = 1U;
        } else {
            const std::uint64_t base_gen =
                latest_before_restore.has_value()
                    ? std::max(manifest.generation, latest_before_restore->generation)
                    : manifest.generation;
            committed_manifest.generation = base_gen + 1U;
        }
        committed_manifest.next_segment_id = next_segment_id;
        committed_manifest.wal_checkpoint_lsn = durable_lsn;
        committed_manifest.segments = staged_manifest_segments;
        committed_manifest.tombstone_blob = sealed_tombstone_blob;
        committed_manifest.reclaimed_watermarks.clear();
        for (const auto& [wm_id, wm_lsn] : staged_watermarks) {
            if (wm_lsn > durable_lsn) {
                committed_manifest.reclaimed_watermarks.push_back(
                    ReclaimedWatermark{wm_id, wm_lsn});
            }
        }
        if (latest_before_restore.has_value()) {
            committed_manifest.checkpoints = latest_before_restore->checkpoints;
            std::unordered_set<std::string> next_dirs;
            for (const auto& s : committed_manifest.segments) {
                next_dirs.insert(s.relative_dir);
            }
            for (const auto& obs : latest_before_restore->pending_obsolete_dirs) {
                if (std::find(committed_manifest.pending_obsolete_dirs.begin(),
                              committed_manifest.pending_obsolete_dirs.end(),
                              obs) == committed_manifest.pending_obsolete_dirs.end()) {
                    committed_manifest.pending_obsolete_dirs.push_back(obs);
                }
            }
            for (const auto& old_seg : latest_before_restore->segments) {
                if (!next_dirs.contains(old_seg.relative_dir) &&
                    std::find(committed_manifest.pending_obsolete_dirs.begin(),
                              committed_manifest.pending_obsolete_dirs.end(),
                              old_seg.relative_dir) ==
                        committed_manifest.pending_obsolete_dirs.end()) {
                    committed_manifest.pending_obsolete_dirs.push_back(old_seg.relative_dir);
                }
            }
        }

        // Promote any persisted staging dirs into segments/seg_<id>/ and reopen from final path.
        for (auto& ns : newly_sealed) {
            if (!ns.staging_dir.empty()) {
                // Release mapped handles into staging_dir before renaming on Windows.
                ns.commit.segment.reset();
                staged_sealed[ns.sealed_index].segment.reset();
                if (auto st = promote_staged_segment_dir(ns.staging_dir, ns.final_dir); !st.ok()) {
                    return st;
                }
                staged_cleanup.paths.push_back(ns.final_dir);
                auto reopened_or = vdb::segment_io::open_segment(ns.final_dir);
                if (!reopened_or.ok() || !reopened_or.value() ||
                    reopened_or.value()->id() != ns.id) {
                    return !reopened_or.ok() ? reopened_or.status()
                                             : Status{StatusCode::corrupt_data,
                                                      "reopened promoted recovery segment invalid"};
                }
                ns.commit.segment = reopened_or.value();
                staged_sealed[ns.sealed_index].segment = std::move(reopened_or).value();
            }
            if (options.on_seal_hook) {
                if (auto st = options.on_seal_hook(ns.commit); !st.ok()) {
                    return st;
                }
            }
        }

        auto enc_or = encode_global_manifest(committed_manifest);
        if (!enc_or.ok()) {
            return enc_or.status();
        }
        const DurableWriteResult write_res =
            write_file_atomic_durable_with_outcome(manifest_file, enc_or.value());
        if (!write_res.status.ok()) {
            if (write_res.replaced_on_disk()) {
                // Replacement may have occurred on disk; keep both old and new storage and WAL.
                staged_cleanup.armed = false;
            }
            return write_res.status;
        }
    }
    staged_cleanup.armed = false;

    auto coord_or = PersistenceCoordinator::create(PersistenceCoordinatorOptions{
        .index_dir = options.index_dir,
        .config = options.config,
        .initial_manifest = committed_manifest,
        .max_retained_checkpoints = options.max_retained_checkpoints,
        .require_on_disk_segments = require_disk,
    });
    if (!coord_or.ok()) {
        return coord_or.status();
    }
    std::shared_ptr<PersistenceCoordinator> coordinator = std::move(coord_or).value();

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

    for (auto& seg : staged_sealed) {
        const std::filesystem::path tracked_path =
            require_disk ? coordinator->segment_path(seg.id) : std::filesystem::path{};
        seg.segment = coordinator->track_segment_lifetime(std::move(seg.segment), tracked_path);
    }

    auto final_tomb_ids_or = extract_tombstone_ids(*staged_tombstones);
    if (!final_tomb_ids_or.ok()) {
        return final_tomb_ids_or.status();
    }

    CoreLsmRestoreState restore_state;
    restore_state.next_segment_id = next_segment_id;
    restore_state.wal_checkpoint_lsn = durable_lsn;
    restore_state.wal_flushed_lsn = last_wal_lsn;
    restore_state.tombstone_ids = std::move(final_tomb_ids_or).value();
    restore_state.sealed_segments = std::move(staged_sealed);
    restore_state.reclaimed_watermarks.reserve(staged_watermarks.size());
    for (const auto& [wm_id, wm_lsn] : staged_watermarks) {
        restore_state.reclaimed_watermarks.push_back(
            CoreLsmRestoredReclaimWatermark{wm_id, wm_lsn});
    }
    restore_state.active_segment = std::move(active);
    restore_state.active_id = active_id;
    restore_state.active_physical_ids = std::move(active_physical_ids);
    restore_state.last_wal_lsn = last_wal_lsn;

    auto on_seal_hook = options.on_seal_hook;
    auto seal_segment_persister = options.seal_segment_persister;
    auto seal_attempt = std::make_shared<std::atomic<std::uint64_t>>(1U);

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
        [coordinator, on_seal_hook, seal_segment_persister, seal_attempt, cfg = options.config,
         require_disk](const SealCommit& commit, std::uint64_t seal_token) -> Status {
        SealCommit effective = commit;
        std::filesystem::path promoted_dir;
        if (seal_segment_persister) {
            const std::uint64_t attempt = seal_attempt->fetch_add(1U, std::memory_order_relaxed);
            const std::filesystem::path staging_dir =
                coordinator->index_dir() / "staging" /
                ("seal_seg_" + std::to_string(commit.segment_id) + "_" + std::to_string(attempt));
            std::error_code dir_ec;
            std::filesystem::create_directories(staging_dir, dir_ec);
            if (dir_ec) {
                return {StatusCode::io_error,
                        "failed to create seal staging dir: " + dir_ec.message()};
            }
            auto cleanup_dir = [](const std::filesystem::path& p) {
                std::error_code ec;
                std::filesystem::remove_all(p, ec);
            };
            auto persisted_or =
                seal_segment_persister(*commit.segment, commit.segment_id, staging_dir, cfg);
            if (!persisted_or.ok() || !persisted_or.value() ||
                persisted_or.value()->id() != commit.segment_id) {
                cleanup_dir(staging_dir);
                return !persisted_or.ok()
                           ? persisted_or.status()
                           : Status{StatusCode::internal,
                                    "seal_segment_persister returned invalid segment"};
            }
            if (require_disk) {
                RecoveryFileAccess seal_files;
                if (auto st = vdb::segment_io::verify_segment_files(staging_dir, seal_files);
                    !st.ok()) {
                    cleanup_dir(staging_dir);
                    return st;
                }
            }
            // Drop staging handle before renaming/reopening on Windows.
            persisted_or.value().reset();
            const std::filesystem::path final_dir = coordinator->segment_path(commit.segment_id);
            if (auto st = promote_staged_segment_dir(staging_dir, final_dir); !st.ok()) {
                cleanup_dir(staging_dir);
                return st;
            }
            promoted_dir = final_dir;
            auto reopened_or = vdb::segment_io::open_segment(final_dir);
            if (!reopened_or.ok() || !reopened_or.value() ||
                reopened_or.value()->id() != commit.segment_id) {
                cleanup_dir(final_dir);
                return !reopened_or.ok()
                           ? reopened_or.status()
                           : Status{StatusCode::corrupt_data, "reopened sealed segment invalid"};
            }
            effective.segment = std::move(reopened_or).value();
        }
        if (on_seal_hook) {
            if (auto st = on_seal_hook(effective); !st.ok()) {
                if (!promoted_dir.empty()) {
                    effective.segment.reset();
                    std::error_code ec;
                    std::filesystem::remove_all(promoted_dir, ec);
                }
                return st;
            }
        }
        const Status commit_st = coordinator->commit_seal(
            effective, coordinator->segment_relative_dir(effective.segment_id),
            SealToken{seal_token});
        if (!commit_st.ok() && !promoted_dir.empty() && !coordinator->is_poisoned()) {
            effective.segment.reset();
            std::error_code ec;
            std::filesystem::remove_all(promoted_dir, ec);
        }
        return commit_st;
    };
    hooks.seal_segment_tracker =
        [coordinator, require_disk](
            SegmentId id,
            std::shared_ptr<const Segment> sealed) -> StatusOr<std::shared_ptr<const Segment>> {
        const std::filesystem::path tracked_dir =
            require_disk ? coordinator->segment_path(id) : std::filesystem::path{};
        // If seal_segment_persister reopened from final_dir, sealed is already the on-disk handle.
        if (require_disk) {
            auto seg_dir = coordinator->segment_path(id);
            std::error_code ec;
            if (std::filesystem::exists(seg_dir / "manifest.json", ec)) {
                auto reopened_or = vdb::segment_io::open_segment(seg_dir);
                if (!reopened_or.ok() || !reopened_or.value() || reopened_or.value()->id() != id) {
                    return !reopened_or.ok() ? reopened_or.status()
                                             : Status{StatusCode::corrupt_data,
                                                      "reopened tracked sealed segment invalid"};
                }
                sealed = std::move(reopened_or).value();
            }
        }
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

    // Perform orphan cleanup and Task-A-ordered WAL truncation only AFTER MANIFEST publication.
    const std::vector<std::string> protected_dirs =
        coordinator->protected_checkpoint_segment_dirs();
    auto cleaned_or =
        cleanup_orphaned_storage(options.index_dir, committed_manifest, protected_dirs);
    if (!cleaned_or.ok()) {
        return cleaned_or.status();
    }

    if (!newly_sealed.empty() && durable_lsn > committed_manifest.wal_truncated_through) {
        if (auto st = coordinator->mark_wal_truncated(durable_lsn); !st.ok()) {
            return st;
        }
        if (auto st = options.wal->truncate(durable_lsn); !st.ok()) {
            return st;
        }
        committed_manifest = coordinator->manifest_snapshot();
    }

    RecoveredIndex out;
    out.coordinator = std::move(coordinator);
    out.merge_backend = std::move(merge_backend);
    out.index = std::move(index);
    out.loaded_manifest = std::move(committed_manifest);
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
