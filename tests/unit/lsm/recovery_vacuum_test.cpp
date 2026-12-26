#include "internals/segment_store.hpp"
#include "recovery.hpp"
#include "support/lsm_test_doubles.hpp"
#include "vacuum.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace vdb::lsm {
namespace {

namespace fs = std::filesystem;

class RecoveryVacuumTest : public testing::Test {
  protected:
    void SetUp() override {
        static std::atomic<std::uint64_t> counter{0};
        const auto* info = testing::UnitTest::GetInstance()->current_test_info();
        dir_ = fs::temp_directory_path() / ("vdb_lsm_recovery_test_" + std::string(info->name()) +
                                            "_" + std::to_string(counter.fetch_add(1U)));
        fs::create_directories(dir_);
    }

    void TearDown() override {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }

    static Config make_cfg(std::uint64_t seal_threshold = 3) {
        Config cfg;
        cfg.dimension = 4;
        cfg.seal_threshold = seal_threshold;
        cfg.durability = Durability::sync_on_write;
        cfg.backpressure = Backpressure::reject_inserts;
        cfg.branching_factor = 16;
        cfg.merge_factor = 2;
        cfg.foreground_threads = 1;
        cfg.background_threads = 1;
        cfg.max_pending_merges = 4;
        cfg.metadata_size_cap = 256;
        cfg.seed = 12345;
        return cfg;
    }

    static std::vector<std::uint8_t> vec_for(VecId id) {
        return {static_cast<std::uint8_t>(id), static_cast<std::uint8_t>(id + 1U),
                static_cast<std::uint8_t>(id + 2U), static_cast<std::uint8_t>(id + 3U)};
    }

    static std::vector<std::byte> meta_for(const std::string& s) {
        std::vector<std::byte> out;
        out.reserve(s.size());
        for (const char c : s) {
            out.push_back(static_cast<std::byte>(c));
        }
        return out;
    }

    fs::path dir_;
};

TEST_F(RecoveryVacuumTest, RecoversSegmentsReplaysWalWithoutReloggingAndCleansOrphans) {
    const Config cfg = make_cfg(/*seal_threshold=*/2);
    auto wal = std::make_shared<test::FakeWal>();
    test::ManualExecutor fg(true);
    test::ManualExecutor bg(true);
    auto builder = std::make_shared<test::FakeSegmentBuilder>();

    // Simulated durable segment registry (standing in for real on-disk MutableSegment->SegmentIO).
    std::unordered_map<SegmentId, std::shared_ptr<const Segment>> segment_registry;

    auto active_factory = [&](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
        return std::shared_ptr<MutableSegment>(
            std::make_shared<test::FakeMutableSegment>(id, cfg.dimension));
    };
    auto seg_opener = [&](const fs::path&,
                          SegmentId id) -> StatusOr<std::shared_ptr<const Segment>> {
        const auto it = segment_registry.find(id);
        if (it == segment_registry.end()) {
            return Status{StatusCode::not_found, "missing segment in registry"};
        }
        return it->second;
    };

    // Phase 1: open fresh, insert 5 vectors -> seals 2 segments (IDs 1..4), leaves 5 in active.
    // Delete ID 2 (sealed) and ID 5 (active).
    {
        RecoveryOptions ropts;
        ropts.index_dir = dir_;
        ropts.config = cfg;
        ropts.active_factory = active_factory;
        ropts.wal = wal;
        ropts.foreground_pool = &fg;
        ropts.background_pool = &bg;
        ropts.segment_builder = builder;
        ropts.segment_opener = seg_opener;
        ropts.allow_virtual_segments_for_testing = true;
        ropts.on_seal_hook = [&](const SealCommit& c) -> Status {
            segment_registry[c.segment_id] = c.segment;
            return {};
        };
        auto rec_or = recover_lsm_index(std::move(ropts));
        ASSERT_TRUE(rec_or.ok()) << rec_or.status().message();
        auto& rec = rec_or.value();
        // Register merged replacement segments in registry when merge runs.
        for (VecId id = 1; id <= 5; ++id) {
            ASSERT_TRUE(
                rec.index->insert(vec_for(id), id, meta_for("v" + std::to_string(id))).ok());
        }
        ASSERT_TRUE(rec.index->remove(2U).ok());
        ASSERT_TRUE(rec.index->remove(5U).ok());
        // Checkpoints & truncation up to last_wal_lsn? No, ID 5 is in active segment, so only
        // truncated through sealed_through_lsn already! Keep WAL un-truncated for ID 5.
        ASSERT_TRUE(rec.index->shutdown(true).ok());

        // Also capture the merged segment from snapshot into registry for reopen!
        const LsmSnapshot final_snap = rec.index->snapshot().value();
        for (const auto& u : final_snap.units) {
            if (!u.active) {
                segment_registry[u.segment->id()] = u.segment;
            }
        }
    }

    // Create orphaned .tmp file, orphan staging dir, and orphan segment dir to verify cleanup.
    {
        std::ofstream tmp(dir_ / "MANIFEST.tmp.999.1", std::ios::binary);
        tmp << "orphan";
    }
    fs::create_directories(dir_ / "staging" / "seg_99_1");
    fs::create_directories(dir_ / "segments" / "seg_777");

    const std::size_t wal_appends_before_recovery = wal->append_count();

    // Phase 2: recover after crash -> clean orphans and replay ID 5 + deletes without relogging!
    RecoveryOptions ropts2;
    ropts2.index_dir = dir_;
    ropts2.config = cfg;
    ropts2.active_factory = active_factory;
    ropts2.wal = wal;
    ropts2.foreground_pool = &fg;
    ropts2.background_pool = &bg;
    ropts2.segment_builder = builder;
    ropts2.segment_opener = seg_opener;
    ropts2.allow_virtual_segments_for_testing = true;
    auto recovered_or = recover_lsm_index(std::move(ropts2));
    ASSERT_TRUE(recovered_or.ok()) << recovered_or.status().message();
    auto& recovered = recovered_or.value();

    EXPECT_EQ(wal->append_count(), wal_appends_before_recovery);
    EXPECT_GE(recovered.cleaned_orphans, 2U);
    EXPECT_FALSE(fs::exists(dir_ / "MANIFEST.tmp.999.1"));
    EXPECT_FALSE(fs::exists(dir_ / "staging" / "seg_99_1"));
    EXPECT_FALSE(fs::exists(dir_ / "segments" / "seg_777"));
    EXPECT_GE(recovered.replayed_wal_records, 2U);

    // ID 1, 3, 4 are live; ID 2 and ID 5 are deleted.
    EXPECT_TRUE(recovered.index->metadata_copy(1U).ok());
    EXPECT_EQ(recovered.index->metadata_copy(2U).status().code(), StatusCode::not_found);
    EXPECT_TRUE(recovered.index->metadata_copy(3U).ok());
    EXPECT_TRUE(recovered.index->metadata_copy(4U).ok());
    EXPECT_EQ(recovered.index->metadata_copy(5U).status().code(), StatusCode::not_found);
    EXPECT_TRUE(recovered.index->shutdown(true).ok());

    // Phase 3: config mismatch must be rejected on reopen.
    Config bad_cfg = cfg;
    bad_cfg.dimension = 16;
    RecoveryOptions bad_ropts;
    bad_ropts.index_dir = dir_;
    bad_ropts.config = bad_cfg;
    bad_ropts.active_factory = active_factory;
    bad_ropts.wal = wal;
    bad_ropts.foreground_pool = &fg;
    bad_ropts.background_pool = &bg;
    bad_ropts.segment_builder = builder;
    bad_ropts.segment_opener = seg_opener;
    bad_ropts.allow_virtual_segments_for_testing = true;
    auto bad_reopen = recover_lsm_index(std::move(bad_ropts));
    EXPECT_FALSE(bad_reopen.ok());
    EXPECT_EQ(bad_reopen.status().code(), StatusCode::invalid_argument);
}

TEST_F(RecoveryVacuumTest, CheckpointRetentionAndRestoreFromCheckpointAndWalCorruption) {
    const Config cfg = make_cfg(2U);
    auto wal = std::make_shared<test::FakeWal>();
    test::ManualExecutor fg(true);
    test::ManualExecutor bg(true);
    auto builder = std::make_shared<test::FakeSegmentBuilder>();
    std::unordered_map<SegmentId, std::shared_ptr<const Segment>> segment_registry;

    auto active_factory = [&](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
        return std::shared_ptr<MutableSegment>(
            std::make_shared<test::FakeMutableSegment>(id, cfg.dimension));
    };
    auto seg_opener = [&](const fs::path&,
                          SegmentId id) -> StatusOr<std::shared_ptr<const Segment>> {
        const auto it = segment_registry.find(id);
        if (it == segment_registry.end()) {
            return Status{StatusCode::not_found, "missing segment"};
        }
        return it->second;
    };

    RecoveryOptions ropts;
    ropts.index_dir = dir_;
    ropts.config = cfg;
    ropts.active_factory = active_factory;
    ropts.wal = wal;
    ropts.foreground_pool = &fg;
    ropts.background_pool = &bg;
    ropts.segment_builder = builder;
    ropts.segment_opener = seg_opener;
    ropts.allow_virtual_segments_for_testing = true;
    ropts.on_seal_hook = [&](const SealCommit& c) -> Status {
        segment_registry[c.segment_id] = c.segment;
        return {};
    };
    ropts.max_retained_checkpoints = 2;
    auto rec = recover_lsm_index(std::move(ropts)).value();

    ASSERT_TRUE(rec.index->insert(vec_for(1), 1U).ok());
    ASSERT_TRUE(rec.index->insert(vec_for(2), 2U).ok()); // Seals seg 1.
    auto ckpt1 =
        create_durable_checkpoint(*rec.coordinator, *wal, rec.index->last_wal_lsn(), false).value();
    ASSERT_TRUE(rec.index->insert(vec_for(3), 3U).ok());
    ASSERT_TRUE(rec.index->insert(vec_for(4), 4U).ok()); // Seals + merges seg 1,2.
    {
        const LsmSnapshot mid_snap = rec.index->snapshot().value();
        for (const auto& u : mid_snap.units) {
            if (!u.active) {
                segment_registry[u.segment->id()] = u.segment;
            }
        }
    }
    auto ckpt2 =
        create_durable_checkpoint(*rec.coordinator, *wal, rec.index->last_wal_lsn(), false).value();
    auto ckpt3 =
        create_durable_checkpoint(*rec.coordinator, *wal, rec.index->last_wal_lsn(), false).value();
    (void)ckpt2;
    (void)ckpt3;

    // Retention = 2 => ckpt1 pruned from disk, ckpt2 & ckpt3 retained.
    EXPECT_FALSE(fs::exists(dir_ / ckpt1.relative_path));
    EXPECT_EQ(rec.coordinator->manifest_snapshot().checkpoints.size(), 2U);
    ASSERT_TRUE(rec.index->shutdown(true).ok());

    // WAL corruption during replay must fail recovery cleanly with corrupt_data.
    wal->inject_replay_corruption_at(0U);
    RecoveryOptions corrupt_ropts;
    corrupt_ropts.index_dir = dir_;
    corrupt_ropts.config = cfg;
    corrupt_ropts.active_factory = active_factory;
    corrupt_ropts.wal = wal;
    corrupt_ropts.foreground_pool = &fg;
    corrupt_ropts.background_pool = &bg;
    corrupt_ropts.segment_builder = builder;
    corrupt_ropts.segment_opener = seg_opener;
    corrupt_ropts.allow_virtual_segments_for_testing = true;
    corrupt_ropts.restore_checkpoint_id = ckpt2.checkpoint_id;
    auto corrupt_rec = recover_lsm_index(std::move(corrupt_ropts));
    EXPECT_FALSE(corrupt_rec.ok());
    EXPECT_EQ(corrupt_rec.status().code(), StatusCode::corrupt_data);
}

TEST_F(RecoveryVacuumTest, VacuumSelectionConcurrencyExclusionAndInFlightDeletes) {
    Config cfg = make_cfg(/*seal_threshold=*/4);
    cfg.merge_factor = 3; // Keep 2 L0 sealed segments unmerged so we can inspect/vacuum them.
    cfg.max_pending_merges = 4;

    PersistenceCoordinatorOptions coord_opts;
    coord_opts.index_dir = dir_;
    coord_opts.config = cfg;
    coord_opts.require_on_disk_segments = false;
    auto coord = PersistenceCoordinator::create(std::move(coord_opts)).value();
    auto wal = std::make_shared<test::FakeWal>();
    test::ManualExecutor fg(true);
    test::ManualExecutor bg(false); // Deferred async execution to test concurrency & exclusion!
    auto builder = std::make_shared<test::FakeSegmentBuilder>();
    PersistentMergeBackendOptions backend_opts;
    backend_opts.config = cfg;
    backend_opts.builder = builder;
    backend_opts.foreground_pool = &fg;
    backend_opts.background_pool = &bg;
    backend_opts.coordinator = coord;
    backend_opts.require_on_disk_segments = false;
    auto backend = PersistentMergeBackend::create(std::move(backend_opts)).value();

    CoreLsmDependencies deps;
    deps.config = cfg;
    deps.active_factory = [&](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
        return std::shared_ptr<MutableSegment>(
            std::make_shared<test::FakeMutableSegment>(id, cfg.dimension));
    };
    deps.wal = wal;
    deps.background_pool = &bg;
    deps.merge_backend = backend;
    deps.seal_persistence = [&](const SealCommit& c) -> Status {
        return coord->commit_seal(c, coord->segment_relative_dir(c.segment_id));
    };

    auto index = CoreLsmIndex::create(std::move(deps)).value();

    // Insert 8 vectors -> 2 sealed segments at L0: seg1={1..4}, seg2={5..8}.
    for (VecId id = 1; id <= 8; ++id) {
        ASSERT_TRUE(index->insert(vec_for(id), id, meta_for("m" + std::to_string(id))).ok());
    }
    // Delete 3 of 4 in seg1 (75%) and 1 of 4 in seg2 (25%).
    ASSERT_TRUE(index->remove(1U).ok());
    ASSERT_TRUE(index->remove(2U).ok());
    ASSERT_TRUE(index->remove(3U).ok());
    ASSERT_TRUE(index->remove(5U).ok());

    const VacuumPolicy policy{.deletion_threshold = 0.5, .max_jobs_per_pass = 1};
    const LsmSnapshot init_snap = index->snapshot().value();
    auto cands = select_vacuum_candidates(*index, *init_snap.tombstones, policy).value();
    ASSERT_EQ(cands.size(), 1U);
    EXPECT_EQ(cands[0].segment_id, 1U);

    // Trigger vacuum pass (queued on bg, not executed yet -> seg1 is now reserved!).
    auto scheduled_or = run_vacuum_pass(*index, policy);
    ASSERT_TRUE(scheduled_or.ok());
    EXPECT_EQ(scheduled_or.value(), 1U);
    EXPECT_EQ(index->pending_merge_count(), 1U);

    // Seal a 3rd L0 segment (seg3={9..12}) so L0 now has 3 segments with merge_factor=3,
    // BUT seg1 is reserved by vacuum, so ordinary merge MUST NOT reserve seg1!
    for (VecId id = 9; id <= 12; ++id) {
        ASSERT_TRUE(index->insert(vec_for(id), id).ok());
    }
    EXPECT_EQ(index->pending_merge_count(), 1U); // Only the vacuum job is pending!

    // Delete ID 4 (the only surviving row in seg1) WHILE vacuum is in flight!
    ASSERT_TRUE(index->remove(4U).ok());

    // Execute ONLY the queued vacuum job first: IDs 1,2,3 are reclaimed, ID 4 transfers to rebuilt
    // segment and stays tombstoned!
    EXPECT_TRUE(bg.run_next());
    auto snap = index->snapshot().value();
    EXPECT_FALSE(snap.tombstones->contains(1U));
    EXPECT_FALSE(snap.tombstones->contains(2U));
    EXPECT_FALSE(snap.tombstones->contains(3U));
    EXPECT_TRUE(snap.tombstones->contains(4U));
    EXPECT_EQ(index->metadata_copy(4U).status().code(), StatusCode::not_found);

    // Vacuum completion already scheduled (or schedule_merges triggers) the L0 merge of the 3
    // unreserved L0 segments, which reclaims ID 4 and ID 5.
    ASSERT_TRUE(index->schedule_merges().ok());
    EXPECT_GE(bg.run_all(), 1U);
    auto snap2 = index->snapshot().value();
    EXPECT_FALSE(snap2.tombstones->contains(4U));
    EXPECT_FALSE(snap2.tombstones->contains(5U));
    ASSERT_TRUE(index->shutdown(true).ok());
}

TEST_F(RecoveryVacuumTest, EmptyReplacementVacuumAndPostCommitPoisonAndWalTruncation) {
    Config cfg = make_cfg(/*seal_threshold=*/2);
    cfg.merge_factor = 4;
    cfg.max_pending_merges = 2;

    PersistenceCoordinatorOptions coord_opts;
    coord_opts.index_dir = dir_;
    coord_opts.config = cfg;
    coord_opts.require_on_disk_segments = false;
    auto coord = PersistenceCoordinator::create(std::move(coord_opts)).value();
    auto wal = std::make_shared<test::FakeWal>();
    test::ManualExecutor fg(true);
    test::ManualExecutor bg(true);
    auto builder = std::make_shared<test::FakeSegmentBuilder>();
    PersistentMergeBackendOptions backend_opts;
    backend_opts.config = cfg;
    backend_opts.builder = builder;
    backend_opts.foreground_pool = &fg;
    backend_opts.background_pool = &bg;
    backend_opts.coordinator = coord;
    backend_opts.require_on_disk_segments = false;
    auto backend = PersistentMergeBackend::create(std::move(backend_opts)).value();

    CoreLsmDependencies deps;
    deps.config = cfg;
    deps.active_factory = [&](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
        return std::shared_ptr<MutableSegment>(
            std::make_shared<test::FakeMutableSegment>(id, cfg.dimension));
    };
    deps.wal = wal;
    deps.background_pool = &bg;
    deps.merge_backend = backend;
    deps.seal_persistence = [&](const SealCommit& c) -> Status {
        return coord->commit_seal(c, coord->segment_relative_dir(c.segment_id));
    };
    auto index = CoreLsmIndex::create(std::move(deps)).value();

    // Seal seg1={1,2} and seg2={3,4}. Delete all of seg1 -> empty replacement vacuum!
    for (VecId id = 1; id <= 4; ++id) {
        ASSERT_TRUE(index->insert(vec_for(id), id).ok());
    }
    ASSERT_TRUE(index->remove(1U).ok());
    ASSERT_TRUE(index->remove(2U).ok());

    const VacuumPolicy policy{.deletion_threshold = 0.5, .max_jobs_per_pass = 2};
    auto vac_or = run_vacuum_pass(*index, policy);
    ASSERT_TRUE(vac_or.ok());
    EXPECT_EQ(vac_or.value(), 1U);

    // seg1 is completely dropped; seg2 remains; tombstones 1 & 2 retired.
    auto snap = index->snapshot().value();
    EXPECT_FALSE(snap.tombstones->contains(1U));
    EXPECT_FALSE(snap.tombstones->contains(2U));
    EXPECT_EQ(index->cascade_entries().size(), 1U);
    EXPECT_EQ(coord->manifest_snapshot().segments.size(), 1U);

    // Safe checkpoint + WAL truncation cannot exceed durable wal_checkpoint_lsn.
    EXPECT_EQ(coord->mark_wal_truncated(index->durable_wal_lsn() + 10U).code(),
              StatusCode::failed_precondition);
    // last_wal_lsn() (6, from removes) > durable_wal_lsn() (4, from last seal) -> rejected.
    EXPECT_EQ(create_durable_checkpoint(*coord, *wal, index->last_wal_lsn(), true).status().code(),
              StatusCode::failed_precondition);
    // Checkpointing at durable_wal_lsn() succeeds cleanly.
    auto ckpt = create_durable_checkpoint(*coord, *wal, *index, true);
    ASSERT_TRUE(ckpt.ok()) << ckpt.status().message();
    EXPECT_EQ(wal->truncated_through(), index->durable_wal_lsn());

    // Post-replace fault during vacuum/merge must poison CoreLsmIndex cleanly.
    ASSERT_TRUE(index->remove(3U).ok());
    coord->set_fault_hook([](std::string_view stage) -> Status {
        if (stage == "after_replace") {
            return {StatusCode::io_error, "simulated failure after_replace"};
        }
        return {};
    });
    auto poisoned_vac = run_vacuum_pass(*index, policy);
    EXPECT_FALSE(poisoned_vac.ok());
    EXPECT_TRUE(index->is_poisoned());
    coord->set_fault_hook({});
    ASSERT_TRUE(index->shutdown(true).ok());
}

StatusOr<std::shared_ptr<const Segment>> build_on_disk_segment(const VectorStore& vectors,
                                                               const MetadataStore& metadata,
                                                               const SegmentBuildOptions& options) {
    const std::uint64_t n = vectors.size();
    if (n == 0U) {
        return Status{StatusCode::invalid_argument, "cannot build empty on-disk segment"};
    }
    const std::uint32_t dim = vectors.dimension();
    const std::uint32_t stride = vectors.stride();

    std::vector<std::uint8_t> vec_buf(static_cast<std::size_t>(n) * stride, 0U);
    std::vector<VecId> ext_ids(static_cast<std::size_t>(n));
    std::vector<RowId> owned(static_cast<std::size_t>(n));
    std::vector<std::vector<std::byte>> meta_storage(static_cast<std::size_t>(n));
    std::vector<Blob> meta_blobs(static_cast<std::size_t>(n));

    for (std::uint64_t r = 0; r < n; ++r) {
        const auto row = static_cast<RowId>(r);
        auto id_or = vectors.id(row);
        if (!id_or.ok()) {
            return id_or.status();
        }
        auto vec_or = vectors.at(row);
        if (!vec_or.ok()) {
            return vec_or.status();
        }
        auto meta_or = metadata.at(row);
        if (!meta_or.ok()) {
            return meta_or.status();
        }
        ext_ids[static_cast<std::size_t>(r)] = id_or.value();
        owned[static_cast<std::size_t>(r)] = row;
        std::copy(vec_or.value().begin(), vec_or.value().end(),
                  vec_buf.begin() + static_cast<std::ptrdiff_t>(r * stride));
        meta_storage[static_cast<std::size_t>(r)].assign(meta_or.value().begin(),
                                                         meta_or.value().end());
        meta_blobs[static_cast<std::size_t>(r)] = meta_storage[static_cast<std::size_t>(r)];
    }

    std::vector<float> centroid(stride, 0.0F);
    std::array<std::uint64_t, 2> offsets{0U, static_cast<std::uint64_t>(n)};
    std::array<std::uint64_t, 2> empty_offsets{0U, 0U};
    const std::array<float, 1> radii{0.0F};

    vdb::segment_io::PostingDataView postings;
    postings.vectors = VectorBlock{vec_buf, static_cast<std::size_t>(n), dim, stride};
    postings.ids = ext_ids;
    postings.owned = CsrView<RowId>{offsets, owned};
    postings.overlap_rows = CsrView<RowId>{empty_offsets, {}};
    postings.centroids = CentroidBlock{centroid, 1U, dim, stride};
    postings.radii = radii;
    postings.rows_clustered = (options.level != 0U);

    std::array<routing::HierarchyLevelView, 1> h_levels{
        routing::HierarchyLevelView{
            .centroids = CentroidBlock{centroid, 1U, dim, stride},
            .owned_children = CsrView<NodeId>{empty_offsets, {}},
            .overlap_children = CsrView<NodeId>{empty_offsets, {}},
        },
    };
    vdb::segment_io::SegmentWriteInput write_in{
        .postings = postings,
        .hierarchy = routing::HierarchyView{.levels = h_levels},
        .metadata = meta_blobs,
    };
    vdb::segment_io::SegmentWriteOptions write_opts{
        .id = options.id,
        .level = options.level,
        .config = options.config,
    };
    if (auto st = vdb::segment_io::write_segment(options.directory, write_in, write_opts);
        !st.ok()) {
        return st;
    }
    return vdb::segment_io::open_segment(options.directory);
}

class DiskSegmentBuilder final : public SegmentBuilder {
  public:
    StatusOr<std::shared_ptr<const Segment>> build(const VectorStore& vectors,
                                                   const MetadataStore& metadata,
                                                   const SegmentBuildOptions& options,
                                                   ExecutionContext& execution,
                                                   BuildCounters& counters) override {
        (void)execution;
        counters.assign.vectors_scanned += vectors.size();
        return build_on_disk_segment(vectors, metadata, options);
    }
};

class DiskMutableSegment final : public MutableSegment {
  public:
    DiskMutableSegment(SegmentId id, Config cfg, fs::path segment_dir)
        : inner_(id, cfg.dimension), id_(id), cfg_(cfg), dir_(std::move(segment_dir)) {}

    SegmentId id() const noexcept override { return id_; }
    StatusOr<std::unique_ptr<SegmentRead>> read() const override { return inner_.read(); }
    Status insert(VectorView vector, VecId id, Blob metadata, Counters& counters) override {
        return inner_.insert(vector, id, metadata, counters);
    }
    Status insert_batch(std::span<const std::uint8_t> vectors, std::span<const VecId> ids,
                        std::span<const Blob> metadata, Counters& counters) override {
        return inner_.insert_batch(vectors, ids, metadata, counters);
    }
    StatusOr<std::shared_ptr<const Segment>> finalize() override {
        auto finalized_or = inner_.finalize();
        if (!finalized_or.ok()) {
            return finalized_or.status();
        }
        auto read_or = finalized_or.value()->read();
        if (!read_or.ok()) {
            return read_or.status();
        }
        std::error_code ec;
        fs::create_directories(dir_, ec);
        if (ec) {
            return Status{StatusCode::io_error, ec.message()};
        }
        return build_on_disk_segment(read_or.value()->vectors(), read_or.value()->metadata(),
                                     SegmentBuildOptions{cfg_, id_, 0U, dir_});
    }

  private:
    test::FakeMutableSegment inner_;
    SegmentId id_;
    Config cfg_;
    fs::path dir_;
};

TEST_F(RecoveryVacuumTest, ProductionWalReplayAfterVacuumAndReinsertionOnDisk) {
    Config cfg = make_cfg(/*seal_threshold=*/2);
    cfg.merge_factor = 4; // Keep L0 segments unmerged so vacuum runs independently.
    cfg.max_pending_merges = 4;

    auto wal = std::make_shared<test::FakeWal>();
    test::ManualExecutor fg(true);
    test::ManualExecutor bg(true);
    auto builder = std::make_shared<DiskSegmentBuilder>();

    auto make_ropts = [&]() {
        RecoveryOptions ropts;
        ropts.index_dir = dir_;
        ropts.config = cfg;
        ropts.active_factory = [&](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
            return std::shared_ptr<MutableSegment>(std::make_shared<DiskMutableSegment>(
                id, cfg, dir_ / "segments" / ("seg_" + std::to_string(id))));
        };
        ropts.wal = wal;
        ropts.foreground_pool = &fg;
        ropts.background_pool = &bg;
        ropts.segment_builder = builder;
        return ropts; // Production default: allow_virtual_segments_for_testing = false!
    };

    // Phase 1: Seal seg_1 ({1,2}), insert unsealed 3 (LSN 3), remove 1 (LSN 4), vacuum seg_1.
    // Note wal_checkpoint_lsn remains 2 (3 is unsealed!), while 1 is physically reclaimed!
    {
        auto rec = recover_lsm_index(make_ropts()).value();
        ASSERT_TRUE(rec.index->insert(vec_for(1), 1U, meta_for("m1")).ok());
        ASSERT_TRUE(rec.index->insert(vec_for(2), 2U, meta_for("m2")).ok()); // Seals at LSN 2.
        ASSERT_TRUE(rec.index->insert(vec_for(3), 3U, meta_for("m3")).ok()); // Unsealed LSN 3.
        ASSERT_TRUE(rec.index->remove(1U).ok());                             // LSN 4.

        const VacuumPolicy policy{.deletion_threshold = 0.5, .max_jobs_per_pass = 1};
        ASSERT_EQ(run_vacuum_pass(*rec.index, policy).value(), 1U);
        EXPECT_EQ(rec.index->durable_wal_lsn(), 2U);
        EXPECT_EQ(rec.coordinator->manifest_snapshot().wal_checkpoint_lsn, 2U);
        ASSERT_TRUE(rec.index->shutdown(true).ok());
    }

    // Phase 2: Reopen -> replays LSN 3 insert(3) and LSN 4 remove(1) cleanly without failing!
    {
        auto rec2 = recover_lsm_index(make_ropts()).value();
        EXPECT_EQ(rec2.index->metadata_copy(1U).status().code(), StatusCode::not_found);
        EXPECT_TRUE(rec2.index->metadata_copy(2U).ok());
        EXPECT_TRUE(rec2.index->metadata_copy(3U).ok());

        // Phase 3: Reinsert reclaimed ID 1 (unsealed) and crash/reopen -> 1 is live!
        ASSERT_TRUE(rec2.index->insert(vec_for(1), 1U, meta_for("m1_re")).ok());
        ASSERT_TRUE(rec2.index->shutdown(true).ok());
    }
    {
        auto rec3 = recover_lsm_index(make_ropts()).value();
        EXPECT_EQ(rec3.index->metadata_copy(1U).value(), meta_for("m1_re"));
        EXPECT_TRUE(rec3.index->metadata_copy(2U).ok());
        EXPECT_TRUE(rec3.index->metadata_copy(3U).ok());

        // Phase 4: Delete reinserted ID 1 again (unsealed) and reopen -> 1 deleted again!
        ASSERT_TRUE(rec3.index->remove(1U).ok());
        ASSERT_TRUE(rec3.index->shutdown(true).ok());
    }
    {
        auto rec4 = recover_lsm_index(make_ropts()).value();
        EXPECT_EQ(rec4.index->metadata_copy(1U).status().code(), StatusCode::not_found);
        EXPECT_TRUE(rec4.index->metadata_copy(2U).ok());
        EXPECT_TRUE(rec4.index->metadata_copy(3U).ok());
        ASSERT_TRUE(rec4.index->shutdown(true).ok());
    }

    // Phase 5: Corrupt/unknown remove that was never reclaimed still fails WAL replay.
    const fs::path bad_dir = dir_ / "unknown_rem";
    auto bad_wal = std::make_shared<test::FakeWal>();
    WalRecordView bogus;
    bogus.operation = WalOperation::remove;
    bogus.id = 9999U;
    ASSERT_TRUE(bad_wal->append(bogus).ok());
    RecoveryOptions bad_ropts;
    bad_ropts.index_dir = bad_dir;
    bad_ropts.config = cfg;
    bad_ropts.active_factory = [&](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
        return std::shared_ptr<MutableSegment>(std::make_shared<DiskMutableSegment>(
            id, cfg, bad_dir / "segments" / ("seg_" + std::to_string(id))));
    };
    bad_ropts.wal = bad_wal;
    bad_ropts.foreground_pool = &fg;
    bad_ropts.background_pool = &bg;
    bad_ropts.segment_builder = builder;
    EXPECT_EQ(recover_lsm_index(std::move(bad_ropts)).status().code(), StatusCode::not_found);
}

TEST_F(RecoveryVacuumTest, ConcurrentSealDuringMergeCommitToPublishWindowPreservesRetirement) {
    Config cfg = make_cfg(/*seal_threshold=*/2);
    cfg.merge_factor = 4;
    cfg.max_pending_merges = 4;

    PersistenceCoordinatorOptions coord_opts;
    coord_opts.index_dir = dir_;
    coord_opts.config = cfg;
    auto coord = PersistenceCoordinator::create(std::move(coord_opts)).value();
    auto wal = std::make_shared<test::FakeWal>();
    test::ManualExecutor fg(true);
    test::ManualExecutor bg(false);
    auto builder = std::make_shared<DiskSegmentBuilder>();

    PersistentMergeBackendOptions bopts;
    bopts.config = cfg;
    bopts.builder = builder;
    bopts.foreground_pool = &fg;
    bopts.background_pool = &bg;
    bopts.coordinator = coord;
    auto real_backend = PersistentMergeBackend::create(std::move(bopts)).value();

    // Wraps PersistentMergeBackend to pause right AFTER commit_merge succeeds and BEFORE
    // apply_merge_result acquires CoreState::mu, exposing the commit-to-publication window.
    class WindowPauseBackend final : public MergeBackend {
      public:
        explicit WindowPauseBackend(std::shared_ptr<MergeBackend> inner)
            : inner_(std::move(inner)) {}

        MergeTaskResult execute(const MergeTaskSpec& spec) override {
            MergeTaskResult res = inner_->execute(spec);
            if (pause_after_commit_.load(std::memory_order_acquire)) {
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    committed_window_reached_ = true;
                }
                cv_.notify_all();
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [this]() { return release_window_; });
            }
            return res;
        }

        void enable_pause() { pause_after_commit_.store(true, std::memory_order_release); }

        void wait_until_committed_in_window() {
            std::unique_lock<std::mutex> lock(mu_);
            cv_.wait(lock, [this]() { return committed_window_reached_; });
        }

        void release() {
            {
                std::lock_guard<std::mutex> lock(mu_);
                release_window_ = true;
            }
            cv_.notify_all();
        }

      private:
        std::shared_ptr<MergeBackend> inner_;
        std::atomic<bool> pause_after_commit_{false};
        std::mutex mu_;
        std::condition_variable cv_;
        bool committed_window_reached_ = false;
        bool release_window_ = false;
    };

    auto window_backend = std::make_shared<WindowPauseBackend>(real_backend);
    CoreLsmDependencies deps;
    deps.config = cfg;
    deps.active_factory = [&](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
        return std::shared_ptr<MutableSegment>(
            std::make_shared<DiskMutableSegment>(id, cfg, coord->segment_path(id)));
    };
    deps.wal = wal;
    deps.background_pool = &bg;
    deps.merge_backend = window_backend;

    CoreLsmPersistenceHooks hooks;
    hooks.begin_seal_token = [coord]() { return coord->begin_seal().generation_at_start; };
    hooks.seal_persistence_with_token = [coord](const SealCommit& c, std::uint64_t tok) {
        return coord->commit_seal(c, coord->segment_relative_dir(c.segment_id), SealToken{tok});
    };
    hooks.seal_segment_tracker =
        [coord](SegmentId id,
                std::shared_ptr<const Segment> seg) -> StatusOr<std::shared_ptr<const Segment>> {
        return coord->track_segment_lifetime(std::move(seg), coord->segment_path(id));
    };
    hooks.on_merge_published = [coord](MergeJobId job_id) {
        coord->acknowledge_merge_published(job_id);
    };
    hooks.prepare_wal_truncation = [coord](Lsn lsn) { return coord->mark_wal_truncated(lsn); };

    auto index = CoreLsmIndex::create(std::move(deps), std::move(hooks)).value();

    // Seed seg_1 = {100, 101}, seg_2 = {200, 201}; delete 100 from seg_1.
    ASSERT_TRUE(index->insert(vec_for(100), 100U).ok());
    ASSERT_TRUE(index->insert(vec_for(101), 101U).ok());
    ASSERT_TRUE(index->insert(vec_for(200), 200U).ok());
    ASSERT_TRUE(index->insert(vec_for(201), 201U).ok());
    ASSERT_TRUE(index->remove(100U).ok());

    const VacuumPolicy policy{.deletion_threshold = 0.5, .max_jobs_per_pass = 1};
    ASSERT_EQ(run_vacuum_pass(*index, policy).value(), 1U);

    // Run vacuum in another thread so it commits in coordinator and pauses BEFORE
    // apply_merge_result retires 100U from CoreState::current_tombstones.
    window_backend->enable_pause();
    std::thread merge_worker([&]() { (void)bg.run_next(); });
    window_backend->wait_until_committed_in_window();

    // Inside the commit-to-publication window: remove 200U and seal a new segment!
    // CoreState::current_tombstones STILL contains both 100U and 200U right now.
    ASSERT_TRUE(index->remove(200U).ok());
    ASSERT_TRUE(index->insert(vec_for(300), 300U).ok());
    ASSERT_TRUE(index->insert(vec_for(301), 301U).ok()); // Triggers seal!

    // Coordinator must have filtered out retired 100U while keeping new delete 200U.
    auto coord_tombs_during_window = coord->tombstone_snapshot().value();
    EXPECT_FALSE(coord_tombs_during_window->contains(100U));
    EXPECT_TRUE(coord_tombs_during_window->contains(200U));

    window_backend->release();
    merge_worker.join();
    ASSERT_TRUE(index->shutdown(true).ok());

    // Recover from disk and verify 100U stayed retired (can be reinserted) and 200U stays deleted.
    RecoveryOptions ropts;
    ropts.index_dir = dir_;
    ropts.config = cfg;
    ropts.active_factory = [&](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
        return std::shared_ptr<MutableSegment>(std::make_shared<DiskMutableSegment>(
            id, cfg, dir_ / "segments" / ("seg_" + std::to_string(id))));
    };
    ropts.wal = wal;
    ropts.foreground_pool = &fg;
    ropts.background_pool = &bg;
    ropts.segment_builder = builder;
    auto reopened = recover_lsm_index(std::move(ropts)).value();
    auto reopened_tombs = reopened.coordinator->tombstone_snapshot().value();
    EXPECT_FALSE(reopened_tombs->contains(100U));
    EXPECT_TRUE(reopened_tombs->contains(200U));
    EXPECT_TRUE(reopened.index->insert(vec_for(100), 100U).ok());
    ASSERT_TRUE(reopened.index->shutdown(true).ok());
}

TEST_F(RecoveryVacuumTest, UnsafeCheckpointFailedRestoreNonDestructiveAndNewSealReadGuard) {
    Config cfg = make_cfg(/*seal_threshold=*/2);
    cfg.merge_factor = 4;
    cfg.max_pending_merges = 4;

    auto wal = std::make_shared<test::FakeWal>();
    test::ManualExecutor fg(true);
    test::ManualExecutor bg(true);
    auto builder = std::make_shared<DiskSegmentBuilder>();

    auto make_ropts = [&]() {
        RecoveryOptions ropts;
        ropts.index_dir = dir_;
        ropts.config = cfg;
        ropts.active_factory = [&](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
            return std::shared_ptr<MutableSegment>(std::make_shared<DiskMutableSegment>(
                id, cfg, dir_ / "segments" / ("seg_" + std::to_string(id))));
        };
        ropts.wal = wal;
        ropts.foreground_pool = &fg;
        ropts.background_pool = &bg;
        ropts.segment_builder = builder;
        ropts.max_retained_checkpoints = 4;
        return ropts;
    };

    CheckpointEntry ckpt1;
    {
        auto rec = recover_lsm_index(make_ropts()).value();
        ASSERT_TRUE(rec.index->insert(vec_for(1), 1U, meta_for("v1")).ok());
        ASSERT_TRUE(rec.index->insert(vec_for(2), 2U, meta_for("v2")).ok()); // Seals seg_1 (LSN 2).
        ckpt1 = create_durable_checkpoint(*rec.coordinator, *wal, *rec.index, true).value();

        // Insert unsealed vector 99 (LSN 3): unsafe checkpoint at last_wal_lsn MUST fail!
        ASSERT_TRUE(rec.index->insert(vec_for(99), 99U, meta_for("v99")).ok());
        EXPECT_EQ(create_durable_checkpoint(*rec.coordinator, *wal, rec.index->last_wal_lsn(), true)
                      .status()
                      .code(),
                  StatusCode::failed_precondition);
        EXPECT_EQ(wal->truncated_through(), 2U);

        // Seal seg_2 (LSN 4) -> WAL is now truncated through 4 (> ckpt1.wal_lsn = 2).
        ASSERT_TRUE(rec.index->insert(vec_for(4), 4U, meta_for("v4")).ok());

        // Hold a SegmentRead guard on newly sealed seg_1, drop snapshot, and vacuum seg_1!
        std::unique_ptr<SegmentRead> pinned_read;
        {
            const LsmSnapshot snap = rec.index->snapshot().value();
            for (const auto& u : snap.units) {
                if (!u.active && u.segment->id() == 1U) {
                    pinned_read = u.segment->read().value();
                    break;
                }
            }
        }
        ASSERT_NE(pinned_read, nullptr);
        ASSERT_TRUE(rec.index->remove(1U).ok());
        ASSERT_EQ(run_vacuum_pass(*rec.index, {.deletion_threshold = 0.5, .max_jobs_per_pass = 1})
                      .value(),
                  1U);

        // Restore of historical ckpt1 (LSN 2 < truncated_through 4) MUST fail BEFORE destroying
        // latest manifest's seg_2 or seg_4! First check newly sealed seg_1 remains protected
        // by ckpt1 even after read guard drops.
        EXPECT_TRUE(fs::exists(dir_ / "segments" / "seg_1"));
        pinned_read.reset();

        ASSERT_TRUE(rec.index->shutdown(true).ok());
    }

    // Attempt failed historical checkpoint restore: must reject cleanly without deleting seg_2!
    const fs::path latest_manifest_bytes_before = dir_ / "MANIFEST";
    const auto raw_before = read_file_bytes(latest_manifest_bytes_before).value();
    RecoveryOptions hist_ropts = make_ropts();
    hist_ropts.restore_checkpoint_id = ckpt1.checkpoint_id;
    auto hist_res = recover_lsm_index(std::move(hist_ropts));
    EXPECT_FALSE(hist_res.ok());
    EXPECT_EQ(hist_res.status().code(), StatusCode::failed_precondition);
    EXPECT_EQ(read_file_bytes(latest_manifest_bytes_before).value(), raw_before);
    EXPECT_TRUE(fs::exists(dir_ / "segments" / "seg_2" / "manifest.json"));

    // Latest state remains 100% intact and recovers all surviving vectors cleanly!
    auto final_rec = recover_lsm_index(make_ropts()).value();
    EXPECT_EQ(final_rec.index->metadata_copy(1U).status().code(), StatusCode::not_found);
    EXPECT_EQ(final_rec.index->metadata_copy(2U).value(), meta_for("v2"));
    EXPECT_EQ(final_rec.index->metadata_copy(99U).value(), meta_for("v99"));
    EXPECT_EQ(final_rec.index->metadata_copy(4U).value(), meta_for("v4"));

    // Verify newly sealed seg_2 (not referenced by ckpt1) stays on disk until its SegmentRead
    // guard drops even after all Segment snapshot handles are released during vacuum.
    std::unique_ptr<SegmentRead> seg2_read;
    {
        const LsmSnapshot s = final_rec.index->snapshot().value();
        for (const auto& u : s.units) {
            if (!u.active && u.segment->id() == 2U) {
                seg2_read = u.segment->read().value();
                break;
            }
        }
    }
    ASSERT_NE(seg2_read, nullptr);
    ASSERT_TRUE(final_rec.index->remove(4U).ok());
    ASSERT_EQ(run_vacuum_pass(*final_rec.index, {.deletion_threshold = 0.5, .max_jobs_per_pass = 1})
                  .value(),
              1U);
    EXPECT_TRUE(fs::exists(dir_ / "segments" / "seg_2"));
    seg2_read.reset();
    EXPECT_FALSE(fs::exists(dir_ / "segments" / "seg_2"));

    ASSERT_TRUE(final_rec.index->shutdown(true).ok());
}

TEST_F(RecoveryVacuumTest, SealTruncationBoundaryPersistedBeforeTruncateAndRejectsOldRestore) {
    // Subcase 1: Second manifest before_replace fails (1st = seg_2 publish, 2nd = truncation
    // boundary mark_wal_truncated(4)). No physical wal->truncate(4) may run; WAL records 3 & 4
    // remain present and latest recovery keeps IDs 1..4.
    {
        const fs::path sub_dir = dir_ / "marker_fail_before_replace";
        Config cfg = make_cfg(/*seal_threshold=*/2);
        cfg.merge_factor = 4;
        cfg.max_pending_merges = 4;

        auto wal = std::make_shared<test::FakeWal>();
        test::ManualExecutor fg(true);
        test::ManualExecutor bg(true);
        auto builder = std::make_shared<DiskSegmentBuilder>();

        auto make_ropts = [&]() {
            RecoveryOptions ropts;
            ropts.index_dir = sub_dir;
            ropts.config = cfg;
            ropts.active_factory = [&](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
                return std::shared_ptr<MutableSegment>(std::make_shared<DiskMutableSegment>(
                    id, cfg, sub_dir / "segments" / ("seg_" + std::to_string(id))));
            };
            ropts.wal = wal;
            ropts.foreground_pool = &fg;
            ropts.background_pool = &bg;
            ropts.segment_builder = builder;
            return ropts;
        };

        auto rec = recover_lsm_index(make_ropts()).value();
        ASSERT_TRUE(rec.index->insert(vec_for(1), 1U, meta_for("v1")).ok());
        ASSERT_TRUE(rec.index->insert(vec_for(2), 2U, meta_for("v2")).ok()); // Seals seg_1 (LSN 2).
        auto ckpt1 = create_durable_checkpoint(*rec.coordinator, *wal, *rec.index, false).value();
        EXPECT_EQ(ckpt1.wal_lsn, 2U);

        // Fail the 2nd before_replace after seg_2 publishes (i.e., mark_wal_truncated(4)).
        int before_replace_calls = 0;
        rec.coordinator->set_fault_hook([&](std::string_view stage) -> Status {
            if (stage == "before_replace") {
                ++before_replace_calls;
                if (before_replace_calls == 2) {
                    return {StatusCode::io_error, "injected boundary before_replace failure"};
                }
            }
            return {};
        });

        ASSERT_TRUE(rec.index->insert(vec_for(3), 3U, meta_for("v3")).ok());
        const Status seal2_st = rec.index->insert(vec_for(4), 4U, meta_for("v4"));
        EXPECT_FALSE(seal2_st.ok());
        EXPECT_TRUE(rec.index->is_poisoned());
        EXPECT_EQ(before_replace_calls, 2);
        EXPECT_EQ(wal->truncated_through(), 2U);
        EXPECT_EQ(rec.coordinator->manifest_snapshot().wal_truncated_through, 2U);
        rec.coordinator->set_fault_hook({});
        ASSERT_TRUE(rec.index->shutdown(true).ok());

        // WAL entries 3 and 4 remain replayable past ckpt1.wal_lsn.
        auto replay = wal->replay(ckpt1.wal_lsn).value();
        std::vector<VecId> replay_ids;
        while (true) {
            auto next = replay->next().value();
            if (!next.has_value()) {
                break;
            }
            replay_ids.push_back(next->id);
        }
        EXPECT_EQ(replay_ids, (std::vector<VecId>{3U, 4U}));

        // Latest durable state retains all four vectors.
        auto latest = recover_lsm_index(make_ropts()).value();
        for (VecId id = 1; id <= 4; ++id) {
            EXPECT_EQ(latest.index->metadata_copy(id).value(), meta_for("v" + std::to_string(id)));
        }
        ASSERT_TRUE(latest.index->shutdown(true).ok());
    }

    // Subcase 2: wal->truncate(4) fails AFTER conservative boundary wal_truncated_through=4 is
    // durably written. Latest recovery keeps IDs 1..4; historical ckpt1 (LSN 2) is rejected.
    {
        const fs::path sub_dir = dir_ / "truncate_fail_after_marker";
        Config cfg = make_cfg(/*seal_threshold=*/2);
        cfg.merge_factor = 4;
        cfg.max_pending_merges = 4;

        auto wal = std::make_shared<test::FakeWal>();
        test::ManualExecutor fg(true);
        test::ManualExecutor bg(true);
        auto builder = std::make_shared<DiskSegmentBuilder>();

        auto make_ropts = [&]() {
            RecoveryOptions ropts;
            ropts.index_dir = sub_dir;
            ropts.config = cfg;
            ropts.active_factory = [&](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
                return std::shared_ptr<MutableSegment>(std::make_shared<DiskMutableSegment>(
                    id, cfg, sub_dir / "segments" / ("seg_" + std::to_string(id))));
            };
            ropts.wal = wal;
            ropts.foreground_pool = &fg;
            ropts.background_pool = &bg;
            ropts.segment_builder = builder;
            return ropts;
        };

        auto rec = recover_lsm_index(make_ropts()).value();
        ASSERT_TRUE(rec.index->insert(vec_for(1), 1U, meta_for("v1")).ok());
        ASSERT_TRUE(rec.index->insert(vec_for(2), 2U, meta_for("v2")).ok());
        auto ckpt1 = create_durable_checkpoint(*rec.coordinator, *wal, *rec.index, false).value();

        ASSERT_TRUE(rec.index->insert(vec_for(3), 3U, meta_for("v3")).ok());
        wal->fail_next_truncate();
        const Status seal2_st = rec.index->insert(vec_for(4), 4U, meta_for("v4"));
        EXPECT_FALSE(seal2_st.ok());
        EXPECT_TRUE(rec.index->is_poisoned());
        EXPECT_EQ(rec.coordinator->manifest_snapshot().wal_truncated_through, 4U);
        ASSERT_TRUE(rec.index->shutdown(true).ok());

        // Incompatible historical restore must be rejected without modifying MANIFEST.
        const auto raw_before = read_file_bytes(sub_dir / "MANIFEST").value();
        RecoveryOptions hist_opts = make_ropts();
        hist_opts.restore_checkpoint_id = ckpt1.checkpoint_id;
        auto hist_res = recover_lsm_index(std::move(hist_opts));
        EXPECT_FALSE(hist_res.ok());
        EXPECT_EQ(hist_res.status().code(), StatusCode::failed_precondition);
        EXPECT_EQ(read_file_bytes(sub_dir / "MANIFEST").value(), raw_before);

        // Latest state still recovers IDs 1..4 cleanly.
        auto latest = recover_lsm_index(make_ropts()).value();
        EXPECT_EQ(latest.loaded_manifest.wal_truncated_through, 4U);
        for (VecId id = 1; id <= 4; ++id) {
            EXPECT_EQ(latest.index->metadata_copy(id).value(), meta_for("v" + std::to_string(id)));
        }
        ASSERT_TRUE(latest.index->shutdown(true).ok());
    }
}

TEST_F(RecoveryVacuumTest, CreateDurableCheckpointOrdersTruncationBoundaryBeforeWalTruncate) {
    class OrderCheckingWal final : public Wal {
      public:
        explicit OrderCheckingWal(std::shared_ptr<test::FakeWal> inner)
            : inner_(std::move(inner)) {}

        StatusOr<Lsn> append(const WalRecordView& record) override {
            return inner_->append(record);
        }
        Status flush(Lsn through) override { return inner_->flush(through); }
        StatusOr<std::unique_ptr<WalReplay>> replay(Lsn after) const override {
            return inner_->replay(after);
        }
        Status truncate(Lsn through) override {
            ++truncate_calls_;
            if (on_truncate_) {
                on_truncate_(through);
            }
            return inner_->truncate(through);
        }

        void set_on_truncate(std::function<void(Lsn)> cb) { on_truncate_ = std::move(cb); }
        std::size_t truncate_calls() const { return truncate_calls_; }
        Lsn truncated_through() const { return inner_->truncated_through(); }
        void fail_next_truncate() { inner_->fail_next_truncate(); }

      private:
        std::shared_ptr<test::FakeWal> inner_;
        std::function<void(Lsn)> on_truncate_;
        std::size_t truncate_calls_ = 0;
    };

    Config cfg = make_cfg(/*seal_threshold=*/2);
    cfg.merge_factor = 4;
    auto raw_wal = std::make_shared<test::FakeWal>();
    for (VecId id = 1; id <= 10; ++id) {
        WalRecordView rec;
        rec.operation = WalOperation::insert;
        rec.id = id;
        const auto v = vec_for(id);
        rec.vector = v;
        ASSERT_TRUE(raw_wal->append(rec).ok());
    }
    auto wal = std::make_shared<OrderCheckingWal>(raw_wal);
    PersistenceCoordinatorOptions coord_opts;
    coord_opts.index_dir = dir_;
    coord_opts.config = cfg;
    coord_opts.require_on_disk_segments = false;
    auto coord = PersistenceCoordinator::create(std::move(coord_opts)).value();

    auto seg1 = std::make_shared<test::FakeImmutableSegment>(1U, cfg.dimension, 32U,
                                                             std::vector<test::StoredRow>{});
    ASSERT_TRUE(coord->commit_seal(SealCommit{1U, seg1, 10U, 0U, nullptr}, "segments/seg_1").ok());

    // 1. Cutoff beyond durable LSN is rejected without truncating WAL.
    EXPECT_EQ(create_durable_checkpoint(*coord, *wal, 11U, true).status().code(),
              StatusCode::failed_precondition);
    EXPECT_EQ(wal->truncate_calls(), 0U);

    // 2. before_replace failure during mark_wal_truncated prevents wal.truncate().
    int before_calls = 0;
    coord->set_fault_hook([&](std::string_view stage) -> Status {
        if (stage == "before_replace") {
            ++before_calls;
            if (before_calls == 2) {
                return {StatusCode::io_error, "marker before_replace failure"};
            }
        }
        return {};
    });
    EXPECT_EQ(create_durable_checkpoint(*coord, *wal, 6U, true).status().code(),
              StatusCode::io_error);
    EXPECT_EQ(wal->truncate_calls(), 0U);
    EXPECT_EQ(coord->manifest_snapshot().wal_truncated_through, 0U);
    EXPECT_FALSE(coord->is_poisoned());
    coord->set_fault_hook({});

    // 3. Successful truncate observes durable wal_truncated_through >= through before truncate.
    Lsn observed_marker_on_truncate = 0;
    wal->set_on_truncate([&](Lsn through) {
        (void)through;
        observed_marker_on_truncate = coord->manifest_snapshot().wal_truncated_through;
    });
    auto ok_ckpt = create_durable_checkpoint(*coord, *wal, 6U, true);
    ASSERT_TRUE(ok_ckpt.ok()) << ok_ckpt.status().message();
    EXPECT_EQ(observed_marker_on_truncate, 6U);
    EXPECT_EQ(wal->truncated_through(), 6U);
    EXPECT_EQ(wal->truncate_calls(), 1U);

    // 4. Truncate failure after marker commit keeps conservative wal_truncated_through = 8.
    wal->fail_next_truncate();
    EXPECT_EQ(create_durable_checkpoint(*coord, *wal, 8U, true).status().code(),
              StatusCode::io_error);
    EXPECT_EQ(coord->manifest_snapshot().wal_truncated_through, 8U);
    EXPECT_EQ(wal->truncated_through(), 6U);

    // 5. after_replace failure during mark_wal_truncated poisons coordinator without truncating.
    const std::size_t calls_before_after_replace = wal->truncate_calls();
    int after_calls = 0;
    coord->set_fault_hook([&](std::string_view stage) -> Status {
        if (stage == "after_replace") {
            ++after_calls;
            if (after_calls == 2) {
                return {StatusCode::io_error, "marker after_replace failure"};
            }
        }
        return {};
    });
    EXPECT_EQ(create_durable_checkpoint(*coord, *wal, 10U, true).status().code(),
              StatusCode::io_error);
    EXPECT_EQ(after_calls, 2);
    EXPECT_TRUE(coord->is_poisoned());
    EXPECT_EQ(coord->manifest_snapshot().wal_truncated_through, 10U);
    EXPECT_EQ(wal->truncate_calls(), calls_before_after_replace);
    coord->set_fault_hook({});
}

TEST_F(RecoveryVacuumTest, ReplayFailureAfterFullSegmentLeavesManifestWalAndSegmentsUntouched) {
    Config cfg = make_cfg(/*seal_threshold=*/2);
    cfg.merge_factor = 4;
    auto wal = std::make_shared<test::FakeWal>();
    test::ManualExecutor fg(true);
    test::ManualExecutor bg(false);
    auto builder = std::make_shared<DiskSegmentBuilder>();

    auto make_ropts = [&]() {
        RecoveryOptions ropts;
        ropts.index_dir = dir_;
        ropts.config = cfg;
        ropts.active_factory = [&](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
            return std::shared_ptr<MutableSegment>(std::make_shared<DiskMutableSegment>(
                id, cfg, dir_ / "segments" / ("seg_" + std::to_string(id))));
        };
        ropts.wal = wal;
        ropts.foreground_pool = &fg;
        ropts.background_pool = &bg;
        ropts.segment_builder = builder;
        return ropts;
    };

    // Establish initial persisted index with seg_1 = {1, 2} at LSN 2.
    {
        auto rec = recover_lsm_index(make_ropts()).value();
        ASSERT_TRUE(rec.index->insert(vec_for(1), 1U, meta_for("v1")).ok());
        ASSERT_TRUE(rec.index->insert(vec_for(2), 2U, meta_for("v2")).ok());
        ASSERT_TRUE(rec.index->shutdown(true).ok());
    }
    const auto manifest_before = read_file_bytes(dir_ / "MANIFEST").value();
    const Lsn trunc_before = wal->truncated_through();

    // Append 2 valid inserts (enough to fill a segment during replay) plus 1 invalid insert.
    for (VecId id : {VecId{3}, VecId{4}}) {
        WalRecordView r;
        r.operation = WalOperation::insert;
        r.id = id;
        const auto v = vec_for(id);
        const auto m = meta_for("v" + std::to_string(id));
        r.vector = v;
        r.metadata = m;
        ASSERT_TRUE(wal->append(r).ok());
    }
    {
        WalRecordView bad;
        bad.operation = WalOperation::insert;
        bad.id = 5U;
        const std::vector<std::uint8_t> wrong_dim(2U, 0x7F);
        bad.vector = wrong_dim;
        ASSERT_TRUE(wal->append(bad).ok());
    }

    const auto failed = recover_lsm_index(make_ropts());
    ASSERT_FALSE(failed.ok());
    EXPECT_EQ(failed.status().code(), StatusCode::corrupt_data);

    // Durable manifest, WAL truncation boundary, original segments, and bg queue are unchanged.
    EXPECT_EQ(read_file_bytes(dir_ / "MANIFEST").value(), manifest_before);
    EXPECT_EQ(wal->truncated_through(), trunc_before);
    EXPECT_TRUE(fs::exists(dir_ / "segments" / "seg_1" / "manifest.json"));
    EXPECT_FALSE(fs::exists(dir_ / "segments" / "seg_2"));
    EXPECT_TRUE(fs::is_empty(dir_ / "staging"));
    EXPECT_EQ(bg.queued(), 0U);
}

TEST_F(RecoveryVacuumTest, ReplayAcrossMultipleSealsAndActiveTailSupportsSubsequentWrites) {
    Config cfg = make_cfg(/*seal_threshold=*/2);
    cfg.merge_factor = 4;
    auto wal = std::make_shared<test::FakeWal>();
    test::ManualExecutor fg(true);
    test::ManualExecutor bg(true);
    auto builder = std::make_shared<DiskSegmentBuilder>();

    auto make_ropts = [&]() {
        RecoveryOptions ropts;
        ropts.index_dir = dir_;
        ropts.config = cfg;
        ropts.active_factory = [&](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
            return std::shared_ptr<MutableSegment>(std::make_shared<DiskMutableSegment>(
                id, cfg, dir_ / "segments" / ("seg_" + std::to_string(id))));
        };
        ropts.wal = wal;
        ropts.foreground_pool = &fg;
        ropts.background_pool = &bg;
        ropts.segment_builder = builder;
        return ropts;
    };

    // Append 5 inserts (2 full seals + 1 active tail) and 2 removes directly to WAL.
    auto append_ins = [&](VecId id) {
        WalRecordView r;
        r.operation = WalOperation::insert;
        r.id = id;
        const auto v = vec_for(id);
        const auto m = meta_for("v" + std::to_string(id));
        r.vector = v;
        r.metadata = m;
        ASSERT_TRUE(wal->append(r).ok());
    };
    auto append_rem = [&](VecId id) {
        WalRecordView r;
        r.operation = WalOperation::remove;
        r.id = id;
        ASSERT_TRUE(wal->append(r).ok());
    };
    for (VecId id = 1; id <= 5; ++id) {
        append_ins(id);
    }
    append_rem(2U);
    append_rem(5U);

    // Recover using a borrowed-buffer WalReplay wrapper to confirm views are copied before next().
    class ScratchBufferWal final : public Wal {
      public:
        explicit ScratchBufferWal(std::shared_ptr<Wal> inner) : inner_(std::move(inner)) {}
        StatusOr<Lsn> append(const WalRecordView& r) override { return inner_->append(r); }
        Status flush(Lsn through) override { return inner_->flush(through); }
        Status truncate(Lsn through) override { return inner_->truncate(through); }
        StatusOr<std::unique_ptr<WalReplay>> replay(Lsn after) const override {
            auto raw_or = inner_->replay(after);
            if (!raw_or.ok()) {
                return raw_or.status();
            }
            return std::unique_ptr<WalReplay>(new BorrowedReplay(std::move(raw_or).value()));
        }

      private:
        class BorrowedReplay final : public WalReplay {
          public:
            explicit BorrowedReplay(std::unique_ptr<WalReplay> inner) : inner_(std::move(inner)) {}
            StatusOr<std::optional<WalRecordView>> next() override {
                std::fill(vec_buf_.begin(), vec_buf_.end(), std::uint8_t{0xAA});
                std::fill(meta_buf_.begin(), meta_buf_.end(), std::byte{0xBB});
                auto n_or = inner_->next();
                if (!n_or.ok()) {
                    return n_or.status();
                }
                const auto& record = n_or.value();
                if (!record.has_value()) {
                    return std::optional<WalRecordView>{};
                }
                const WalRecordView& src = *record;
                vec_buf_.assign(src.vector.begin(), src.vector.end());
                meta_buf_.assign(src.metadata.begin(), src.metadata.end());
                return std::optional<WalRecordView>{
                    WalRecordView{src.sequence, src.operation, src.id, vec_buf_, meta_buf_}};
            }

          private:
            std::unique_ptr<WalReplay> inner_;
            std::vector<std::uint8_t> vec_buf_;
            std::vector<std::byte> meta_buf_;
        };

        std::shared_ptr<Wal> inner_;
    };

    auto borrowed_wal = std::make_shared<ScratchBufferWal>(wal);
    RecoveryOptions ropts = make_ropts();
    ropts.wal = borrowed_wal;
    auto rec_or = recover_lsm_index(std::move(ropts));
    ASSERT_TRUE(rec_or.ok()) << rec_or.status().message();
    auto& rec = rec_or.value();
    EXPECT_EQ(rec.replayed_wal_records, 7U);
    EXPECT_EQ(rec.index->durable_wal_lsn(), 4U);
    EXPECT_EQ(wal->truncated_through(), 4U);
    EXPECT_EQ(rec.index->metadata_copy(1U).value(), meta_for("v1"));
    EXPECT_EQ(rec.index->metadata_copy(2U).status().code(), StatusCode::not_found);
    EXPECT_EQ(rec.index->metadata_copy(3U).value(), meta_for("v3"));
    EXPECT_EQ(rec.index->metadata_copy(4U).value(), meta_for("v4"));
    EXPECT_EQ(rec.index->metadata_copy(5U).status().code(), StatusCode::not_found);

    // Subsequent normal insert fills active tail (ID 5 + ID 6 -> seals seg_3 at LSN 8).
    ASSERT_TRUE(rec.index->insert(vec_for(6), 6U, meta_for("v6")).ok());
    EXPECT_EQ(rec.index->durable_wal_lsn(), 8U);
    ASSERT_TRUE(rec.index->shutdown(true).ok());

    auto rec2 = recover_lsm_index(make_ropts()).value();
    EXPECT_EQ(rec2.index->metadata_copy(1U).value(), meta_for("v1"));
    EXPECT_EQ(rec2.index->metadata_copy(2U).status().code(), StatusCode::not_found);
    EXPECT_EQ(rec2.index->metadata_copy(3U).value(), meta_for("v3"));
    EXPECT_EQ(rec2.index->metadata_copy(4U).value(), meta_for("v4"));
    EXPECT_EQ(rec2.index->metadata_copy(5U).status().code(), StatusCode::not_found);
    EXPECT_EQ(rec2.index->metadata_copy(6U).value(), meta_for("v6"));
    ASSERT_TRUE(rec2.index->shutdown(true).ok());
}

TEST_F(RecoveryVacuumTest, ReplayPersistenceFailureAfterStagedSealDoesNotPartiallyPublish) {
    Config cfg = make_cfg(/*seal_threshold=*/2);
    cfg.merge_factor = 4;
    auto wal = std::make_shared<test::FakeWal>();
    test::ManualExecutor fg(true);
    test::ManualExecutor bg(true);
    auto builder = std::make_shared<DiskSegmentBuilder>();

    auto active_factory = [&](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
        return std::shared_ptr<MutableSegment>(
            std::make_shared<test::FakeMutableSegment>(id, cfg.dimension));
    };
    auto make_persister = [&](int fail_on_call) -> SealSegmentPersister {
        auto calls = std::make_shared<int>(0);
        return [&, fail_on_call,
                calls](const Segment& sealed, SegmentId id, const fs::path& staging_dir,
                       const Config& c) -> StatusOr<std::shared_ptr<const Segment>> {
            ++(*calls);
            if (*calls == fail_on_call) {
                return Status{StatusCode::io_error, "injected staged seal persistence failure"};
            }
            auto read_or = sealed.read();
            if (!read_or.ok()) {
                return read_or.status();
            }
            return build_on_disk_segment(read_or.value()->vectors(), read_or.value()->metadata(),
                                         SegmentBuildOptions{c, id, 0U, staging_dir});
        };
    };

    // Establish initial index with seg_1 = {1, 2}.
    {
        RecoveryOptions init_opts;
        init_opts.index_dir = dir_;
        init_opts.config = cfg;
        init_opts.active_factory = active_factory;
        init_opts.wal = wal;
        init_opts.foreground_pool = &fg;
        init_opts.background_pool = &bg;
        init_opts.segment_builder = builder;
        init_opts.seal_segment_persister = make_persister(-1);
        auto rec = recover_lsm_index(std::move(init_opts)).value();
        ASSERT_TRUE(rec.index->insert(vec_for(1), 1U, meta_for("v1")).ok());
        ASSERT_TRUE(rec.index->insert(vec_for(2), 2U, meta_for("v2")).ok());
        ASSERT_TRUE(rec.index->shutdown(true).ok());
    }
    const auto manifest_before = read_file_bytes(dir_ / "MANIFEST").value();
    const Lsn trunc_before = wal->truncated_through();

    // Append 4 records (2 staged seals: #1 succeeds in staging, #2 fails!).
    for (VecId id = 3; id <= 6; ++id) {
        WalRecordView r;
        r.operation = WalOperation::insert;
        r.id = id;
        const auto v = vec_for(id);
        r.vector = v;
        ASSERT_TRUE(wal->append(r).ok());
    }

    RecoveryOptions fail_opts;
    fail_opts.index_dir = dir_;
    fail_opts.config = cfg;
    fail_opts.active_factory = active_factory;
    fail_opts.wal = wal;
    fail_opts.foreground_pool = &fg;
    fail_opts.background_pool = &bg;
    fail_opts.segment_builder = builder;
    fail_opts.seal_segment_persister = make_persister(2);
    const auto res = recover_lsm_index(std::move(fail_opts));
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().code(), StatusCode::io_error);
    EXPECT_EQ(read_file_bytes(dir_ / "MANIFEST").value(), manifest_before);
    EXPECT_EQ(wal->truncated_through(), trunc_before);
    EXPECT_TRUE(fs::exists(dir_ / "segments" / "seg_1" / "manifest.json"));
    EXPECT_FALSE(fs::exists(dir_ / "segments" / "seg_2"));
    EXPECT_TRUE(fs::is_empty(dir_ / "staging"));
}

TEST_F(RecoveryVacuumTest, HistoricalCheckpointRestoreAvoidsSegmentIdCollisionAndProtectsCkpts) {
    Config cfg = make_cfg(/*seal_threshold=*/2);
    cfg.merge_factor = 4;
    auto wal = std::make_shared<test::FakeWal>();
    test::ManualExecutor fg(true);
    test::ManualExecutor bg(true);
    auto builder = std::make_shared<DiskSegmentBuilder>();

    auto make_ropts = [&]() {
        RecoveryOptions ropts;
        ropts.index_dir = dir_;
        ropts.config = cfg;
        ropts.active_factory = [&](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
            return std::shared_ptr<MutableSegment>(std::make_shared<DiskMutableSegment>(
                id, cfg, dir_ / "segments" / ("seg_" + std::to_string(id))));
        };
        ropts.wal = wal;
        ropts.foreground_pool = &fg;
        ropts.background_pool = &bg;
        ropts.segment_builder = builder;
        return ropts;
    };

    // Phase 1: seg_1={1,2}, checkpoint ckpt1 (LSN 2).
    // Seal seg_2={3,4} while failing 2nd before_replace (mark_wal_truncated(4)) so WAL 3 & 4
    // remain intact while seg_2 exists on disk.
    CheckpointEntry ckpt1;
    {
        auto rec = recover_lsm_index(make_ropts()).value();
        ASSERT_TRUE(rec.index->insert(vec_for(1), 1U, meta_for("v1")).ok());
        ASSERT_TRUE(rec.index->insert(vec_for(2), 2U, meta_for("v2")).ok());
        ckpt1 = create_durable_checkpoint(*rec.coordinator, *wal, *rec.index, false).value();

        int before_calls = 0;
        rec.coordinator->set_fault_hook([&](std::string_view stage) -> Status {
            if (stage == "before_replace" && ++before_calls == 2) {
                return {StatusCode::io_error, "hold wal_truncated_through at 2"};
            }
            return {};
        });
        ASSERT_TRUE(rec.index->insert(vec_for(3), 3U, meta_for("v3")).ok());
        EXPECT_FALSE(rec.index->insert(vec_for(4), 4U, meta_for("v4")).ok());
        rec.coordinator->set_fault_hook({});
        ASSERT_TRUE(rec.index->shutdown(true).ok());
    }
    ASSERT_TRUE(fs::exists(dir_ / "segments" / "seg_2" / "manifest.json"));

    // Create a second checkpoint referencing seg_2 via a reopened coordinator, proving seg_2 stays
    // protected even after restoring ckpt1.
    {
        auto latest = recover_lsm_index(make_ropts()).value();
        auto ckpt2 = create_durable_checkpoint(*latest.coordinator, *wal, *latest.index, false);
        ASSERT_TRUE(ckpt2.ok()) << ckpt2.status().message();
        ASSERT_TRUE(latest.index->shutdown(true).ok());
    }

    // Restore ckpt1 while seg_2 exists and is protected by ckpt2.
    RecoveryOptions hist_opts = make_ropts();
    hist_opts.restore_checkpoint_id = ckpt1.checkpoint_id;
    auto restored_or = recover_lsm_index(std::move(hist_opts));
    ASSERT_TRUE(restored_or.ok()) << restored_or.status().message();
    auto& restored = restored_or.value();

    // New sealed segment must use a high-water id >= 3 (no collision with seg_2).
    bool saw_high_water_seg = false;
    for (const auto& s : restored.loaded_manifest.segments) {
        if (s.id >= 3U) {
            saw_high_water_seg = true;
        }
    }
    EXPECT_TRUE(saw_high_water_seg);
    EXPECT_TRUE(fs::exists(dir_ / "segments" / "seg_2" / "manifest.json"));
    for (VecId id = 1; id <= 4; ++id) {
        EXPECT_EQ(restored.index->metadata_copy(id).value(), meta_for("v" + std::to_string(id)));
    }
    ASSERT_TRUE(restored.index->shutdown(true).ok());

    // Duplicate ID in WAL during replay rejects cleanly without altering MANIFEST.
    const auto manifest_before_dup = read_file_bytes(dir_ / "MANIFEST").value();
    WalRecordView dup;
    dup.operation = WalOperation::insert;
    dup.id = 1U;
    const auto dv = vec_for(1);
    dup.vector = dv;
    ASSERT_TRUE(wal->append(dup).ok());
    EXPECT_EQ(recover_lsm_index(make_ropts()).status().code(), StatusCode::already_exists);
    EXPECT_EQ(read_file_bytes(dir_ / "MANIFEST").value(), manifest_before_dup);
}

} // namespace
} // namespace vdb::lsm
