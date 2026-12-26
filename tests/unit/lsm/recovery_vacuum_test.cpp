#include "recovery.hpp"
#include "vacuum.hpp"
#include "support/lsm_test_doubles.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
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
        dir_ = fs::temp_directory_path() /
               ("vdb_lsm_recovery_test_" + std::string(info->name()) + "_" +
                std::to_string(counter.fetch_add(1U)));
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

    // Safe checkpoint + WAL truncation cannot exceed wal_checkpoint_lsn.
    EXPECT_EQ(coord->mark_wal_truncated(index->last_wal_lsn() + 10U).code(),
              StatusCode::failed_precondition);
    auto ckpt = create_durable_checkpoint(*coord, *wal, index->last_wal_lsn(), true);
    ASSERT_TRUE(ckpt.ok()) << ckpt.status().message();
    EXPECT_EQ(wal->truncated_through(), index->last_wal_lsn());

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

} // namespace
} // namespace vdb::lsm
