#include "manifest.hpp"
#include "support/lsm_test_doubles.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace vdb::lsm {
namespace {

namespace fs = std::filesystem;

class ManifestTest : public testing::Test {
  protected:
    void SetUp() override {
        static std::atomic<std::uint64_t> counter{0};
        const auto* info = testing::UnitTest::GetInstance()->current_test_info();
        dir_ = fs::temp_directory_path() / ("vdb_lsm_manifest_test_" + std::string(info->name()) +
                                            "_" + std::to_string(counter.fetch_add(1U)));
        fs::create_directories(dir_);
    }

    void TearDown() override {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }

    static Config make_cfg() {
        Config cfg;
        cfg.dimension = 8;
        cfg.seal_threshold = 4;
        cfg.durability = Durability::sync_on_write;
        cfg.backpressure = Backpressure::reject_inserts;
        cfg.branching_factor = 16;
        cfg.merge_factor = 2;
        cfg.foreground_threads = 1;
        cfg.background_threads = 1;
        cfg.max_pending_merges = 2;
        cfg.metadata_size_cap = 1024;
        cfg.seed = 42;
        return cfg;
    }

    static std::vector<std::byte> serialize_tombstones(std::span<const VecId> ids) {
        TombstoneSet set;
        EXPECT_TRUE(set.add_batch(ids).ok());
        auto snap = set.snapshot().value();
        return TombstoneSet::serialize(*snap).value();
    }

    fs::path dir_;
};

TEST_F(ManifestTest, EncodeDecodeRoundTripAndDeterministicOrder) {
    GlobalManifest m;
    m.generation = 7;
    m.config = make_cfg();
    m.next_segment_id = 12;
    m.wal_checkpoint_lsn = 99;
    m.wal_truncated_through = 50;
    m.tombstone_blob = serialize_tombstones(std::vector<VecId>{900, 10, 42});
    m.segments = {
        GlobalSegmentEntry{9, 1, 200, 180, "segments/seg_9"},
        GlobalSegmentEntry{3, 0, 100, 99, "segments/seg_3"},
    };
    m.checkpoints = {
        CheckpointEntry{1, 5, 60, "checkpoints/ckpt_1_5.vdbm"},
    };
    m.pending_obsolete_dirs = {"segments/seg_1", "segments/seg_2"};

    auto encoded_or = encode_global_manifest(m);
    ASSERT_TRUE(encoded_or.ok()) << encoded_or.status().message();
    auto decoded_or = decode_global_manifest(encoded_or.value());
    ASSERT_TRUE(decoded_or.ok()) << decoded_or.status().message();
    const GlobalManifest& d = decoded_or.value();

    EXPECT_EQ(d.generation, 7U);
    EXPECT_EQ(d.config.dimension, 8U);
    EXPECT_EQ(d.config.seal_threshold, 4U);
    EXPECT_EQ(d.config.seed, 42U);
    EXPECT_EQ(d.next_segment_id, 12U);
    EXPECT_EQ(d.wal_checkpoint_lsn, 99U);
    EXPECT_EQ(d.wal_truncated_through, 50U);
    ASSERT_EQ(d.segments.size(), 2U);
    // Encoded deterministically sorted by segment id.
    EXPECT_EQ(d.segments[0].id, 3U);
    EXPECT_EQ(d.segments[1].id, 9U);
    ASSERT_EQ(d.checkpoints.size(), 1U);
    EXPECT_EQ(d.checkpoints[0].checkpoint_id, 1U);
    ASSERT_EQ(d.pending_obsolete_dirs.size(), 2U);
}

TEST_F(ManifestTest, RejectsCorruptTruncatedTrailingAndUnsafePaths) {
    GlobalManifest m;
    m.config = make_cfg();
    m.next_segment_id = 5;
    m.tombstone_blob = serialize_tombstones(std::vector<VecId>{1, 2});
    m.segments = {GlobalSegmentEntry{2, 0, 10, 8, "segments/seg_2"}};
    auto raw = encode_global_manifest(m).value();

    // Truncated.
    EXPECT_EQ(decode_global_manifest(Blob(raw).first(10)).status().code(),
              StatusCode::corrupt_data);
    EXPECT_EQ(decode_global_manifest(Blob(raw).first(raw.size() - 1)).status().code(),
              StatusCode::corrupt_data);

    // Trailing byte.
    auto trailing = raw;
    trailing.push_back(std::byte{0});
    EXPECT_EQ(decode_global_manifest(trailing).status().code(), StatusCode::corrupt_data);

    // Bit flip -> CRC mismatch.
    auto flipped = raw;
    flipped[20] ^= std::byte{0x01};
    EXPECT_EQ(decode_global_manifest(flipped).status().code(), StatusCode::corrupt_data);

    // Unsupported version.
    GlobalManifest bad_ver = m;
    bad_ver.format_version = 99;
    EXPECT_EQ(encode_global_manifest(bad_ver).status().code(), StatusCode::failed_precondition);

    // Path traversal rejected.
    EXPECT_EQ(validate_relative_path("../escape").code(), StatusCode::invalid_argument);
    EXPECT_EQ(validate_relative_path("/abs/path").code(), StatusCode::invalid_argument);
    EXPECT_EQ(validate_relative_path("segments\\seg_1").code(), StatusCode::invalid_argument);
    EXPECT_EQ(validate_relative_path("C:seg_1").code(), StatusCode::invalid_argument);

    GlobalManifest bad_seg = m;
    bad_seg.segments[0].relative_dir = "../bad";
    EXPECT_FALSE(encode_global_manifest(bad_seg).ok());
}

TEST_F(ManifestTest, ValidatesPersistentConfigAndAllowsRuntimeChanges) {
    Config expected = make_cfg();
    Config loaded = expected;
    EXPECT_TRUE(validate_persistent_config(expected, loaded).ok());

    // Runtime-only changes are permitted.
    loaded.durability = Durability::explicit_flush;
    loaded.backpressure = Backpressure::block_inserts;
    loaded.foreground_threads = 4;
    loaded.background_threads = 2;
    loaded.max_pending_merges = 8;
    EXPECT_TRUE(validate_persistent_config(expected, loaded).ok());

    Config bad = expected;
    bad.dimension = 16;
    EXPECT_EQ(validate_persistent_config(expected, bad).code(), StatusCode::invalid_argument);
    bad = expected;
    bad.seal_threshold = 99;
    EXPECT_EQ(validate_persistent_config(expected, bad).code(), StatusCode::invalid_argument);
    bad = expected;
    bad.merge_factor = 3;
    EXPECT_EQ(validate_persistent_config(expected, bad).code(), StatusCode::invalid_argument);
    bad = expected;
    bad.seed = 777;
    EXPECT_EQ(validate_persistent_config(expected, bad).code(), StatusCode::invalid_argument);
}

TEST_F(ManifestTest, ConcurrentSealDoesNotResurrectMergeRetiredTombstones) {
    PersistenceCoordinatorOptions opts;
    opts.index_dir = dir_;
    opts.config = make_cfg();
    auto coord_or = PersistenceCoordinator::create(std::move(opts));
    ASSERT_TRUE(coord_or.ok()) << coord_or.status().message();
    auto coord = std::move(coord_or).value();

    // Seal segment 1 with tombstone for vector 100.
    TombstoneSet ts1;
    ASSERT_TRUE(ts1.add(100U).ok());
    auto snap1 = ts1.snapshot().value();
    SealCommit c1{1U, nullptr, 10U, 3U, snap1};
    ASSERT_TRUE(coord->commit_seal(c1, coord->segment_relative_dir(1U)).ok());

    // Writer starts sealing segment 2 and snapshots {100, 200} BEFORE a merge retires 100.
    const SealToken token = coord->begin_seal();
    TombstoneSet ts2;
    ASSERT_TRUE(ts2.add_batch(std::vector<VecId>{100U, 200U}).ok());
    auto stale_seal_snap = ts2.snapshot().value();

    // Background merge retires segment 1 and reclaims tombstone 100.
    MergePublishRequest mreq;
    mreq.retired_input_ids = {1U};
    mreq.reclaimed_ids = {100U};
    mreq.replacement = GlobalSegmentEntry{3U, 1U, 2U, 2U, coord->segment_relative_dir(3U)};
    ASSERT_TRUE(coord->commit_merge(mreq).ok());

    // Now writer completes commit_seal with stale_seal_snap; 100 must NOT reappear!
    SealCommit c2{2U, nullptr, 20U, 4U, stale_seal_snap};
    ASSERT_TRUE(coord->commit_seal(c2, coord->segment_relative_dir(2U), token).ok());

    auto final_tomb = coord->tombstone_snapshot().value();
    EXPECT_FALSE(final_tomb->contains(100U));
    EXPECT_TRUE(final_tomb->contains(200U));
}

TEST_F(ManifestTest, FaultInjectionPreservesManifestAndDeferredRetirementDeletesOnRelease) {
    PersistenceCoordinatorOptions opts;
    opts.index_dir = dir_;
    opts.config = make_cfg();
    auto coord = PersistenceCoordinator::create(std::move(opts)).value();
    const fs::path seg1_dir = coord->segment_path(1U);
    fs::create_directories(seg1_dir);
    {
        std::ofstream f(seg1_dir / "marker.bin", std::ios::binary);
        f << "seg1";
    }

    auto seg1_raw = std::make_shared<test::FakeImmutableSegment>(
        1U, 8U, 32U, std::vector<test::StoredRow>{{10U, std::vector<std::uint8_t>(32, 1), {}}});
    auto seg1_tracked = coord->track_segment_lifetime(seg1_raw, seg1_dir);

    {
        SealCommit c1{1U, seg1_tracked, 5U, 1U, TombstoneSet().snapshot().value()};
        ASSERT_TRUE(coord->commit_seal(c1, coord->segment_relative_dir(1U)).ok());
    }

    // Inject failure before atomic_replace; manifest and seg1 must stay intact.
    coord->set_fault_hook([](std::string_view stage) -> Status {
        if (stage == "before_replace") {
            return {StatusCode::io_error, "simulated crash before_replace"};
        }
        return {};
    });

    MergePublishRequest mreq;
    mreq.retired_input_ids = {1U};
    mreq.reclaimed_ids = {};
    mreq.replacement = GlobalSegmentEntry{2U, 1U, 1U, 1U, coord->segment_relative_dir(2U)};
    EXPECT_EQ(coord->commit_merge(mreq).code(), StatusCode::io_error);
    EXPECT_EQ(coord->manifest_snapshot().generation, 2U);
    EXPECT_TRUE(fs::exists(seg1_dir));

    // Clear fault hook and commit empty replacement; seg1_dir must stay while seg1_tracked is held!
    coord->set_fault_hook({});
    MergePublishRequest empty_req;
    empty_req.retired_input_ids = {1U};
    empty_req.reclaimed_ids = {};
    ASSERT_TRUE(coord->commit_merge(empty_req).ok());
    EXPECT_TRUE(coord->manifest_snapshot().segments.empty());
    EXPECT_TRUE(fs::exists(seg1_dir));

    // Releasing the last tracked Segment reference deletes seg1_dir from disk.
    seg1_tracked.reset();
    EXPECT_FALSE(fs::exists(seg1_dir));
}

TEST_F(ManifestTest, ConcurrentSealsAndMergesSerializeCleanly) {
    PersistenceCoordinatorOptions opts;
    opts.index_dir = dir_;
    opts.config = make_cfg();
    auto coord = PersistenceCoordinator::create(std::move(opts)).value();
    std::atomic<bool> start{false};

    std::thread seal_thread([&]() {
        while (!start.load(std::memory_order_acquire)) {
        }
        for (SegmentId id = 1; id <= 12; ++id) {
            SealCommit c{id, nullptr, id * 10U, 2U, nullptr};
            EXPECT_TRUE(coord->commit_seal(c, coord->segment_relative_dir(id)).ok());
        }
    });

    std::thread ckpt_thread([&]() {
        while (!start.load(std::memory_order_acquire)) {
        }
        for (int i = 0; i < 6; ++i) {
            EXPECT_TRUE(coord->create_checkpoint(static_cast<Lsn>((i + 1) * 5)).ok());
        }
    });

    start.store(true, std::memory_order_release);
    seal_thread.join();
    ckpt_thread.join();

    const GlobalManifest snap = coord->manifest_snapshot();
    EXPECT_EQ(snap.segments.size(), 12U);
    EXPECT_LE(snap.checkpoints.size(), 4U);
    EXPECT_EQ(snap.generation, 1U + 12U + 6U);
}

} // namespace
} // namespace vdb::lsm
