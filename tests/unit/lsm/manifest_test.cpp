#include "manifest.hpp"
#include "internals/segment_store.hpp"
#include "support/lsm_test_doubles.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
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
    m.reclaimed_watermarks = {
        ReclaimedWatermark{200U, 150U},
        ReclaimedWatermark{105U, 120U},
    };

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
    ASSERT_EQ(d.reclaimed_watermarks.size(), 2U);
    EXPECT_EQ(d.reclaimed_watermarks[0].id, 105U);
    EXPECT_EQ(d.reclaimed_watermarks[0].wal_lsn, 120U);
    EXPECT_EQ(d.reclaimed_watermarks[1].id, 200U);
    EXPECT_EQ(d.reclaimed_watermarks[1].wal_lsn, 150U);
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
    opts.require_on_disk_segments = false;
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
    opts.require_on_disk_segments = false;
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
    opts.require_on_disk_segments = false;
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
            EXPECT_TRUE(coord->create_checkpoint().ok());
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

StatusOr<std::shared_ptr<const Segment>> write_real_segment(const fs::path& dir, SegmentId id,
                                                            std::uint32_t level,
                                                            const Config& cfg,
                                                            const std::vector<VecId>& ids) {
    fs::create_directories(dir);
    const std::uint32_t stride = test::compute_padded_stride(cfg.dimension);
    const std::size_t n = ids.size();
    std::vector<std::uint8_t> vec_buf(n * stride, 0U);
    std::vector<RowId> owned(n);
    std::vector<Blob> meta_blobs(n);
    for (std::size_t i = 0; i < n; ++i) {
        owned[i] = static_cast<RowId>(i);
        std::fill_n(vec_buf.begin() + static_cast<std::ptrdiff_t>(i * stride), cfg.dimension,
                    static_cast<std::uint8_t>(ids[i]));
    }
    std::vector<float> centroid(stride, 0.0F);
    std::array<std::uint64_t, 2> offsets{0U, static_cast<std::uint64_t>(n)};
    std::array<std::uint64_t, 2> empty_offsets{0U, 0U};
    std::array<float, 1> radii{0.0F};
    std::array<routing::HierarchyLevelView, 1> h_levels{
        routing::HierarchyLevelView{
            .centroids = CentroidBlock{centroid, 1U, cfg.dimension, stride},
            .owned_children = CsrView<NodeId>{empty_offsets, {}},
            .overlap_children = CsrView<NodeId>{empty_offsets, {}},
        },
    };
    vdb::segment_io::PostingDataView postings;
    postings.vectors = VectorBlock{vec_buf, n, cfg.dimension, stride};
    postings.ids = ids;
    postings.owned = CsrView<RowId>{offsets, owned};
    postings.overlap_rows = CsrView<RowId>{empty_offsets, {}};
    postings.centroids = CentroidBlock{centroid, 1U, cfg.dimension, stride};
    postings.radii = radii;
    postings.rows_clustered = (level != 0U);

    vdb::segment_io::SegmentWriteInput in{
        .postings = postings,
        .hierarchy = routing::HierarchyView{.levels = h_levels},
        .metadata = meta_blobs,
    };
    vdb::segment_io::SegmentWriteOptions wopts{.id = id, .level = level, .config = cfg};
    if (auto st = vdb::segment_io::write_segment(dir, in, wopts); !st.ok()) {
        return st;
    }
    return vdb::segment_io::open_segment(dir);
}

TEST_F(ManifestTest, ProductionRejectsMissingFilesAndPostReplacePoisonsWithoutSubstring) {
    PersistenceCoordinatorOptions opts;
    opts.index_dir = dir_;
    opts.config = make_cfg();
    // Default require_on_disk_segments = true.
    auto coord = PersistenceCoordinator::create(std::move(opts)).value();

    auto fake_seg = std::make_shared<test::FakeImmutableSegment>(
        1U, 8U, 32U, std::vector<test::StoredRow>{{1U, std::vector<std::uint8_t>(32, 1), {}}});
    EXPECT_EQ(
        coord->commit_seal(SealCommit{1U, fake_seg, 5U, 1U, nullptr}, "segments/seg_1").code(),
        StatusCode::not_found);
    EXPECT_TRUE(coord->manifest_snapshot().segments.empty());

    // Seal a real verified segment on disk.
    auto seg1_dir = coord->segment_path(1U);
    auto seg1 = write_real_segment(seg1_dir, 1U, 0U, make_cfg(), {10U, 11U}).value();
    auto seg1_tracked = coord->track_segment_lifetime(seg1, seg1_dir);
    ASSERT_TRUE(
        coord->commit_seal(SealCommit{1U, seg1_tracked, 5U, 2U, nullptr}, "segments/seg_1").ok());

    // Unsafe checkpoint past durable wal_checkpoint_lsn must be rejected.
    EXPECT_EQ(coord->create_checkpoint(6U).status().code(), StatusCode::failed_precondition);

    // Prepare seg_2 on disk and simulate post-replace failure WITHOUT "after_replace" in message.
    auto seg2_dir = coord->segment_path(2U);
    auto seg2 = write_real_segment(seg2_dir, 2U, 1U, make_cfg(), {10U, 11U}).value();
    coord->set_fault_hook([](std::string_view stage) -> Status {
        if (stage == "after_replace") {
            return {StatusCode::io_error, "simulated dir sync failure"};
        }
        return {};
    });

    MergePublishRequest mreq;
    mreq.retired_input_ids = {1U};
    mreq.replacement = GlobalSegmentEntry{2U, 1U, 2U, 2U, "segments/seg_2"};
    const MergeCommitResult commit_res = coord->commit_merge_with_outcome(mreq);
    EXPECT_EQ(commit_res.outcome, MergeOutcomeState::failed_after_commit);
    EXPECT_EQ(commit_res.status.code(), StatusCode::io_error);
    EXPECT_TRUE(coord->is_poisoned());

    // Subsequent commits with stale state must be refused and on-disk MANIFEST stays advanced.
    coord->set_fault_hook({});
    EXPECT_EQ(
        coord->commit_seal(SealCommit{3U, fake_seg, 9U, 1U, nullptr}, "segments/seg_3").code(),
        StatusCode::io_error);
    EXPECT_EQ(coord->create_checkpoint().status().code(), StatusCode::io_error);

    auto disk_manifest =
        decode_global_manifest(read_file_bytes(coord->manifest_path()).value()).value();
    ASSERT_EQ(disk_manifest.segments.size(), 1U);
    EXPECT_EQ(disk_manifest.segments[0].id, 2U);
}

TEST_F(ManifestTest, SegmentReadGuardAndRetainedCheckpointProtectSegmentDirectories) {
    PersistenceCoordinatorOptions opts;
    opts.index_dir = dir_;
    opts.config = make_cfg();
    opts.max_retained_checkpoints = 1U;
    auto coord = PersistenceCoordinator::create(std::move(opts)).value();

    const fs::path seg1_dir = coord->segment_path(1U);
    auto seg1_raw = write_real_segment(seg1_dir, 1U, 0U, make_cfg(), {1U, 2U}).value();
    auto seg1_tracked = coord->track_segment_lifetime(seg1_raw, seg1_dir);
    seg1_raw.reset();
    ASSERT_TRUE(
        coord->commit_seal(SealCommit{1U, seg1_tracked, 2U, 2U, nullptr}, "segments/seg_1").ok());

    // Hold a SegmentRead guard AFTER dropping the Segment handle and retiring seg_1 without ckpt.
    auto read_guard = seg1_tracked->read().value();
    const fs::path seg2_dir = coord->segment_path(2U);
    auto seg2_raw = write_real_segment(seg2_dir, 2U, 1U, make_cfg(), {1U, 2U}).value();
    auto seg2_tracked = coord->track_segment_lifetime(seg2_raw, seg2_dir);
    seg2_raw.reset();

    MergePublishRequest m1;
    m1.retired_input_ids = {1U};
    m1.replacement = GlobalSegmentEntry{2U, 1U, 2U, 2U, "segments/seg_2"};
    ASSERT_TRUE(coord->commit_merge(m1).ok());

    seg1_tracked.reset();
    EXPECT_TRUE(fs::exists(seg1_dir)); // Read guard is still open!
    read_guard.reset();
    EXPECT_FALSE(fs::exists(seg1_dir)); // Deleted only once SegmentRead guard drops.

    // Now test checkpoint directory protection: ckpt1 references seg_2.
    auto ckpt1 = coord->create_checkpoint().value();
    const fs::path seg3_dir = coord->segment_path(3U);
    auto seg3_raw = write_real_segment(seg3_dir, 3U, 1U, make_cfg(), {1U, 2U}).value();
    auto seg3_tracked = coord->track_segment_lifetime(seg3_raw, seg3_dir);
    seg3_raw.reset();

    MergePublishRequest m2;
    m2.retired_input_ids = {2U};
    m2.replacement = GlobalSegmentEntry{3U, 1U, 2U, 2U, "segments/seg_3"};
    ASSERT_TRUE(coord->commit_merge(m2).ok());
    seg2_tracked.reset();
    EXPECT_TRUE(fs::exists(seg2_dir)); // Still protected by retained ckpt1!

    // Taking ckpt2 evicts ckpt1 (retention = 1) and unprotects/deletes seg_2.
    auto ckpt2 = coord->create_checkpoint().value();
    (void)ckpt2;
    EXPECT_FALSE(fs::exists(dir_ / ckpt1.relative_path));
    EXPECT_FALSE(fs::exists(seg2_dir));
    EXPECT_TRUE(fs::exists(seg3_dir));
}

} // namespace
} // namespace vdb::lsm
