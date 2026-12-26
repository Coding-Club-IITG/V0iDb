#include "finalize.hpp"
#include "internals/segment_store.hpp"
#include "mutable_segment.hpp"
#include "recovery.hpp"
#include "support/lsm_test_doubles.hpp"
#include "vacuum.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace vdb::lsm {
namespace {

namespace fs = std::filesystem;

StatusOr<std::shared_ptr<const Segment>>
write_flat_on_disk_segment(const VectorStore& vectors, const MetadataStore& metadata,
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

// Stand-in for the not-yet-merged static clustering SegmentBuilder; uses real segment_io files.
class FlatDiskSegmentBuilder final : public SegmentBuilder {
  public:
    StatusOr<std::shared_ptr<const Segment>> build(const VectorStore& vectors,
                                                   const MetadataStore& metadata,
                                                   const SegmentBuildOptions& options,
                                                   ExecutionContext& execution,
                                                   BuildCounters& counters) override {
        (void)execution;
        counters.assign.vectors_scanned += vectors.size();
        return write_flat_on_disk_segment(vectors, metadata, options);
    }
};

class LsmInplaceIntegrationTest : public testing::Test {
  protected:
    void SetUp() override {
        static std::atomic<std::uint64_t> counter{0};
        const auto* info = testing::UnitTest::GetInstance()->current_test_info();
        dir_ = fs::temp_directory_path() / ("vdb_lsm_inplace_test_" + std::string(info->name()) +
                                            "_" + std::to_string(counter.fetch_add(1U)));
        fs::create_directories(dir_);
    }

    void TearDown() override {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }

    static constexpr std::uint32_t kDim = 8;

    struct CfgParams {
        std::uint64_t seal_threshold;
        std::uint32_t merge_factor = 2;
    };

    static Config make_cfg(const CfgParams& p) {
        Config cfg;
        cfg.dimension = kDim;
        cfg.seal_threshold = p.seal_threshold;
        cfg.durability = Durability::sync_on_write;
        cfg.backpressure = Backpressure::reject_inserts;
        cfg.branching_factor = 4;
        cfg.merge_factor = p.merge_factor;
        cfg.foreground_threads = 1;
        cfg.background_threads = 1;
        cfg.max_pending_merges = 4;
        cfg.metadata_size_cap = 256;
        cfg.seed = 42;
        return cfg;
    }

    static std::vector<std::uint8_t> vec_for(VecId id) {
        std::vector<std::uint8_t> out(kDim);
        for (std::uint32_t i = 0; i < kDim; ++i) {
            out[i] = static_cast<std::uint8_t>((id * 7U + i) & 0xFFU);
        }
        return out;
    }

    static std::vector<std::byte> meta_for(const std::string& text) {
        std::vector<std::byte> out;
        out.reserve(text.size());
        for (const char ch : text) {
            out.push_back(static_cast<std::byte>(ch));
        }
        return out;
    }

    static std::set<VecId> collect_live_ids(const LsmSnapshot& snap) {
        std::set<VecId> live;
        for (const auto& unit : snap.units) {
            auto read_or = unit.segment->read();
            EXPECT_TRUE(read_or.ok()) << read_or.status().message();
            if (!read_or.ok()) {
                continue;
            }
            const VectorStore& vectors = read_or.value()->vectors();
            for (std::uint64_t r = 0; r < vectors.size(); ++r) {
                const auto id_or = vectors.id(static_cast<RowId>(r));
                EXPECT_TRUE(id_or.ok());
                if (id_or.ok() && !snap.tombstones->contains(id_or.value())) {
                    EXPECT_TRUE(live.insert(id_or.value()).second);
                }
            }
        }
        return live;
    }

    fs::path dir_;
};

TEST_F(LsmInplaceIntegrationTest, RealInplaceActiveSealQueryDeleteMergeAndReopenOnDisk) {
    const Config cfg = make_cfg({.seal_threshold = 4, .merge_factor = 2});
    auto wal = std::make_shared<test::FakeWal>();
    test::ManualExecutor fg(true);
    test::ManualExecutor bg(true);
    ExecutionContext inplace_exec{fg, bg};
    auto builder = std::make_shared<FlatDiskSegmentBuilder>();

    auto make_ropts = [&]() {
        RecoveryOptions ropts;
        ropts.index_dir = dir_;
        ropts.config = cfg;
        ropts.active_factory = [&](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
            return vdb::inplace::create_mutable_segment(id, cfg, inplace_exec);
        };
        ropts.seal_segment_persister =
            [](const Segment& sealed, SegmentId id, const fs::path& staging_dir,
               const Config& c) -> StatusOr<std::shared_ptr<const Segment>> {
            const vdb::inplace::FinalizeOptions fopts{
                .segment_id = id,
                .level = 0U,
                .config = c,
                .staging_directory = staging_dir,
                .files = nullptr,
            };
            return vdb::inplace::persist_segment(sealed, fopts);
        };
        ropts.wal = wal;
        ropts.foreground_pool = &fg;
        ropts.background_pool = &bg;
        ropts.segment_builder = builder;
        return ropts; // Production default: allow_virtual_segments_for_testing = false.
    };

    // Phase 1: inserts + batch crossing seals -> real inplace finalize + persist_segment +
    // L0->L1 merge via FlatDiskSegmentBuilder, leaving 9 and 10 in active mutable segment.
    {
        auto rec_or = recover_lsm_index(make_ropts());
        ASSERT_TRUE(rec_or.ok()) << rec_or.status().message();
        auto& rec = rec_or.value();

        for (VecId id = 1; id <= 4; ++id) {
            const std::string text = (id % 2 == 0) ? ("m" + std::to_string(id)) : "";
            ASSERT_TRUE(rec.index->insert(vec_for(id), id, meta_for(text)).ok());
        }
        std::vector<std::uint8_t> batch_vecs;
        std::vector<VecId> batch_ids;
        std::vector<std::vector<std::byte>> batch_meta_storage;
        std::vector<Blob> batch_metas;
        for (VecId id = 5; id <= 10; ++id) {
            const auto v = vec_for(id);
            batch_vecs.insert(batch_vecs.end(), v.begin(), v.end());
            batch_ids.push_back(id);
            batch_meta_storage.push_back(meta_for("b" + std::to_string(id)));
        }
        batch_metas.reserve(batch_meta_storage.size());
        for (const auto& m : batch_meta_storage) {
            batch_metas.push_back(m);
        }
        ASSERT_TRUE(rec.index->insert_batch(batch_vecs, batch_ids, batch_metas).ok());
        ASSERT_FALSE(rec.index->is_poisoned());
        EXPECT_EQ(rec.index->cascade_entries().size(), 1U);
        EXPECT_EQ(rec.index->cascade_entries()[0].level, 1U);

        // Query planning checks against live snapshot combining on-disk L1 and active inplace L0.
        auto snap_or = rec.index->snapshot();
        ASSERT_TRUE(snap_or.ok());
        EXPECT_EQ(collect_live_ids(snap_or.value()),
                  (std::set<VecId>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}));
        EXPECT_EQ(QueryPlan::allocate(snap_or.value().units, SearchParams{.posting_budget = 0})
                      .status()
                      .code(),
                  StatusCode::invalid_argument);
        auto alloc_or =
            QueryPlan::allocate(snap_or.value().units, SearchParams{.posting_budget = 8});
        ASSERT_TRUE(alloc_or.ok());
        std::size_t budget_sum = 0;
        for (const auto& a : alloc_or.value()) {
            budget_sum += a.postings;
        }
        EXPECT_EQ(budget_sum, 8U);

        // Delete sealed ID 2 and active ID 9; verify live counts and metadata lookup.
        ASSERT_TRUE(rec.index->remove(2U).ok());
        ASSERT_TRUE(rec.index->remove(9U).ok());
        EXPECT_EQ(rec.index->metadata_copy(2U).status().code(), StatusCode::not_found);
        EXPECT_EQ(rec.index->metadata_copy(9U).status().code(), StatusCode::not_found);
        EXPECT_EQ(rec.index->metadata_copy(4U).value(), meta_for("m4"));
        EXPECT_EQ(rec.index->metadata_copy(10U).value(), meta_for("b10"));

        auto snap_after_del = rec.index->snapshot();
        ASSERT_TRUE(snap_after_del.ok());
        EXPECT_EQ(collect_live_ids(snap_after_del.value()),
                  (std::set<VecId>{1, 3, 4, 5, 6, 7, 8, 10}));
        ASSERT_TRUE(rec.index->shutdown(true).ok());
    }

    // Phase 2: Reopen on disk and confirm all persisted + replayed state matches.
    {
        auto rec2_or = recover_lsm_index(make_ropts());
        ASSERT_TRUE(rec2_or.ok()) << rec2_or.status().message();
        auto& rec2 = rec2_or.value();
        auto snap2 = rec2.index->snapshot();
        ASSERT_TRUE(snap2.ok());
        EXPECT_EQ(collect_live_ids(snap2.value()), (std::set<VecId>{1, 3, 4, 5, 6, 7, 8, 10}));
        EXPECT_EQ(rec2.index->metadata_copy(2U).status().code(), StatusCode::not_found);
        EXPECT_EQ(rec2.index->metadata_copy(9U).status().code(), StatusCode::not_found);
        EXPECT_EQ(rec2.index->metadata_copy(4U).value(), meta_for("m4"));
        EXPECT_EQ(rec2.index->metadata_copy(10U).value(), meta_for("b10"));
        ASSERT_TRUE(rec2.index->shutdown(true).ok());
    }
}

TEST_F(LsmInplaceIntegrationTest, TransactionalReplayWithRealInplacePersistHandlesFailure) {
    const Config cfg = make_cfg({.seal_threshold = 2, .merge_factor = 4});
    auto wal = std::make_shared<test::FakeWal>();
    test::ManualExecutor fg(true);
    test::ManualExecutor bg(true);
    ExecutionContext inplace_exec{fg, bg};
    auto builder = std::make_shared<FlatDiskSegmentBuilder>();

    for (VecId id = 1; id <= 5; ++id) {
        WalRecordView r;
        r.operation = WalOperation::insert;
        r.id = id;
        const auto v = vec_for(id);
        const auto m = meta_for("r" + std::to_string(id));
        r.vector = v;
        r.metadata = m;
        ASSERT_TRUE(wal->append(r).ok());
    }
    {
        WalRecordView rem;
        rem.operation = WalOperation::remove;
        rem.id = 2U;
        ASSERT_TRUE(wal->append(rem).ok());
    }

    auto make_persister = [&](int fail_on_call) -> SealSegmentPersister {
        auto calls = std::make_shared<int>(0);
        return
            [fail_on_call, calls](const Segment& sealed, SegmentId id, const fs::path& staging_dir,
                                  const Config& c) -> StatusOr<std::shared_ptr<const Segment>> {
                if (++(*calls) == fail_on_call) {
                    return Status{StatusCode::io_error, "injected inplace persist failure"};
                }
                const vdb::inplace::FinalizeOptions fopts{
                    .segment_id = id,
                    .level = 0U,
                    .config = c,
                    .staging_directory = staging_dir,
                    .files = nullptr,
                };
                return vdb::inplace::persist_segment(sealed, fopts);
            };
    };

    // Fail on the 2nd staged persist_segment call: nothing may be published or truncated.
    {
        RecoveryOptions fail_opts;
        fail_opts.index_dir = dir_;
        fail_opts.config = cfg;
        fail_opts.active_factory = [&](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
            return vdb::inplace::create_mutable_segment(id, cfg, inplace_exec);
        };
        fail_opts.seal_segment_persister = make_persister(2);
        fail_opts.wal = wal;
        fail_opts.foreground_pool = &fg;
        fail_opts.background_pool = &bg;
        fail_opts.segment_builder = builder;
        EXPECT_EQ(recover_lsm_index(std::move(fail_opts)).status().code(), StatusCode::io_error);
        EXPECT_FALSE(fs::exists(dir_ / "MANIFEST"));
        EXPECT_EQ(wal->truncated_through(), 0U);
        EXPECT_FALSE(fs::exists(dir_ / "segments" / "seg_1"));
    }

    // Retry cleanly: stages 2 real inplace persisted seals + 1 active tail, truncates through 4.
    RecoveryOptions ok_opts;
    ok_opts.index_dir = dir_;
    ok_opts.config = cfg;
    ok_opts.active_factory = [&](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
        return vdb::inplace::create_mutable_segment(id, cfg, inplace_exec);
    };
    ok_opts.seal_segment_persister = make_persister(-1);
    ok_opts.wal = wal;
    ok_opts.foreground_pool = &fg;
    ok_opts.background_pool = &bg;
    ok_opts.segment_builder = builder;
    auto rec_or = recover_lsm_index(std::move(ok_opts));
    ASSERT_TRUE(rec_or.ok()) << rec_or.status().message();
    auto& rec = rec_or.value();
    EXPECT_EQ(rec.index->durable_wal_lsn(), 4U);
    EXPECT_EQ(wal->truncated_through(), 4U);
    EXPECT_EQ(rec.index->metadata_copy(1U).value(), meta_for("r1"));
    EXPECT_EQ(rec.index->metadata_copy(2U).status().code(), StatusCode::not_found);
    EXPECT_EQ(rec.index->metadata_copy(3U).value(), meta_for("r3"));
    EXPECT_EQ(rec.index->metadata_copy(4U).value(), meta_for("r4"));
    EXPECT_EQ(rec.index->metadata_copy(5U).value(), meta_for("r5"));
    ASSERT_TRUE(rec.index->shutdown(true).ok());
}

} // namespace
} // namespace vdb::lsm
