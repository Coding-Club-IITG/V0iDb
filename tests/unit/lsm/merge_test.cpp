#include "internals/segment_store.hpp"
#include "merge.hpp"
#include "support/lsm_test_doubles.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace vdb::lsm {
namespace {

namespace fs = std::filesystem;

// Real on-disk SegmentBuilder adapter using Internals' segment_io::write_segment
// without clustering (1 posting owning all rows + 1-level trivial hierarchy) so
// we can test genuine on-disk segment persistence, verification, and merge equivalence.
class OnDiskSegmentBuilder final : public SegmentBuilder {
  public:
    StatusOr<std::shared_ptr<const Segment>> build(const VectorStore& vectors,
                                                   const MetadataStore& metadata,
                                                   const SegmentBuildOptions& options,
                                                   ExecutionContext& execution,
                                                   BuildCounters& counters) override {
        (void)execution;
        if (fail_next_) {
            fail_next_ = false;
            return Status{StatusCode::io_error, "injected on-disk builder failure"};
        }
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

        vdb::segment_io::PostingDataView postings;
        postings.vectors = VectorBlock{vec_buf, static_cast<std::size_t>(n), dim, stride};
        postings.ids = ext_ids;
        postings.owned = CsrView<RowId>{offsets, owned};
        postings.overlap_rows = CsrView<RowId>{empty_offsets, {}};
        postings.overlap_distances = {};
        postings.centroids = CentroidBlock{centroid, 1U, dim, stride};
        const std::array<float, 1> radii{0.0F};
        postings.radii = radii;
        postings.rows_clustered = (options.level != 0U);

        std::array<routing::HierarchyLevelView, 1> h_levels{
            routing::HierarchyLevelView{
                .centroids = CentroidBlock{centroid, 1U, dim, stride},
                .owned_children = CsrView<NodeId>{empty_offsets, {}},
                .overlap_children = CsrView<NodeId>{empty_offsets, {}},
            },
        };
        routing::HierarchyView hierarchy{.levels = h_levels};

        vdb::segment_io::SegmentWriteInput write_in{
            .postings = postings,
            .hierarchy = hierarchy,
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
        counters.assign.vectors_scanned += n;
        return vdb::segment_io::open_segment(options.directory);
    }

    void fail_next() { fail_next_ = true; }

  private:
    bool fail_next_ = false;
};

class MergeTest : public testing::Test {
  protected:
    void SetUp() override {
        static std::atomic<std::uint64_t> counter{0};
        const auto* info = testing::UnitTest::GetInstance()->current_test_info();
        dir_ = fs::temp_directory_path() / ("vdb_lsm_merge_test_" + std::string(info->name()) +
                                            "_" + std::to_string(counter.fetch_add(1U)));
        fs::create_directories(dir_);
    }

    void TearDown() override {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }

    static Config make_cfg(std::uint32_t dim = 8) {
        Config cfg;
        cfg.dimension = dim;
        cfg.seal_threshold = 4;
        cfg.durability = Durability::sync_on_write;
        cfg.backpressure = Backpressure::reject_inserts;
        cfg.branching_factor = 16;
        cfg.merge_factor = 2;
        cfg.foreground_threads = 1;
        cfg.background_threads = 1;
        cfg.max_pending_merges = 2;
        cfg.metadata_size_cap = 1024;
        return cfg;
    }

    static std::vector<std::byte> bytes_of(const std::string& s) {
        std::vector<std::byte> out;
        out.reserve(s.size());
        for (const char c : s) {
            out.push_back(static_cast<std::byte>(c));
        }
        return out;
    }

    struct RowFill {
        std::uint32_t dim;
        std::uint8_t val;
    };

    static test::StoredRow make_row(VecId id, RowFill fill, const std::string& meta = "") {
        test::StoredRow r;
        r.id = id;
        r.vec.assign(test::compute_padded_stride(fill.dim), 0U);
        std::fill_n(r.vec.begin(), fill.dim, fill.val);
        r.meta = bytes_of(meta);
        return r;
    }

    fs::path dir_;
};

TEST_F(MergeTest, CompositeAdaptersZeroCopyContiguousAndAlignedGapBlocks) {
    constexpr std::uint32_t dim = 8;
    constexpr std::uint32_t stride = 32;
    auto seg1 = std::make_shared<test::FakeImmutableSegment>(1U, dim, stride,
                                                             std::vector<test::StoredRow>{
                                                                 make_row(10, {dim, 1}, "m10"),
                                                                 make_row(11, {dim, 2}, ""),
                                                                 make_row(12, {dim, 3}, "m12"),
                                                                 make_row(13, {dim, 4}, ""),
                                                             });
    auto seg2 = std::make_shared<test::FakeImmutableSegment>(2U, dim, stride,
                                                             std::vector<test::StoredRow>{
                                                                 make_row(20, {dim, 5}, ""),
                                                                 make_row(21, {dim, 6}, ""),
                                                             });

    TombstoneSet ts;
    ASSERT_TRUE(ts.add(11U).ok());
    auto tomb_snap = ts.snapshot().value();

    const std::vector<MergeInputSegment> inputs = {
        {seg1, 1U, 0U},
        {seg2, 2U, 0U},
    };
    auto view_or = CompositeMergeView::create(inputs, tomb_snap.get(), dim);
    ASSERT_TRUE(view_or.ok()) << view_or.status().message();
    CompositeMergeView view = std::move(view_or).value();

    // 5 surviving rows (10, 12, 13, 20, 21), 2 populated metadata -> SPARSE (< 50%).
    EXPECT_EQ(view.surviving_count, 5U);
    EXPECT_EQ(view.reclaimed_ids, (std::vector<VecId>{11U}));
    EXPECT_EQ(view.metadata->encoding(), MetadataEncoding::sparse);
    EXPECT_EQ(view.vectors->size(), 5U);

    // Contiguous zero-copy block inside seg1 [12, 13] (composite rows 1..2).
    auto blk_contig = view.vectors->block(1U, 2U);
    ASSERT_TRUE(blk_contig.ok());
    EXPECT_EQ(blk_contig.value().rows, 2U);
    EXPECT_EQ(blk_contig.value().data[0], 3U);
    EXPECT_EQ(blk_contig.value().data[stride], 4U);

    // Gap + cross-segment block [10, 12, 13, 20] (composite rows 0..3) -> 64-byte aligned.
    auto blk_cross = view.vectors->block(0U, 4U);
    ASSERT_TRUE(blk_cross.ok());
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(blk_cross.value().data.data()) % block_alignment,
              0U);
    EXPECT_EQ(blk_cross.value().data[0], 1U);
    EXPECT_EQ(blk_cross.value().data[stride], 3U);
    EXPECT_EQ(blk_cross.value().data[std::size_t{2} * stride], 4U);
    EXPECT_EQ(blk_cross.value().data[std::size_t{3} * stride], 5U);

    // Concurrent reads across threads must remain TSan-clean.
    std::vector<std::thread> readers;
    readers.reserve(4U);
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&]() {
            for (int iter = 0; iter < 50; ++iter) {
                auto b = view.vectors->block(0U, 5U);
                ASSERT_TRUE(b.ok());
                EXPECT_EQ(view.vectors->id(4U).value(), 21U);
                EXPECT_EQ(view.metadata->at(0U).value().size(), 3U);
            }
        });
    }
    for (auto& th : readers) {
        th.join();
    }
}

TEST_F(MergeTest, OnDiskMergePromotesSegmentAndMatchesDirectStaticBuild) {
    const Config cfg = make_cfg(8U);
    PersistenceCoordinatorOptions coord_opts;
    coord_opts.index_dir = dir_;
    coord_opts.config = cfg;
    auto coord = PersistenceCoordinator::create(std::move(coord_opts)).value();
    auto builder = std::make_shared<OnDiskSegmentBuilder>();
    test::ManualExecutor fg(true);
    test::ManualExecutor bg(true);

    // Write two real on-disk segments via SegmentBuilder and register them in manifest.
    ExecutionContext exec{fg, bg};
    auto write_input_seg = [&](SegmentId id, std::vector<test::StoredRow> rows) {
        auto shared_rows = std::make_shared<std::vector<test::StoredRow>>(std::move(rows));
        test::FakeVectorStore vs(cfg.dimension, 32U, shared_rows);
        test::FakeMetadataStore ms(shared_rows);
        BuildCounters c;
        const fs::path seg_dir = coord->segment_path(id);
        fs::create_directories(seg_dir);
        auto seg =
            builder->build(vs, ms, SegmentBuildOptions{cfg, id, 0U, seg_dir}, exec, c).value();
        auto tracked = coord->track_segment_lifetime(std::move(seg), seg_dir);
        SealCommit sc{id, tracked, id * 10U, shared_rows->size(), nullptr};
        EXPECT_TRUE(coord->commit_seal(sc, coord->segment_relative_dir(id)).ok());
        return tracked;
    };

    auto seg1 =
        write_input_seg(1U, {make_row(100, {8, 11}, "alpha"), make_row(101, {8, 22}, "beta")});
    auto seg2 = write_input_seg(2U, {make_row(102, {8, 33}, ""), make_row(103, {8, 44}, "delta")});

    TombstoneSet ts;
    ASSERT_TRUE(ts.add(101U).ok());
    auto tomb_snap = ts.snapshot().value();

    PersistentMergeBackendOptions backend_opts;
    backend_opts.config = cfg;
    backend_opts.builder = builder;
    backend_opts.foreground_pool = &fg;
    backend_opts.background_pool = &bg;
    backend_opts.coordinator = coord;
    backend_opts.verify_on_disk_output = true;
    auto backend = PersistentMergeBackend::create(std::move(backend_opts)).value();

    MergeTaskSpec spec;
    spec.job_id = 1;
    spec.kind = JobKind::merge;
    spec.output_id = 3;
    spec.output_level = 1;
    spec.tombstones = tomb_snap;
    spec.inputs = {{seg1, 1U, 0U}, {seg2, 2U, 0U}};

    const MergeTaskResult res = backend->execute(spec);
    ASSERT_EQ(res.state, MergeOutcomeState::succeeded_committed) << res.status.message();
    ASSERT_NE(res.replacement, nullptr);
    EXPECT_EQ(res.reclaimed_ids, (std::vector<VecId>{101U}));
    EXPECT_TRUE(fs::exists(coord->segment_path(3U) / "manifest.json"));

    // Direct static build over the exact surviving union for merge equivalence check.
    auto direct_rows = std::make_shared<std::vector<test::StoredRow>>(std::vector<test::StoredRow>{
        make_row(100, {8, 11}, "alpha"),
        make_row(102, {8, 33}, ""),
        make_row(103, {8, 44}, "delta"),
    });
    test::FakeVectorStore direct_vs(cfg.dimension, 32U, direct_rows);
    test::FakeMetadataStore direct_ms(direct_rows);
    BuildCounters direct_c;
    const fs::path direct_dir = dir_ / "direct_ref";
    fs::create_directories(direct_dir);
    auto direct_seg = builder
                          ->build(direct_vs, direct_ms,
                                  SegmentBuildOptions{cfg, 99U, 1U, direct_dir}, exec, direct_c)
                          .value();

    auto merged_read = res.replacement->read().value();
    auto direct_read = direct_seg->read().value();
    ASSERT_EQ(merged_read->vectors().size(), direct_read->vectors().size());
    for (std::uint64_t r = 0; r < merged_read->vectors().size(); ++r) {
        const auto row = static_cast<RowId>(r);
        EXPECT_EQ(merged_read->vectors().id(row).value(), direct_read->vectors().id(row).value());
        EXPECT_EQ(std::vector<std::uint8_t>(merged_read->vectors().at(row).value().begin(),
                                            merged_read->vectors().at(row).value().end()),
                  std::vector<std::uint8_t>(direct_read->vectors().at(row).value().begin(),
                                            direct_read->vectors().at(row).value().end()));
        auto m1 = merged_read->metadata().at(row).value();
        auto m2 = direct_read->metadata().at(row).value();
        EXPECT_EQ(std::vector<std::byte>(m1.begin(), m1.end()),
                  std::vector<std::byte>(m2.begin(), m2.end()));
    }

    // Releasing old snapshot pins removes obsolete input directories seg_1 and seg_2.
    spec.inputs.clear();
    seg1.reset();
    seg2.reset();
    EXPECT_FALSE(fs::exists(coord->segment_path(1U)));
    EXPECT_FALSE(fs::exists(coord->segment_path(2U)));
}

TEST_F(MergeTest, BuilderFailureCleansStagingWithoutMutatingManifest) {
    const Config cfg = make_cfg(8U);
    PersistenceCoordinatorOptions coord_opts;
    coord_opts.index_dir = dir_;
    coord_opts.config = cfg;
    coord_opts.require_on_disk_segments = false;
    auto coord = PersistenceCoordinator::create(std::move(coord_opts)).value();
    auto builder = std::make_shared<OnDiskSegmentBuilder>();
    test::ManualExecutor fg(true);
    test::ManualExecutor bg(true);

    auto seg1 = std::make_shared<test::FakeImmutableSegment>(
        1U, 8U, 32U, std::vector<test::StoredRow>{make_row(1, {8, 9}, "x")});
    ASSERT_TRUE(coord->commit_seal(SealCommit{1U, seg1, 1U, 1U, nullptr}, "segments/seg_1").ok());

    PersistentMergeBackendOptions backend_opts;
    backend_opts.config = cfg;
    backend_opts.builder = builder;
    backend_opts.foreground_pool = &fg;
    backend_opts.background_pool = &bg;
    backend_opts.coordinator = coord;
    backend_opts.require_on_disk_segments = false;
    auto backend = PersistentMergeBackend::create(std::move(backend_opts)).value();
    builder->fail_next();

    MergeTaskSpec spec;
    spec.job_id = 1;
    spec.output_id = 2;
    spec.output_level = 1;
    spec.inputs = {{seg1, 1U, 0U}};
    const MergeTaskResult res = backend->execute(spec);
    EXPECT_EQ(res.state, MergeOutcomeState::failed_before_commit);
    EXPECT_EQ(coord->manifest_snapshot().segments.size(), 1U);
    EXPECT_TRUE(fs::is_empty(dir_ / "staging"));
}

TEST_F(MergeTest, ProductionBackendRejectsVirtualBuilderAndPreservesReplacementOnPostCommitFail) {
    const Config cfg = make_cfg(8U);
    PersistenceCoordinatorOptions coord_opts;
    coord_opts.index_dir = dir_;
    coord_opts.config = cfg;
    auto coord = PersistenceCoordinator::create(std::move(coord_opts)).value();
    test::ManualExecutor fg(true);
    test::ManualExecutor bg(true);

    // 1. Virtual FakeSegmentBuilder does not write on-disk files -> rejected before commit.
    auto virtual_builder = std::make_shared<test::FakeSegmentBuilder>();
    PersistentMergeBackendOptions vopts;
    vopts.config = cfg;
    vopts.builder = virtual_builder;
    vopts.foreground_pool = &fg;
    vopts.background_pool = &bg;
    vopts.coordinator = coord;
    auto vbackend = PersistentMergeBackend::create(std::move(vopts)).value();

    auto seg_in = std::make_shared<test::FakeImmutableSegment>(
        1U, 8U, 32U, std::vector<test::StoredRow>{make_row(1, {8, 5}, "a")});
    MergeTaskSpec vspec;
    vspec.job_id = 1;
    vspec.output_id = 2;
    vspec.output_level = 1;
    vspec.inputs = {{seg_in, 1U, 0U}};
    const MergeTaskResult vres = vbackend->execute(vspec);
    EXPECT_EQ(vres.state, MergeOutcomeState::failed_before_commit);
    EXPECT_EQ(vres.status.code(), StatusCode::failed_precondition);
    EXPECT_TRUE(fs::is_empty(dir_ / "staging"));

    // 2. Post-replace fault without "after_replace" text preserves committed replacement segment.
    auto disk_builder = std::make_shared<OnDiskSegmentBuilder>();
    ExecutionContext exec{fg, bg};
    BuildCounters bc;
    const fs::path seg1_dir = coord->segment_path(1U);
    fs::create_directories(seg1_dir);
    auto rows1 = std::make_shared<std::vector<test::StoredRow>>(
        std::vector<test::StoredRow>{make_row(10, {8, 7}, "ok")});
    test::FakeVectorStore vs1(8U, 32U, rows1);
    test::FakeMetadataStore ms1(rows1);
    auto built1 =
        disk_builder->build(vs1, ms1, SegmentBuildOptions{cfg, 1U, 0U, seg1_dir}, exec, bc).value();
    auto tracked1 = coord->track_segment_lifetime(std::move(built1), seg1_dir);
    ASSERT_TRUE(
        coord->commit_seal(SealCommit{1U, tracked1, 1U, 1U, nullptr}, "segments/seg_1").ok());

    PersistentMergeBackendOptions dopts;
    dopts.config = cfg;
    dopts.builder = disk_builder;
    dopts.foreground_pool = &fg;
    dopts.background_pool = &bg;
    dopts.coordinator = coord;
    auto dbackend = PersistentMergeBackend::create(std::move(dopts)).value();

    coord->set_fault_hook([](std::string_view stage) -> Status {
        if (stage == "after_replace") {
            return {StatusCode::io_error, "custom fsync error message"};
        }
        return {};
    });

    MergeTaskSpec dspec;
    dspec.job_id = 2;
    dspec.output_id = 2;
    dspec.output_level = 1;
    dspec.inputs = {{tracked1, 1U, 0U}};
    const MergeTaskResult dres = dbackend->execute(dspec);
    EXPECT_EQ(dres.state, MergeOutcomeState::failed_after_commit);
    EXPECT_TRUE(fs::exists(coord->segment_path(2U) / "manifest.json"));
    EXPECT_TRUE(coord->is_poisoned());
}

TEST_F(MergeTest, CompositeVectorStoreReusesAndBoundsNonContiguousScratchMemory) {
    constexpr std::uint32_t dim = 8;
    constexpr std::uint32_t stride = 32;
    std::vector<test::StoredRow> rows1;
    std::vector<test::StoredRow> rows2;
    for (VecId id = 1; id <= 20; ++id) {
        rows1.push_back(make_row(id, {dim, static_cast<std::uint8_t>(id)}));
        rows2.push_back(make_row(100U + id, {dim, static_cast<std::uint8_t>(id)}));
    }
    auto guards = std::make_shared<std::vector<std::unique_ptr<SegmentRead>>>();
    auto seg1 = std::make_shared<test::FakeImmutableSegment>(1U, dim, stride, std::move(rows1));
    auto seg2 = std::make_shared<test::FakeImmutableSegment>(2U, dim, stride, std::move(rows2));
    guards->push_back(seg1->read().value());
    guards->push_back(seg2->read().value());

    // Alternate rows from seg1 and seg2 so every 2-row block is non-contiguous.
    auto refs = std::make_shared<std::vector<SurvivingRowRef>>();
    for (RowId r = 0; r < 20; ++r) {
        refs->push_back(SurvivingRowRef{0U, r, r + 1U});
        refs->push_back(SurvivingRowRef{1U, r, 101U + r});
    }

    // 1. Tiny budget (128 B = exact fit for one 2-row block: 2 * 32 + 64 alignment):
    //    Retaining block(0, 2) while requesting block(2, 2) must keep the first view valid
    //    and safely refuse the second with resource_exhausted (no eviction / no UAF).
    {
        constexpr std::size_t kTinyBudget = 128U;
        CompositeVectorStore tiny_store({dim, stride}, guards, refs, kTinyBudget);
        auto b1 = tiny_store.block(0U, 2U);
        ASSERT_TRUE(b1.ok()) << b1.status().message();
        const std::vector<std::uint8_t> b1_expected(b1.value().data.begin(), b1.value().data.end());
        EXPECT_EQ(b1_expected[0], 1U);
        EXPECT_EQ(b1_expected[stride], 1U);

        auto b2 = tiny_store.block(2U, 2U);
        EXPECT_FALSE(b2.ok());
        EXPECT_EQ(b2.status().code(), StatusCode::resource_exhausted);
        EXPECT_LE(tiny_store.cached_scratch_bytes(), kTinyBudget);
        EXPECT_EQ(std::vector<std::uint8_t>(b1.value().data.begin(), b1.value().data.end()),
                  b1_expected);
    }

    // 2. Contiguous zero-copy blocks bypass the scratch pool even with zero budget.
    {
        auto contig_refs = std::make_shared<std::vector<SurvivingRowRef>>();
        for (RowId r = 0; r < 6; ++r) {
            contig_refs->push_back(SurvivingRowRef{0U, r, r + 1U});
        }
        CompositeVectorStore zero_budget({dim, stride}, guards, contig_refs, 0U);
        auto cblk = zero_budget.block(0U, 4U);
        ASSERT_TRUE(cblk.ok()) << cblk.status().message();
        EXPECT_EQ(cblk.value().data[0], 1U);
        EXPECT_EQ(cblk.value().data[std::size_t{3} * stride], 4U);
        EXPECT_EQ(zero_budget.cached_block_count(), 0U);
    }

    // 3. Medium budget (512 B): exact-key reuse, retained views across distinct requests,
    //    clean resource_exhausted once budget fills, and concurrent read safety.
    constexpr std::size_t kScratchBudget = 512U;
    CompositeVectorStore store({dim, stride}, guards, refs, kScratchBudget);

    // Repeated lookups of the exact same (first, count) must hit cache (1 block allocated).
    VectorBlock first_block{};
    std::vector<std::uint8_t> first_expected;
    for (int i = 0; i < 20; ++i) {
        auto blk = store.block(0U, 2U);
        ASSERT_TRUE(blk.ok());
        EXPECT_EQ(blk.value().rows, 2U);
        if (i == 0) {
            first_block = blk.value();
            first_expected.assign(first_block.data.begin(), first_block.data.end());
        } else {
            EXPECT_EQ(blk.value().data.data(), first_block.data.data());
        }
    }
    EXPECT_EQ(store.cached_block_count(), 1U);

    // Retain every successful block view while streaming distinct non-contiguous blocks.
    struct RetainedBlock {
        VectorBlock view;
        std::vector<std::uint8_t> expected;
    };
    std::vector<RetainedBlock> retained;
    bool saw_refusal = false;
    for (RowId start = 0; start + 4U <= store.size(); start += 2U) {
        auto blk = store.block(start, 4U);
        if (blk.ok()) {
            EXPECT_EQ(reinterpret_cast<std::uintptr_t>(blk.value().data.data()) % block_alignment,
                      0U);
            EXPECT_LE(store.cached_scratch_bytes(), kScratchBudget);
            retained.push_back(RetainedBlock{
                blk.value(),
                std::vector<std::uint8_t>(blk.value().data.begin(), blk.value().data.end()),
            });
        } else {
            EXPECT_EQ(blk.status().code(), StatusCode::resource_exhausted);
            saw_refusal = true;
        }
    }
    EXPECT_TRUE(saw_refusal);
    EXPECT_EQ(std::vector<std::uint8_t>(first_block.data.begin(), first_block.data.end()),
              first_expected);
    for (const auto& r : retained) {
        EXPECT_EQ(std::vector<std::uint8_t>(r.view.data.begin(), r.view.data.end()), r.expected);
    }

    // Concurrent requests across threads must stay within budget and keep views intact.
    CompositeVectorStore conc_store({dim, stride}, guards, refs, kScratchBudget);
    std::vector<std::thread> readers;
    readers.reserve(4U);
    std::atomic<bool> conc_ok{true};
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&, t]() {
            std::vector<RetainedBlock> local;
            for (RowId start = static_cast<RowId>((t * 2) % 10); start + 2U <= conc_store.size();
                 start += 2U) {
                auto blk = conc_store.block(start, 2U);
                if (!blk.ok()) {
                    if (blk.status().code() != StatusCode::resource_exhausted) {
                        conc_ok.store(false, std::memory_order_relaxed);
                    }
                    continue;
                }
                local.push_back(RetainedBlock{
                    blk.value(),
                    std::vector<std::uint8_t>(blk.value().data.begin(), blk.value().data.end()),
                });
            }
            for (const auto& r : local) {
                if (std::vector<std::uint8_t>(r.view.data.begin(), r.view.data.end()) !=
                    r.expected) {
                    conc_ok.store(false, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& th : readers) {
        th.join();
    }
    EXPECT_TRUE(conc_ok.load());
    EXPECT_LE(conc_store.cached_scratch_bytes(), kScratchBudget);
}

} // namespace
} // namespace vdb::lsm
