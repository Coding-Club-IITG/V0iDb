#include "support/lsm_test_doubles.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vdb::lsm::test {
namespace {

std::vector<std::byte> to_bytes(const std::string& text) {
    std::vector<std::byte> out;
    out.reserve(text.size());
    for (const char ch : text) {
        out.push_back(static_cast<std::byte>(static_cast<unsigned char>(ch)));
    }
    return out;
}

TEST(LsmTestDoublesTest, FakeSegmentBuilderConcatenatesWithoutClustering) {
    constexpr std::uint32_t dim = 5;
    constexpr std::uint32_t stride = compute_padded_stride(dim);
    ASSERT_EQ(stride, 32U);

    auto input_rows = std::make_shared<std::vector<StoredRow>>();
    for (std::uint64_t i = 0; i < 4; ++i) {
        StoredRow row;
        row.id = 100U + i * 7U;
        row.vec.assign(stride, 0xFFU); // Deliberately dirty padding to test tail zeroing.
        for (std::uint32_t d = 0; d < dim; ++d) {
            row.vec[d] = static_cast<std::uint8_t>((i + 1U) * 10U + d);
        }
        if (i % 2U == 0U) {
            row.meta = to_bytes("meta-" + std::to_string(row.id));
        }
        input_rows->push_back(std::move(row));
    }

    FakeVectorStore vec_store(dim, stride, input_rows);
    FakeMetadataStore meta_store(input_rows);
    EXPECT_EQ(meta_store.encoding(), MetadataEncoding::dense);

    FakeSegmentBuilder builder;
    ManualExecutor fg(true);
    ManualExecutor bg(true);
    ExecutionContext exec{fg, bg};
    BuildCounters counters;

    SegmentBuildOptions opts;
    opts.config.dimension = dim;
    opts.id = 77;
    opts.level = 2;
    opts.directory = "staging/seg_77";

    auto built_or = builder.build(vec_store, meta_store, opts, exec, counters);
    ASSERT_TRUE(built_or.ok()) << built_or.status().message();
    EXPECT_EQ(counters.assign.vectors_scanned, 4U);
    EXPECT_EQ(builder.total_rows_built(), 4U);
    EXPECT_EQ(builder.build_calls(), 1U);
    ASSERT_EQ(builder.recorded_builds().size(), 1U);
    EXPECT_EQ(builder.recorded_builds()[0].segment_id, 77U);
    EXPECT_EQ(builder.recorded_builds()[0].level, 2U);
    EXPECT_EQ(builder.recorded_builds()[0].directory, std::filesystem::path("staging/seg_77"));

    const auto& seg = built_or.value();
    EXPECT_EQ(seg->id(), 77U);
    auto read_or = seg->read();
    ASSERT_TRUE(read_or.ok());
    const auto& guard = read_or.value();
    ASSERT_EQ(guard->vectors().size(), 4U);
    EXPECT_EQ(guard->vectors().dimension(), dim);
    EXPECT_EQ(guard->vectors().stride(), stride);

    for (std::uint32_t r = 0; r < 4U; ++r) {
        const auto id_or = guard->vectors().id(r);
        ASSERT_TRUE(id_or.ok());
        EXPECT_EQ(id_or.value(), (*input_rows)[r].id);

        const auto view_or = guard->vectors().at(r);
        ASSERT_TRUE(view_or.ok());
        ASSERT_EQ(view_or.value().size(), stride);
        for (std::uint32_t d = 0; d < dim; ++d) {
            EXPECT_EQ(view_or.value()[d], (*input_rows)[r].vec[d]);
        }
        for (std::uint32_t d = dim; d < stride; ++d) {
            EXPECT_EQ(view_or.value()[d], 0U);
        }

        const auto meta_or = guard->metadata().at(r);
        ASSERT_TRUE(meta_or.ok());
        EXPECT_EQ(meta_or.value().size(), (*input_rows)[r].meta.size());
    }
}

TEST(LsmTestDoublesTest, FakeSegmentBuilderRejectsEmptyAndInjectedFailures) {
    auto empty_rows = std::make_shared<std::vector<StoredRow>>();
    FakeVectorStore vec_store(4, 32, empty_rows);
    FakeMetadataStore meta_store(empty_rows);
    EXPECT_EQ(meta_store.encoding(), MetadataEncoding::none);

    FakeSegmentBuilder builder;
    ManualExecutor fg(true);
    ManualExecutor bg(true);
    ExecutionContext exec{fg, bg};
    BuildCounters counters;
    SegmentBuildOptions opts;
    opts.config.dimension = 4;
    opts.id = 1;

    const auto empty_res = builder.build(vec_store, meta_store, opts, exec, counters);
    ASSERT_FALSE(empty_res.ok());
    EXPECT_EQ(empty_res.status().code(), StatusCode::invalid_argument);

    builder.fail_next_build(Status{StatusCode::io_error, "disk full"});
    const auto err_res = builder.build(vec_store, meta_store, opts, exec, counters);
    ASSERT_FALSE(err_res.ok());
    EXPECT_EQ(err_res.status().code(), StatusCode::io_error);
}

TEST(LsmTestDoublesTest, FakeWalRecordsReplaysTruncatesAndInjectsCorruption) {
    FakeWal wal;
    const std::vector<std::uint8_t> vec = {1, 2, 3, 4};
    const auto meta = to_bytes("payload");

    WalRecordView ins;
    ins.sequence = 999; // Ignored by WAL contract.
    ins.operation = WalOperation::insert;
    ins.id = 10;
    ins.vector = vec;
    ins.metadata = meta;
    const auto lsn1 = wal.append(ins);
    ASSERT_TRUE(lsn1.ok());
    EXPECT_EQ(lsn1.value(), 1U);

    // Remove record with non-empty vector/metadata must be rejected.
    WalRecordView bad_rem;
    bad_rem.operation = WalOperation::remove;
    bad_rem.id = 10;
    bad_rem.vector = vec;
    EXPECT_EQ(wal.append(bad_rem).status().code(), StatusCode::invalid_argument);

    WalRecordView rem;
    rem.operation = WalOperation::remove;
    rem.id = 10;
    const auto lsn2 = wal.append(rem);
    ASSERT_TRUE(lsn2.ok());
    EXPECT_EQ(lsn2.value(), 2U);

    ASSERT_TRUE(wal.flush(lsn2.value()).ok());
    EXPECT_EQ(wal.flushed_through(), 2U);

    // Truncate LSN 1, append LSN 3 -> LSNs remain monotonic across truncation.
    ASSERT_TRUE(wal.truncate(1U).ok());
    EXPECT_EQ(wal.truncated_through(), 1U);
    ins.id = 11;
    const auto lsn3 = wal.append(ins);
    ASSERT_TRUE(lsn3.ok());
    EXPECT_EQ(lsn3.value(), 3U);

    // Replay after LSN 1 yields LSN 2 and LSN 3, then clean EOF.
    auto replay_or = wal.replay(1U);
    ASSERT_TRUE(replay_or.ok());
    auto r1 = replay_or.value()->next();
    ASSERT_TRUE(r1.ok());
    const auto& opt1 = r1.value();
    if (!opt1.has_value()) {
        FAIL() << "expected first replayed WAL record";
    }
    EXPECT_EQ(opt1->sequence, 2U);
    EXPECT_EQ(opt1->operation, WalOperation::remove);

    auto r2 = replay_or.value()->next();
    ASSERT_TRUE(r2.ok());
    const auto& opt2 = r2.value();
    if (!opt2.has_value()) {
        FAIL() << "expected second replayed WAL record";
    }
    EXPECT_EQ(opt2->sequence, 3U);
    EXPECT_EQ(opt2->id, 11U);

    auto eof = replay_or.value()->next();
    ASSERT_TRUE(eof.ok());
    EXPECT_FALSE(eof.value().has_value());

    // Inject corruption at second record of replay.
    wal.inject_replay_corruption_at(1U);
    auto corrupt_replay_or = wal.replay(0U);
    ASSERT_TRUE(corrupt_replay_or.ok());
    ASSERT_TRUE(corrupt_replay_or.value()->next().ok());
    const auto bad = corrupt_replay_or.value()->next();
    ASSERT_FALSE(bad.ok());
    EXPECT_EQ(bad.status().code(), StatusCode::corrupt_data);
}

TEST(LsmTestDoublesTest, ManualExecutorSupportsOutOfOrderAndLowestChunkError) {
    ManualExecutor exec(false);
    std::vector<int> order;
    auto f1 = exec.submit([&]() -> Status {
        order.push_back(1);
        return {};
    });
    auto f2 = exec.submit([&]() -> Status {
        order.push_back(2);
        return {};
    });
    auto f3 = exec.submit([&]() -> Status {
        order.push_back(3);
        return {};
    });
    ASSERT_TRUE(f1.ok() && f2.ok() && f3.ok());
    EXPECT_EQ(exec.queued(), 3U);
    EXPECT_TRUE(exec.run_at(1U));
    EXPECT_TRUE(exec.run_last());
    EXPECT_TRUE(exec.run_next());
    EXPECT_FALSE(exec.run_next());
    EXPECT_EQ(order, (std::vector<int>{2, 3, 1}));

    // parallel_for runs all chunks and reports lowest-index failure.
    std::vector<std::size_t> visited;
    const Status st = exec.parallel_for(
        6U, 2U, [&](std::size_t begin, std::size_t end, std::size_t chunk_index) -> Status {
            (void)begin;
            (void)end;
            visited.push_back(chunk_index);
            if (chunk_index == 1U) {
                return {StatusCode::io_error, "chunk 1"};
            }
            if (chunk_index == 2U) {
                return {StatusCode::corrupt_data, "chunk 2"};
            }
            return {};
        });
    EXPECT_EQ(visited, (std::vector<std::size_t>{0U, 1U, 2U}));
    EXPECT_EQ(st.code(), StatusCode::io_error);
}

TEST(LsmTestDoublesTest, BuilderMergeBackendRunsEndToEndWithCoreLsmIndex) {
    Config cfg;
    cfg.dimension = 4;
    cfg.seal_threshold = 2;
    cfg.durability = Durability::sync_on_write;
    cfg.backpressure = Backpressure::reject_inserts;
    cfg.merge_factor = 2;
    cfg.max_pending_merges = 2;

    auto wal = std::make_shared<FakeWal>();
    ManualExecutor fg(true);
    ManualExecutor bg(true);
    auto builder = std::make_shared<FakeSegmentBuilder>();
    auto backend = std::make_shared<BuilderMergeBackend>(cfg, builder, fg, bg);

    CoreLsmDependencies deps;
    deps.config = cfg;
    deps.active_factory = [&](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
        return std::shared_ptr<MutableSegment>(
            std::make_shared<FakeMutableSegment>(id, cfg.dimension));
    };
    deps.wal = wal;
    deps.background_pool = &bg;
    deps.merge_backend = backend;

    auto index_or = CoreLsmIndex::create(std::move(deps));
    ASSERT_TRUE(index_or.ok()) << index_or.status().message();
    auto& index = *index_or.value();

    for (VecId id = 1; id <= 4; ++id) {
        const std::vector<std::uint8_t> vec = {
            static_cast<std::uint8_t>(id), static_cast<std::uint8_t>(id + 1U),
            static_cast<std::uint8_t>(id + 2U), static_cast<std::uint8_t>(id + 3U)};
        const auto meta = to_bytes("v" + std::to_string(id));
        ASSERT_TRUE(index.insert(vec, id, meta).ok());
        if (id == 2U) {
            ASSERT_TRUE(index.remove(1U).ok());
        }
    }

    EXPECT_EQ(builder->build_calls(), 1U);
    EXPECT_EQ(backend->completed_builds(), 1U);
    EXPECT_EQ(backend->total_vectors_written(), 3U); // ID 1 reclaimed during merge.

    auto snap_or = index.snapshot();
    ASSERT_TRUE(snap_or.ok());
    EXPECT_FALSE(snap_or.value().tombstones->contains(1U));
    ASSERT_TRUE(index.metadata_copy(2U).ok());
    EXPECT_EQ(index.metadata_copy(1U).status().code(), StatusCode::not_found);
    ASSERT_TRUE(index.shutdown(true).ok());
}

} // namespace
} // namespace vdb::lsm::test
