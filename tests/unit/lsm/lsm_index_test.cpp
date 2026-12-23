#include "lsm_index.hpp"
#include "support/fake_lsm_doubles.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace vdb::lsm {
namespace {

using test::FakeMergeBackend;
using test::FakeMutableSegment;
using test::FakeWal;
using test::ManualExecutor;

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
Config make_config(std::uint32_t dim = 4, std::uint64_t seal_threshold = 3,
                   Durability durability = Durability::sync_on_write,
                   Backpressure backpressure = Backpressure::reject_inserts,
                   std::uint32_t merge_factor = 2, std::uint32_t max_pending = 1) {
    Config cfg;
    cfg.dimension = dim;
    cfg.seal_threshold = seal_threshold;
    cfg.durability = durability;
    cfg.backpressure = backpressure;
    cfg.merge_factor = merge_factor;
    cfg.max_pending_merges = max_pending;
    cfg.foreground_threads = 1;
    cfg.background_threads = 1;
    return cfg;
}

std::vector<std::uint8_t> make_vec(std::uint32_t dim, std::uint8_t value) {
    return std::vector<std::uint8_t>(dim, value);
}

std::vector<std::byte> make_meta(const std::string& text) {
    std::vector<std::byte> out;
    out.reserve(text.size());
    for (const char ch : text) {
        out.push_back(static_cast<std::byte>(ch));
    }
    return out;
}

std::uint64_t count_live_vectors(const LsmSnapshot& snap) {
    std::uint64_t total = 0;
    for (const auto& unit : snap.units) {
        total += unit.live_vectors;
    }
    return total;
}

std::vector<VecId> collect_live_ids(const LsmSnapshot& snap) {
    std::vector<VecId> ids;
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
                ids.push_back(id_or.value());
            }
        }
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

struct Harness {
    std::shared_ptr<FakeWal> wal = std::make_shared<FakeWal>();
    std::shared_ptr<ManualExecutor> executor;
    std::shared_ptr<FakeMergeBackend> backend;
    std::vector<std::shared_ptr<FakeMutableSegment>> created_mutables;
    std::unique_ptr<CoreLsmIndex> index;

    static Harness create(const Config& cfg, bool inline_mode = false,
                          SealPersistence seal_persistence = {}) {
        Harness h;
        h.executor = std::make_shared<ManualExecutor>(inline_mode);
        h.backend = std::make_shared<FakeMergeBackend>(cfg.dimension);
        CoreLsmDependencies deps;
        deps.config = cfg;
        deps.active_factory =
            [&h, dim = cfg.dimension](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
            auto seg = std::make_shared<FakeMutableSegment>(id, dim);
            h.created_mutables.push_back(seg);
            return std::shared_ptr<MutableSegment>(seg);
        };
        deps.wal = h.wal;
        deps.background_pool = h.executor.get();
        deps.merge_backend = h.backend;
        deps.seal_persistence = std::move(seal_persistence);

        auto idx_or = CoreLsmIndex::create(std::move(deps));
        EXPECT_TRUE(idx_or.ok()) << idx_or.status().message();
        h.index = std::move(idx_or).value();
        return h;
    }
};

TEST(LsmIndexValidationTest, RejectsMissingDependenciesAndBadConfig) {
    auto wal = std::make_shared<FakeWal>();
    ManualExecutor exec;
    auto backend = std::make_shared<FakeMergeBackend>(4);
    auto factory = [](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
        return std::shared_ptr<MutableSegment>(std::make_shared<FakeMutableSegment>(id, 4));
    };

    EXPECT_EQ(CoreLsmIndex::create({Config{}, factory, wal, &exec, backend, {}}).status().code(),
              StatusCode::invalid_argument);
    EXPECT_EQ(CoreLsmIndex::create({make_config(), {}, wal, &exec, backend, {}}).status().code(),
              StatusCode::invalid_argument);
    EXPECT_EQ(
        CoreLsmIndex::create({make_config(), factory, nullptr, &exec, backend, {}}).status().code(),
        StatusCode::invalid_argument);
    EXPECT_EQ(
        CoreLsmIndex::create({make_config(), factory, wal, nullptr, backend, {}}).status().code(),
        StatusCode::invalid_argument);
    EXPECT_EQ(
        CoreLsmIndex::create({make_config(), factory, wal, &exec, nullptr, {}}).status().code(),
        StatusCode::invalid_argument);
}

TEST(LsmIndexValidationTest, RejectsInvalidInsertAndBatchInputsWithoutMutation) {
    Config cfg = make_config(4, 3);
    cfg.metadata_size_cap = 2;
    auto h = Harness::create(cfg);

    EXPECT_EQ(h.index->insert(make_vec(3, 1), 1).code(), StatusCode::invalid_argument);
    const auto big_meta = make_meta("abc");
    EXPECT_EQ(h.index->insert(make_vec(4, 1), 1, big_meta).code(), StatusCode::invalid_argument);

    // Empty batch rules.
    EXPECT_TRUE(h.index->insert_batch({}, {}, {}).ok());
    EXPECT_EQ(h.index->insert_batch(make_vec(4, 1), {}, {}).code(), StatusCode::invalid_argument);
    const Blob empty_blob{};
    EXPECT_EQ(h.index->insert_batch({}, {}, std::span<const Blob>{&empty_blob, 1}).code(),
              StatusCode::invalid_argument);

    // Shape mismatch, duplicate ID in batch, oversized metadata in batch.
    const std::vector<std::uint8_t> two_vecs(8, 7);
    const std::vector<VecId> dup_ids{10, 10};
    EXPECT_EQ(h.index->insert_batch(two_vecs, dup_ids).code(), StatusCode::invalid_argument);
    EXPECT_EQ(h.index->insert_batch(make_vec(4, 1), dup_ids).code(), StatusCode::invalid_argument);
    const std::vector<VecId> ok_ids{10, 11};
    const std::vector<Blob> bad_metas{make_meta("ok"), make_meta("toolong")};
    EXPECT_EQ(h.index->insert_batch(two_vecs, ok_ids, bad_metas).code(),
              StatusCode::invalid_argument);

    // Confirm zero mutation occurred.
    auto snap_or = h.index->snapshot();
    ASSERT_TRUE(snap_or.ok());
    EXPECT_EQ(count_live_vectors(snap_or.value()), 0U);
    EXPECT_EQ(h.wal->append_count(), 0U);
}

TEST(LsmIndexLifecycleTest, ThresholdBoundaryAndBatchAcrossMultipleSeals) {
    auto h = Harness::create(
        make_config(4, 3, Durability::sync_on_write, Backpressure::reject_inserts, 2, 2));

    // Insert 2 vectors (< threshold 3): active only, no seal.
    ASSERT_TRUE(h.index->insert(make_vec(4, 1), 1, make_meta("m1")).ok());
    ASSERT_TRUE(h.index->insert(make_vec(4, 2), 2).ok());
    EXPECT_EQ(h.created_mutables.size(), 1U);
    EXPECT_EQ(h.created_mutables[0]->finalize_count(), 0U);
    EXPECT_EQ(h.wal->flushed_through(), 2U);
    EXPECT_EQ(h.wal->truncate_count(), 0U);

    // Insert 3rd vector hits threshold -> seals L0 and creates fresh active segment.
    ASSERT_TRUE(h.index->insert(make_vec(4, 3), 3).ok());
    EXPECT_EQ(h.created_mutables.size(), 2U);
    EXPECT_EQ(h.created_mutables[0]->finalize_count(), 1U);
    // Without SealPersistence, WAL must NOT be truncated.
    EXPECT_EQ(h.wal->truncate_count(), 0U);

    // Batch of 7 vectors crosses two more seals (total 10 = 3 seals + 1 active).
    std::vector<std::uint8_t> batch_vecs;
    std::vector<VecId> batch_ids;
    for (VecId id = 4; id <= 10; ++id) {
        batch_vecs.insert(batch_vecs.end(), 4, static_cast<std::uint8_t>(id));
        batch_ids.push_back(id);
    }
    ASSERT_TRUE(h.index->insert_batch(batch_vecs, batch_ids).ok());
    EXPECT_EQ(h.created_mutables.size(), 4U);
    EXPECT_EQ(h.executor->queued(), 1U);
    EXPECT_EQ(h.index->pending_merge_count(), 1U);

    // While merge is pending, all 10 IDs remain searchable across live units.
    auto before_snap_or = h.index->snapshot();
    ASSERT_TRUE(before_snap_or.ok());
    const LsmSnapshot& before_snap = before_snap_or.value();
    EXPECT_EQ(collect_live_ids(before_snap), (std::vector<VecId>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}));
    EXPECT_EQ(before_snap.units.size(), 4U); // 3 sealed L0 + 1 active.

    // Run queued merge; verify old snapshot remains intact while new snapshot replaces inputs.
    EXPECT_EQ(h.executor->run_all(), 1U);
    EXPECT_EQ(h.index->pending_merge_count(), 0U);

    auto after_snap_or = h.index->snapshot();
    ASSERT_TRUE(after_snap_or.ok());
    const LsmSnapshot& after_snap = after_snap_or.value();
    EXPECT_EQ(after_snap.units.size(), 3U); // 1 L1 + 1 L0 + 1 active (no double visibility).
    EXPECT_EQ(collect_live_ids(after_snap), (std::vector<VecId>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}));
    EXPECT_EQ(collect_live_ids(before_snap), (std::vector<VecId>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}));

    // Metadata survives finalize + merge.
    auto meta1 = h.index->metadata_copy(1);
    ASSERT_TRUE(meta1.ok());
    EXPECT_EQ(meta1.value(), make_meta("m1"));
    auto meta2 = h.index->metadata_copy(2);
    ASSERT_TRUE(meta2.ok());
    EXPECT_TRUE(meta2.value().empty());
}

TEST(LsmIndexDurabilityTest, SealPersistenceControlsTruncationAndExplicitFlush) {
    bool persist_called = false;
    bool fail_persist = false;
    Lsn persisted_lsn = 0;

    auto h = Harness::create(make_config(4, 2, Durability::explicit_flush), false,
                             [&](const SealCommit& commit) -> Status {
                                 persist_called = true;
                                 persisted_lsn = commit.sealed_through_lsn;
                                 if (fail_persist) {
                                     return {StatusCode::io_error, "manifest write failed"};
                                 }
                                 return {};
                             });

    ASSERT_TRUE(h.index->insert(make_vec(4, 1), 1).ok());
    // explicit_flush must not flush on insert.
    EXPECT_EQ(h.wal->flush_count(), 0U);
    ASSERT_TRUE(h.index->flush().ok());
    EXPECT_EQ(h.wal->flushed_through(), 1U);

    // Second insert seals: flushes WAL through 2, persists seal, then truncates through 2.
    ASSERT_TRUE(h.index->insert(make_vec(4, 2), 2).ok());
    EXPECT_TRUE(persist_called);
    EXPECT_EQ(persisted_lsn, 2U);
    EXPECT_EQ(h.wal->flushed_through(), 2U);
    EXPECT_EQ(h.wal->truncated_through(), 2U);

    // Next seal fails persistence -> poisons index without truncating WAL.
    fail_persist = true;
    ASSERT_TRUE(h.index->insert(make_vec(4, 3), 3).ok());
    const Status st = h.index->insert(make_vec(4, 4), 4);
    EXPECT_EQ(st.code(), StatusCode::io_error);
    EXPECT_TRUE(h.index->is_poisoned());
    EXPECT_EQ(h.wal->truncated_through(), 2U);
    EXPECT_EQ(h.index->insert(make_vec(4, 5), 5).code(), StatusCode::io_error);

    // Acknowledged vectors remain readable in snapshot even when poisoned.
    auto snap_or = h.index->snapshot();
    ASSERT_TRUE(snap_or.ok());
    EXPECT_EQ(collect_live_ids(snap_or.value()), (std::vector<VecId>{1, 2, 3, 4}));
}

TEST(LsmIndexDurabilityTest, DistinguishesWalAppendFailureFromPostAppendFailure) {
    auto h = Harness::create(make_config(4, 5, Durability::sync_on_write));

    // Append failure leaves index healthy (unpoisoned).
    h.wal->fail_next_append();
    EXPECT_EQ(h.index->insert(make_vec(4, 1), 1).code(), StatusCode::io_error);
    EXPECT_FALSE(h.index->is_poisoned());
    ASSERT_TRUE(h.index->insert(make_vec(4, 1), 1).ok());

    // Flush failure after successful append poisons index.
    h.wal->fail_next_flush();
    EXPECT_EQ(h.index->insert(make_vec(4, 2), 2).code(), StatusCode::io_error);
    EXPECT_TRUE(h.index->is_poisoned());
    EXPECT_EQ(h.index->insert(make_vec(4, 3), 3).code(), StatusCode::io_error);

    // Mutable insert failure after successful append also poisons index.
    auto h2 = Harness::create(make_config(4, 5, Durability::sync_on_write));
    h2.created_mutables[0]->set_fail_insert(true);
    EXPECT_EQ(h2.index->insert(make_vec(4, 1), 1).code(), StatusCode::io_error);
    EXPECT_TRUE(h2.index->is_poisoned());
}

TEST(LsmIndexDeleteTest, DuplicateTombstonedRejectedUntilPhysicalReclamation) {
    auto h = Harness::create(make_config(4, 2));

    EXPECT_EQ(h.index->remove(999).code(), StatusCode::not_found);
    ASSERT_TRUE(h.index->insert(make_vec(4, 1), 1, make_meta("a")).ok());
    ASSERT_TRUE(h.index->insert(make_vec(4, 2), 2).ok()); // Seal 1.
    ASSERT_TRUE(h.index->remove(1).ok());
    const std::size_t appends_after_del = h.wal->append_count();
    ASSERT_TRUE(h.index->remove(1).ok()); // Repeated delete is idempotent.
    EXPECT_EQ(h.wal->append_count(), appends_after_del);

    EXPECT_EQ(h.index->metadata_copy(1).status().code(), StatusCode::not_found);
    EXPECT_EQ(h.index->insert(make_vec(4, 9), 1).code(), StatusCode::already_exists);

    // Trigger merge by sealing second segment.
    ASSERT_TRUE(h.index->insert(make_vec(4, 3), 3).ok());
    ASSERT_TRUE(h.index->insert(make_vec(4, 4), 4).ok()); // Seal 2 -> merge queued.
    EXPECT_EQ(h.executor->run_all(), 1U);

    // Tombstoned ID 1 is now physically reclaimed and can be re-inserted.
    ASSERT_TRUE(h.index->insert(make_vec(4, 9), 1, make_meta("reborn")).ok());
    auto meta = h.index->metadata_copy(1);
    ASSERT_TRUE(meta.ok());
    EXPECT_EQ(meta.value(), make_meta("reborn"));
}

TEST(LsmIndexDeleteTest, DeleteDuringInFlightMergeRemainsEffective) {
    auto h = Harness::create(make_config(4, 2));

    ASSERT_TRUE(h.index->insert(make_vec(4, 1), 1).ok());
    ASSERT_TRUE(h.index->insert(make_vec(4, 2), 2).ok()); // Seal 1.
    ASSERT_TRUE(h.index->remove(1).ok());                 // Known before merge starts.
    ASSERT_TRUE(h.index->insert(make_vec(4, 3), 3).ok());
    ASSERT_TRUE(h.index->insert(make_vec(4, 4), 4).ok()); // Seal 2 -> merge queued.

    std::promise<void> paused;
    std::promise<void> release;
    std::future<void> paused_fut = paused.get_future();
    std::shared_future<void> release_fut = release.get_future().share();

    h.backend->set_before_return_hook([&]() {
        paused.set_value();
        release_fut.wait();
    });

    std::thread merge_thread([&]() { EXPECT_TRUE(h.executor->run_next()); });
    paused_fut.wait();

    // Delete ID 2 AFTER merge captured its tombstone snapshot and read input segments.
    ASSERT_TRUE(h.index->remove(2).ok());
    release.set_value();
    merge_thread.join();

    // ID 1 was reclaimed; ID 2 moved to replacement and MUST stay tombstoned & un-reinsertable.
    auto snap_or = h.index->snapshot();
    ASSERT_TRUE(snap_or.ok());
    const LsmSnapshot& snap = snap_or.value();
    EXPECT_TRUE(snap.tombstones->contains(2));
    EXPECT_FALSE(snap.tombstones->contains(1));
    EXPECT_EQ(count_live_vectors(snap), 2U);
    EXPECT_EQ(collect_live_ids(snap), (std::vector<VecId>{3, 4}));
    EXPECT_EQ(h.index->insert(make_vec(4, 8), 2).code(), StatusCode::already_exists);
}

TEST(LsmIndexDeleteTest, EmptyReplacementMergeDropsFullyTombstonedInputs) {
    auto h = Harness::create(make_config(4, 2));

    ASSERT_TRUE(h.index->insert(make_vec(4, 1), 1).ok());
    ASSERT_TRUE(h.index->insert(make_vec(4, 2), 2).ok());
    ASSERT_TRUE(h.index->insert(make_vec(4, 3), 3).ok());
    ASSERT_TRUE(h.index->remove(1).ok());
    ASSERT_TRUE(h.index->remove(2).ok());
    ASSERT_TRUE(h.index->remove(3).ok());
    // Defer initial merge scheduling via a transient submit failure so all 4 IDs are
    // already tombstoned when the merge captures its tombstone snapshot.
    h.executor->fail_next_submit();
    ASSERT_TRUE(h.index->insert(make_vec(4, 4), 4).ok()); // Seal 2.
    ASSERT_TRUE(h.index->remove(4).ok());
    ASSERT_TRUE(h.index->schedule_merges().ok());

    EXPECT_EQ(h.executor->run_all(), 1U);
    auto snap_or = h.index->snapshot();
    ASSERT_TRUE(snap_or.ok());
    EXPECT_EQ(snap_or.value().units.size(), 1U); // Empty fresh active segment only.
    EXPECT_EQ(count_live_vectors(snap_or.value()), 0U);
    EXPECT_EQ(h.index->cascade_metrics().empty_replacements, 1U);
    ASSERT_TRUE(h.index->insert(make_vec(4, 10), 1).ok());
}

TEST(LsmIndexMergeFailureTest, InlineExecutionSubmitFailureAndPreVsPostCommit) {
    // Inline synchronous completion must not deadlock and must cascade carries iteratively.
    auto h_inline = Harness::create(
        make_config(4, 1, Durability::sync_on_write, Backpressure::reject_inserts, 2, 1), true);
    for (VecId id = 1; id <= 4; ++id) {
        ASSERT_TRUE(h_inline.index->insert(make_vec(4, static_cast<std::uint8_t>(id)), id).ok());
    }
    EXPECT_EQ(h_inline.index->pending_merge_count(), 0U);
    const auto entries = h_inline.index->cascade_entries();
    ASSERT_EQ(entries.size(), 1U);
    EXPECT_EQ(entries[0].level, 2U); // 4 seals at T=2 -> single L2 segment.

    // Submit failure retains originals, releases reservations, records status, retries cleanly.
    auto h = Harness::create(make_config(4, 2));
    h.executor->fail_next_submit();
    ASSERT_TRUE(h.index->insert(make_vec(4, 1), 1).ok());
    ASSERT_TRUE(h.index->insert(make_vec(4, 2), 2).ok());
    ASSERT_TRUE(h.index->insert(make_vec(4, 3), 3).ok());
    ASSERT_TRUE(h.index->insert(make_vec(4, 4), 4).ok()); // Submit fails here.
    EXPECT_EQ(h.index->pending_merge_count(), 0U);
    EXPECT_EQ(h.index->last_merge_status().code(), StatusCode::unavailable);
    EXPECT_FALSE(h.index->is_poisoned());
    ASSERT_TRUE(h.index->schedule_merges().ok());
    EXPECT_EQ(h.executor->run_all(), 1U);
    EXPECT_EQ(h.index->cascade_entries().size(), 1U);
    EXPECT_EQ(h.index->cascade_entries()[0].level, 1U);

    // Pre-commit merge failure leaves originals intact and index healthy.
    h.backend->fail_next_before_commit();
    ASSERT_TRUE(h.index->insert(make_vec(4, 5), 5).ok());
    ASSERT_TRUE(h.index->insert(make_vec(4, 6), 6).ok());
    ASSERT_TRUE(h.index->insert(make_vec(4, 7), 7).ok());
    ASSERT_TRUE(h.index->insert(make_vec(4, 8), 8).ok()); // Triggers L0->L1 merge.
    EXPECT_EQ(h.executor->run_all(), 1U);
    EXPECT_FALSE(h.index->is_poisoned());
    EXPECT_EQ(h.index->pending_merge_count(), 0U);
    EXPECT_EQ(h.index->last_merge_status().code(), StatusCode::io_error);

    // Post-commit merge failure poisons index instead of pretending rollback succeeded.
    ASSERT_TRUE(h.index->schedule_merges().ok());
    h.backend->fail_next_after_commit();
    EXPECT_EQ(h.executor->run_all(), 1U);
    EXPECT_TRUE(h.index->is_poisoned());
    EXPECT_EQ(h.index->insert(make_vec(4, 9), 9).code(), StatusCode::io_error);
}

TEST(LsmIndexBackpressureTest, RejectPolicyAndBlockingWaiterWithShutdown) {
    // Reject policy.
    auto h_reject = Harness::create(
        make_config(4, 1, Durability::sync_on_write, Backpressure::reject_inserts, 2, 1));
    ASSERT_TRUE(h_reject.index->insert(make_vec(4, 1), 1).ok());
    ASSERT_TRUE(h_reject.index->insert(make_vec(4, 2), 2).ok()); // Queues merge, hits limit=1.
    EXPECT_EQ(h_reject.index->pending_merge_count(), 1U);
    EXPECT_EQ(h_reject.index->insert(make_vec(4, 3), 3).code(), StatusCode::unavailable);
    EXPECT_EQ(h_reject.executor->run_all(), 1U);
    ASSERT_TRUE(h_reject.index->insert(make_vec(4, 3), 3).ok());

    // Block policy unblocks on merge completion.
    auto h_block = Harness::create(
        make_config(4, 1, Durability::sync_on_write, Backpressure::block_inserts, 2, 1));
    ASSERT_TRUE(h_block.index->insert(make_vec(4, 1), 1).ok());
    ASSERT_TRUE(h_block.index->insert(make_vec(4, 2), 2).ok());

    std::atomic<bool> finished{false};
    Status waiter_status;
    std::thread waiter([&]() {
        waiter_status = h_block.index->insert(make_vec(4, 3), 3);
        finished.store(true);
    });

    EXPECT_EQ(h_block.executor->run_all(), 1U);
    waiter.join();
    EXPECT_TRUE(finished.load());
    EXPECT_TRUE(waiter_status.ok()) << waiter_status.message();

    // Block policy unblocks with unavailable on shutdown(false) without hanging.
    ASSERT_TRUE(h_block.index->insert(make_vec(4, 4), 4).ok()); // Queues another merge.
    EXPECT_EQ(h_block.index->pending_merge_count(), 1U);
    std::promise<Status> shutdown_waiter_res;
    auto shutdown_fut = shutdown_waiter_res.get_future();
    std::thread shutdown_waiter(
        [&]() { shutdown_waiter_res.set_value(h_block.index->insert(make_vec(4, 5), 5)); });
    // Wait until blocked waiter observes shutdown.
    std::this_thread::yield();
    ASSERT_TRUE(h_block.index->shutdown(false).ok());
    EXPECT_EQ(shutdown_fut.get().code(), StatusCode::unavailable);
    shutdown_waiter.join();

    // Running queued callback after shutdown(false) must abort safely without UAF.
    EXPECT_EQ(h_block.executor->run_all(), 1U);
}

TEST(LsmIndexBackpressureTest, ShutdownDrainsAcceptedAsyncTaskWithoutUaf) {
    auto h = Harness::create(
        make_config(4, 1, Durability::sync_on_write, Backpressure::reject_inserts, 2, 1));
    ASSERT_TRUE(h.index->insert(make_vec(4, 1), 1).ok());
    ASSERT_TRUE(h.index->insert(make_vec(4, 2), 2).ok()); // Queues merge.

    std::promise<void> started;
    std::promise<void> release;
    std::future<void> started_fut = started.get_future();
    std::shared_future<void> release_fut = release.get_future().share();
    h.backend->set_before_return_hook([&]() {
        started.set_value();
        release_fut.wait();
    });

    std::thread bg([&]() { (void)h.executor->run_next(); });
    started_fut.wait();

    std::thread releaser([&]() { release.set_value(); });
    const Status drain_status = h.index->shutdown(true);
    EXPECT_TRUE(drain_status.ok()) << drain_status.message();
    releaser.join();
    bg.join();

    // Post-shutdown mutations fail cleanly.
    EXPECT_EQ(h.index->insert(make_vec(4, 3), 3).code(), StatusCode::unavailable);
    EXPECT_EQ(h.index->remove(1).code(), StatusCode::unavailable);
    EXPECT_EQ(h.index->flush().code(), StatusCode::unavailable);
    EXPECT_EQ(h.index->pending_merge_count(), 0U);
}

} // namespace
} // namespace vdb::lsm
