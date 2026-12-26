#include "lsm_index.hpp"
#include "support/fake_lsm_doubles.hpp"
#include "tombstones.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace vdb::lsm {
namespace {

using test::FakeImmutableSegment;
using test::FakeMergeBackend;
using test::FakeMutableSegment;
using test::FakeWal;
using test::ManualExecutor;
using test::StoredRow;

struct IntegrationConfigOptions {
    std::uint32_t dim = 4;
    std::uint64_t seal_threshold = 2;
    Durability durability = Durability::sync_on_write;
    Backpressure backpressure = Backpressure::reject_inserts;
    std::uint32_t merge_factor = 2;
    std::uint32_t max_pending_merges = 2;
};

Config make_integration_config(const IntegrationConfigOptions& opts = {}) {
    Config cfg;
    cfg.dimension = opts.dim;
    cfg.seal_threshold = opts.seal_threshold;
    cfg.durability = opts.durability;
    cfg.backpressure = opts.backpressure;
    cfg.merge_factor = opts.merge_factor;
    cfg.max_pending_merges = opts.max_pending_merges;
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

const TombstoneSnapshot* as_tombstone_snapshot(const LsmSnapshot& snap) {
    return dynamic_cast<const TombstoneSnapshot*>(snap.tombstones.get());
}

std::vector<VecId> tombstone_ids(const LsmSnapshot& snap) {
    const TombstoneSnapshot* ts = as_tombstone_snapshot(snap);
    EXPECT_NE(ts, nullptr);
    if (ts == nullptr) {
        return {};
    }
    const auto vec_or = ts->to_vector();
    EXPECT_TRUE(vec_or.ok());
    return vec_or.ok() ? vec_or.value() : std::vector<VecId>{};
}

std::uint64_t total_live_count(const LsmSnapshot& snap) {
    std::uint64_t total = 0;
    for (const auto& unit : snap.units) {
        total += unit.live_vectors;
    }
    return total;
}

std::vector<VecId> live_ids_in(const LsmSnapshot& snap) {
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

struct IntegrationHarness {
    std::shared_ptr<FakeWal> wal = std::make_shared<FakeWal>();
    std::shared_ptr<ManualExecutor> executor;
    std::shared_ptr<FakeMergeBackend> backend;
    std::unique_ptr<CoreLsmIndex> index;

    static IntegrationHarness create(const IntegrationConfigOptions& opts = {},
                                     bool inline_mode = false,
                                     std::shared_ptr<MergeBackend> custom_backend = {}) {
        IntegrationHarness h;
        const Config cfg = make_integration_config(opts);
        h.executor = std::make_shared<ManualExecutor>(inline_mode);
        h.backend = std::make_shared<FakeMergeBackend>(cfg.dimension);
        CoreLsmDependencies deps;
        deps.config = cfg;
        deps.active_factory =
            [dim = cfg.dimension](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
            return std::shared_ptr<MutableSegment>(std::make_shared<FakeMutableSegment>(id, dim));
        };
        deps.wal = h.wal;
        deps.background_pool = h.executor.get();
        deps.merge_backend = custom_backend ? std::move(custom_backend) : h.backend;

        auto idx_or = CoreLsmIndex::create(std::move(deps));
        EXPECT_TRUE(idx_or.ok()) << idx_or.status().message();
        h.index = std::move(idx_or).value();
        return h;
    }
};

class ScriptedReclaimMergeBackend final : public MergeBackend {
  public:
    explicit ScriptedReclaimMergeBackend(std::vector<VecId> forced_reclaimed,
                                         bool duplicate_entry = false)
        : forced_reclaimed_(std::move(forced_reclaimed)), duplicate_entry_(duplicate_entry) {}

    MergeTaskResult execute(const MergeTaskSpec& spec) override {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (const auto* ts = dynamic_cast<const TombstoneSnapshot*>(spec.tombstones.get());
                ts != nullptr) {
                const auto vec_or = ts->to_vector();
                if (vec_or.ok()) {
                    captured_spec_tombstones_ = vec_or.value();
                }
            }
        }
        MergeTaskResult res;
        res.state = MergeOutcomeState::succeeded_committed;
        std::vector<StoredRow> surviving;
        std::unordered_set<VecId> drop(forced_reclaimed_.begin(), forced_reclaimed_.end());
        for (const auto& input : spec.inputs) {
            auto read_or = input.segment->read();
            if (!read_or.ok()) {
                res.state = MergeOutcomeState::failed_before_commit;
                res.status = read_or.status();
                return res;
            }
            const auto& guard = read_or.value();
            for (std::uint64_t r = 0; r < guard->vectors().size(); ++r) {
                const auto row = static_cast<RowId>(r);
                const VecId id = guard->vectors().id(row).value();
                if (drop.contains(id)) {
                    continue;
                }
                StoredRow out;
                out.id = id;
                const auto vec = guard->vectors().at(row).value();
                const auto meta = guard->metadata().at(row).value();
                out.vec.assign(vec.begin(), vec.end());
                out.meta.assign(meta.begin(), meta.end());
                surviving.push_back(std::move(out));
            }
        }
        res.reclaimed_ids = forced_reclaimed_;
        if (duplicate_entry_ && !res.reclaimed_ids.empty()) {
            res.reclaimed_ids.push_back(res.reclaimed_ids.front());
        }
        res.replacement =
            std::make_shared<FakeImmutableSegment>(spec.output_id, 4U, 32U, std::move(surviving));
        return res;
    }

    std::vector<VecId> captured_spec_tombstones() const {
        std::lock_guard<std::mutex> lock(mu_);
        return captured_spec_tombstones_;
    }

  private:
    std::vector<VecId> forced_reclaimed_;
    bool duplicate_entry_;
    mutable std::mutex mu_;
    std::vector<VecId> captured_spec_tombstones_;
};

class PausedFailedMergeBackend final : public MergeBackend {
  public:
    PausedFailedMergeBackend(std::promise<void>& paused, std::shared_future<void> release)
        : paused_(paused), release_(std::move(release)) {}

    MergeTaskResult execute(const MergeTaskSpec& /*spec*/) override {
        paused_.set_value();
        release_.wait();
        MergeTaskResult res;
        res.state = MergeOutcomeState::failed_before_commit;
        res.status = {StatusCode::io_error, "late pre-commit failure"};
        return res;
    }

  private:
    std::promise<void>& paused_;
    std::shared_future<void> release_;
};

// Releases a paused worker thread before joining it, even if a test assertion returns early.
class PausedThreadGuard {
  public:
    PausedThreadGuard(std::promise<void>& release_promise, std::thread& thread)
        : release_promise_(release_promise), thread_(thread) {}
    PausedThreadGuard(const PausedThreadGuard&) = delete;
    PausedThreadGuard& operator=(const PausedThreadGuard&) = delete;
    ~PausedThreadGuard() {
        try {
            release_and_join();
        } catch (...) { // NOLINT(bugprone-empty-catch)
            // Destructor must not throw during test unwinding.
        }
    }

    void release_and_join() {
        if (!released_) {
            released_ = true;
            release_promise_.set_value();
        }
        if (thread_.joinable()) {
            thread_.join();
        }
    }

  private:
    std::promise<void>& release_promise_;
    std::thread& thread_;
    bool released_ = false;
};

class ReaderJoinGuard {
  public:
    ReaderJoinGuard(std::atomic<bool>& stop, std::vector<std::thread>& threads)
        : stop_(stop), threads_(threads) {}
    ReaderJoinGuard(const ReaderJoinGuard&) = delete;
    ReaderJoinGuard& operator=(const ReaderJoinGuard&) = delete;
    ~ReaderJoinGuard() { stop_and_join(); }

    void stop_and_join() {
        stop_.store(true, std::memory_order_release);
        for (auto& thread : threads_) {
            if (thread.joinable()) {
                thread.join();
            }
        }
    }

  private:
    std::atomic<bool>& stop_;
    std::vector<std::thread>& threads_;
};

TEST(LsmTombstoneIntegrationTest, InitialGenerationIsEmptyImmutableTombstoneSnapshot) {
    auto h = IntegrationHarness::create();
    auto snap_or = h.index->snapshot();
    ASSERT_TRUE(snap_or.ok());
    const LsmSnapshot& snap = snap_or.value();
    ASSERT_NE(snap.tombstones, nullptr);
    const TombstoneSnapshot* ts = as_tombstone_snapshot(snap);
    ASSERT_NE(ts, nullptr);
    EXPECT_TRUE(ts->empty());
    EXPECT_EQ(ts->size(), 0U);
    EXPECT_FALSE(ts->contains(0));
    EXPECT_EQ(total_live_count(snap), 0U);
}

TEST(LsmTombstoneIntegrationTest, ActiveAndSealedDeletesIdempotencyAndSnapshotIsolation) {
    auto h = IntegrationHarness::create({.seal_threshold = 2});

    EXPECT_EQ(h.index->remove(42).code(), StatusCode::not_found);
    EXPECT_EQ(h.wal->append_count(), 0U);

    ASSERT_TRUE(h.index->insert(make_vec(4, 1), 1, make_meta("active-del")).ok());
    auto before_active_del = h.index->snapshot();
    ASSERT_TRUE(before_active_del.ok());
    EXPECT_EQ(total_live_count(before_active_del.value()), 1U);
    EXPECT_TRUE(tombstone_ids(before_active_del.value()).empty());

    // Active delete updates live count and metadata lookup, leaves old snapshot unchanged.
    ASSERT_TRUE(h.index->remove(1).ok());
    const std::size_t appends_after_active_del = h.wal->append_count();
    ASSERT_TRUE(h.index->remove(1).ok()); // Repeated delete is idempotent.
    EXPECT_EQ(h.wal->append_count(), appends_after_active_del);
    EXPECT_EQ(h.index->metadata_copy(1).status().code(), StatusCode::not_found);
    EXPECT_EQ(h.index->insert(make_vec(4, 9), 1).code(), StatusCode::already_exists);

    auto after_active_del = h.index->snapshot();
    ASSERT_TRUE(after_active_del.ok());
    EXPECT_FALSE(before_active_del.value().tombstones->contains(1));
    EXPECT_EQ(total_live_count(before_active_del.value()), 1U);
    EXPECT_EQ(tombstone_ids(after_active_del.value()), (std::vector<VecId>{1}));
    EXPECT_EQ(total_live_count(after_active_del.value()), 0U);

    // Seal with tombstoned ID 1 and live ID 2, then delete sealed ID 2.
    ASSERT_TRUE(h.index->insert(make_vec(4, 2), 2, make_meta("sealed-del")).ok());
    auto before_sealed_del = h.index->snapshot();
    ASSERT_TRUE(before_sealed_del.ok());
    EXPECT_EQ(total_live_count(before_sealed_del.value()), 1U);

    ASSERT_TRUE(h.index->remove(2).ok());
    const std::size_t appends_after_sealed_del = h.wal->append_count();
    ASSERT_TRUE(h.index->remove(2).ok()); // Repeated sealed delete is idempotent.
    EXPECT_EQ(h.wal->append_count(), appends_after_sealed_del);
    EXPECT_EQ(h.index->metadata_copy(2).status().code(), StatusCode::not_found);
    EXPECT_EQ(h.index->insert(make_vec(4, 8), 2).code(), StatusCode::already_exists);

    auto after_sealed_del = h.index->snapshot();
    ASSERT_TRUE(after_sealed_del.ok());
    EXPECT_EQ(tombstone_ids(before_sealed_del.value()), (std::vector<VecId>{1}));
    EXPECT_EQ(total_live_count(before_sealed_del.value()), 1U);
    EXPECT_EQ(tombstone_ids(after_sealed_del.value()), (std::vector<VecId>{1, 2}));
    EXPECT_EQ(total_live_count(after_sealed_del.value()), 0U);
}

TEST(LsmTombstoneIntegrationTest, RemoveWalAppendAndFlushFailuresFollowPoisonPolicy) {
    auto h =
        IntegrationHarness::create({.seal_threshold = 4, .durability = Durability::sync_on_write});
    ASSERT_TRUE(h.index->insert(make_vec(4, 1), 1).ok());
    ASSERT_TRUE(h.index->insert(make_vec(4, 2), 2).ok());

    // WAL append failure must NOT poison or publish a tombstone.
    h.wal->fail_next_append();
    EXPECT_EQ(h.index->remove(1).code(), StatusCode::io_error);
    EXPECT_FALSE(h.index->is_poisoned());
    auto snap1 = h.index->snapshot();
    ASSERT_TRUE(snap1.ok());
    EXPECT_TRUE(tombstone_ids(snap1.value()).empty());
    EXPECT_EQ(total_live_count(snap1.value()), 2U);

    // Retry succeeds after transient append failure.
    ASSERT_TRUE(h.index->remove(1).ok());
    auto snap2 = h.index->snapshot();
    ASSERT_TRUE(snap2.ok());
    EXPECT_EQ(tombstone_ids(snap2.value()), (std::vector<VecId>{1}));
    EXPECT_EQ(total_live_count(snap2.value()), 1U);

    // WAL flush failure after append MUST poison and keep published generation coherent.
    h.wal->fail_next_flush();
    EXPECT_EQ(h.index->remove(2).code(), StatusCode::io_error);
    EXPECT_TRUE(h.index->is_poisoned());
    auto snap3 = h.index->snapshot();
    ASSERT_TRUE(snap3.ok());
    EXPECT_EQ(tombstone_ids(snap3.value()), (std::vector<VecId>{1}));
    EXPECT_EQ(total_live_count(snap3.value()), 1U);
    EXPECT_EQ(h.index->insert(make_vec(4, 3), 3).code(), StatusCode::io_error);
    EXPECT_EQ(h.index->remove(2).code(), StatusCode::io_error);
}

TEST(LsmTombstoneIntegrationTest,
     BatchReclaimPreservesUnrelatedRetainsOldSnapshotAndAllowsReinsert) {
    // Custom backend returns unsorted reclaimed IDs with a duplicate entry to verify
    // single deduplicated batch retirement in CoreLsmIndex.
    auto scripted = std::make_shared<ScriptedReclaimMergeBackend>(std::vector<VecId>{4, 1}, true);
    auto h =
        IntegrationHarness::create({.seal_threshold = 2, .max_pending_merges = 2}, false, scripted);

    ASSERT_TRUE(h.index->insert(make_vec(4, 1), 1, make_meta("old1")).ok());
    ASSERT_TRUE(h.index->insert(make_vec(4, 2), 2, make_meta("live2")).ok()); // Seal 1.
    ASSERT_TRUE(h.index->insert(make_vec(4, 3), 3, make_meta("live3")).ok());
    // Defer merge submission until {1, 4, 5} are tombstoned so spec.tombstones matches the
    // reclaimed IDs returned by ScriptedReclaimMergeBackend.
    h.executor->fail_next_submit();
    ASSERT_TRUE(h.index->insert(make_vec(4, 4), 4, make_meta("old4")).ok()); // Seal 2.
    ASSERT_TRUE(h.index->insert(make_vec(4, 5), 5, make_meta("unrelated")).ok());

    ASSERT_TRUE(h.index->remove(1).ok());
    ASSERT_TRUE(h.index->remove(4).ok());
    ASSERT_TRUE(h.index->remove(5).ok()); // Unrelated active tombstone.
    ASSERT_TRUE(h.index->schedule_merges().ok());

    auto old_snap_or = h.index->snapshot();
    ASSERT_TRUE(old_snap_or.ok());
    const LsmSnapshot& old_snap = old_snap_or.value();
    EXPECT_EQ(tombstone_ids(old_snap), (std::vector<VecId>{1, 4, 5}));
    EXPECT_EQ(total_live_count(old_snap), 2U);

    // Run queued L0->L1 merge reclaiming {4, 1}.
    EXPECT_EQ(h.executor->run_all(), 1U);
    EXPECT_FALSE(h.index->is_poisoned());
    EXPECT_EQ(scripted->captured_spec_tombstones(), (std::vector<VecId>{1, 4, 5}));

    auto new_snap_or = h.index->snapshot();
    ASSERT_TRUE(new_snap_or.ok());
    const LsmSnapshot& new_snap = new_snap_or.value();
    EXPECT_EQ(tombstone_ids(new_snap), (std::vector<VecId>{5}));
    EXPECT_EQ(total_live_count(new_snap), 2U);
    EXPECT_EQ(live_ids_in(new_snap), (std::vector<VecId>{2, 3}));

    // Old snapshot remains frozen with reclaimed markers and original segment handles.
    EXPECT_EQ(tombstone_ids(old_snap), (std::vector<VecId>{1, 4, 5}));
    EXPECT_EQ(total_live_count(old_snap), 2U);
    EXPECT_EQ(live_ids_in(old_snap), (std::vector<VecId>{2, 3}));

    // Reclaimed IDs can now be reinserted with no stale tombstone marker; unrelated 5 cannot.
    ASSERT_TRUE(h.index->insert(make_vec(4, 11), 1, make_meta("new1")).ok());
    ASSERT_TRUE(h.index->insert(make_vec(4, 14), 4, make_meta("new4")).ok());
    EXPECT_EQ(h.index->insert(make_vec(4, 15), 5).code(), StatusCode::already_exists);
    EXPECT_EQ(h.index->metadata_copy(1).value(), make_meta("new1"));
    EXPECT_EQ(h.index->metadata_copy(4).value(), make_meta("new4"));
    EXPECT_EQ(h.index->metadata_copy(5).status().code(), StatusCode::not_found);

    // Deleting an unrelated ID after reinsertion must not revive retired tombstones {1, 4}.
    // Skip scheduling a second merge against the hardcoded scripted backend.
    h.executor->fail_next_submit();
    ASSERT_TRUE(h.index->insert(make_vec(4, 6), 6, make_meta("later-del")).ok());
    ASSERT_TRUE(h.index->remove(6).ok());
    auto after_later_del = h.index->snapshot();
    ASSERT_TRUE(after_later_del.ok());
    EXPECT_EQ(tombstone_ids(after_later_del.value()), (std::vector<VecId>{5, 6}));
    EXPECT_EQ(total_live_count(after_later_del.value()), 4U);
    EXPECT_EQ(live_ids_in(after_later_del.value()), (std::vector<VecId>{1, 2, 3, 4}));
    EXPECT_EQ(h.index->metadata_copy(1).value(), make_meta("new1"));
    EXPECT_EQ(h.index->metadata_copy(4).value(), make_meta("new4"));
    EXPECT_EQ(h.index->metadata_copy(6).status().code(), StatusCode::not_found);
}

TEST(LsmTombstoneIntegrationTest, DeleteDuringMergeAndEmptyReplacementPreserveUnrelated) {
    auto h = IntegrationHarness::create({.seal_threshold = 2, .max_pending_merges = 2});
    ASSERT_TRUE(h.index->insert(make_vec(4, 1), 1).ok());
    ASSERT_TRUE(h.index->insert(make_vec(4, 2), 2).ok()); // Seal 1.
    ASSERT_TRUE(h.index->remove(1).ok());                 // Known to merge.
    ASSERT_TRUE(h.index->insert(make_vec(4, 3), 3).ok());
    ASSERT_TRUE(h.index->insert(make_vec(4, 4), 4).ok()); // Seal 2 -> merge queued.
    ASSERT_TRUE(h.index->insert(make_vec(4, 5), 5).ok());
    ASSERT_TRUE(h.index->remove(5).ok()); // Unrelated active delete.

    std::promise<void> paused;
    std::promise<void> release;
    std::future<void> paused_fut = paused.get_future();
    std::shared_future<void> release_fut = release.get_future().share();
    h.backend->set_before_return_hook([&]() {
        paused.set_value();
        release_fut.wait();
    });

    std::thread merge_thread([&]() { EXPECT_TRUE(h.executor->run_next()); });
    PausedThreadGuard merge_guard(release, merge_thread);
    ASSERT_EQ(paused_fut.wait_for(std::chrono::seconds(10)), std::future_status::ready);
    // Delete ID 2 AFTER merge captured its tombstone snapshot.
    ASSERT_TRUE(h.index->remove(2).ok());
    merge_guard.release_and_join();
    h.backend->set_before_return_hook({});

    auto after_merge = h.index->snapshot();
    ASSERT_TRUE(after_merge.ok());
    EXPECT_EQ(tombstone_ids(after_merge.value()), (std::vector<VecId>{2, 5}));
    EXPECT_EQ(total_live_count(after_merge.value()), 2U);
    EXPECT_EQ(live_ids_in(after_merge.value()), (std::vector<VecId>{3, 4}));
    EXPECT_EQ(h.index->insert(make_vec(4, 9), 2).code(), StatusCode::already_exists);

    // Empty replacement drops all rows of two fully deleted L0 segments while keeping active 5.
    auto h2 = IntegrationHarness::create({.seal_threshold = 2, .max_pending_merges = 2});
    ASSERT_TRUE(h2.index->insert(make_vec(4, 1), 1).ok());
    ASSERT_TRUE(h2.index->insert(make_vec(4, 2), 2).ok()); // Seal 1.
    ASSERT_TRUE(h2.index->remove(1).ok());
    ASSERT_TRUE(h2.index->remove(2).ok());
    ASSERT_TRUE(h2.index->insert(make_vec(4, 3), 3).ok());
    ASSERT_TRUE(h2.index->remove(3).ok());
    h2.executor->fail_next_submit();
    ASSERT_TRUE(h2.index->insert(make_vec(4, 4), 4).ok()); // Seal 2.
    ASSERT_TRUE(h2.index->remove(4).ok());
    ASSERT_TRUE(h2.index->insert(make_vec(4, 99), 99).ok());
    ASSERT_TRUE(h2.index->remove(99).ok()); // Unrelated active tombstone.
    ASSERT_TRUE(h2.index->schedule_merges().ok());
    EXPECT_EQ(h2.executor->run_all(), 1U);

    auto empty_snap = h2.index->snapshot();
    ASSERT_TRUE(empty_snap.ok());
    EXPECT_EQ(tombstone_ids(empty_snap.value()), (std::vector<VecId>{99}));
    EXPECT_EQ(total_live_count(empty_snap.value()), 0U);
    EXPECT_EQ(h2.index->cascade_metrics().empty_replacements, 1U);
    ASSERT_TRUE(h2.index->insert(make_vec(4, 1), 1).ok());
    EXPECT_EQ(h2.index->insert(make_vec(4, 99), 99).code(), StatusCode::already_exists);
}

TEST(LsmTombstoneIntegrationTest, MergeFailuresAndInvalidReclaimedIdsHandleTombstonesSafely) {
    // Pre-commit failure keeps markers and inputs intact without poisoning.
    {
        auto h = IntegrationHarness::create({.seal_threshold = 2});
        ASSERT_TRUE(h.index->insert(make_vec(4, 1), 1).ok());
        ASSERT_TRUE(h.index->insert(make_vec(4, 2), 2).ok());
        ASSERT_TRUE(h.index->remove(1).ok());
        ASSERT_TRUE(h.index->insert(make_vec(4, 3), 3).ok());
        ASSERT_TRUE(h.index->insert(make_vec(4, 4), 4).ok());
        h.backend->fail_next_before_commit();
        EXPECT_EQ(h.executor->run_all(), 1U);
        EXPECT_FALSE(h.index->is_poisoned());
        auto snap = h.index->snapshot();
        ASSERT_TRUE(snap.ok());
        EXPECT_EQ(tombstone_ids(snap.value()), (std::vector<VecId>{1}));
        EXPECT_EQ(total_live_count(snap.value()), 3U);
        EXPECT_EQ(h.index->insert(make_vec(4, 9), 1).code(), StatusCode::already_exists);
    }

    // Post-commit failure poisons and preserves published markers.
    {
        auto h = IntegrationHarness::create({.seal_threshold = 2});
        ASSERT_TRUE(h.index->insert(make_vec(4, 1), 1).ok());
        ASSERT_TRUE(h.index->insert(make_vec(4, 2), 2).ok());
        ASSERT_TRUE(h.index->remove(1).ok());
        ASSERT_TRUE(h.index->insert(make_vec(4, 3), 3).ok());
        ASSERT_TRUE(h.index->insert(make_vec(4, 4), 4).ok());
        h.backend->fail_next_after_commit();
        EXPECT_EQ(h.executor->run_all(), 1U);
        EXPECT_TRUE(h.index->is_poisoned());
        auto snap = h.index->snapshot();
        ASSERT_TRUE(snap.ok());
        EXPECT_EQ(tombstone_ids(snap.value()), (std::vector<VecId>{1}));
        EXPECT_EQ(total_live_count(snap.value()), 3U);
    }

    // Invalid reclaimed IDs: live ID, foreign tombstoned ID (in active), and unknown ID.
    for (const VecId bad_reclaim : {VecId{2}, VecId{5}, VecId{999}}) {
        SCOPED_TRACE(bad_reclaim);
        auto scripted =
            std::make_shared<ScriptedReclaimMergeBackend>(std::vector<VecId>{bad_reclaim});
        auto h = IntegrationHarness::create({.seal_threshold = 2}, false, scripted);
        ASSERT_TRUE(h.index->insert(make_vec(4, 1), 1).ok());
        ASSERT_TRUE(h.index->insert(make_vec(4, 2), 2).ok()); // Seal 1.
        ASSERT_TRUE(h.index->remove(1).ok());
        ASSERT_TRUE(h.index->insert(make_vec(4, 3), 3).ok());
        ASSERT_TRUE(h.index->insert(make_vec(4, 4), 4).ok()); // Seal 2 -> merge queued.
        ASSERT_TRUE(h.index->insert(make_vec(4, 5), 5).ok());
        ASSERT_TRUE(h.index->remove(5).ok()); // Foreign tombstoned ID.

        EXPECT_EQ(h.executor->run_all(), 1U);
        EXPECT_TRUE(h.index->is_poisoned());
        EXPECT_EQ(h.index->last_merge_status().code(), StatusCode::internal);
        auto snap = h.index->snapshot();
        ASSERT_TRUE(snap.ok());
        EXPECT_EQ(tombstone_ids(snap.value()), (std::vector<VecId>{1, 5}));
        EXPECT_EQ(total_live_count(snap.value()), 3U);
    }
}

TEST(LsmTombstoneIntegrationTest, LateMergeCompletingAfterPoisonDoesNotMutateState) {
    // Late succeeded_committed merge after poison must keep pre-poison state intact and report
    // the sticky poison status rather than retiring tombstones or publishing a replacement.
    {
        auto h = IntegrationHarness::create({.seal_threshold = 2,
                                             .durability = Durability::sync_on_write,
                                             .max_pending_merges = 2});
        ASSERT_TRUE(h.index->insert(make_vec(4, 1), 1).ok());
        ASSERT_TRUE(h.index->insert(make_vec(4, 2), 2).ok()); // Seal 1.
        ASSERT_TRUE(h.index->remove(1).ok());
        ASSERT_TRUE(h.index->insert(make_vec(4, 3), 3).ok());
        ASSERT_TRUE(h.index->insert(make_vec(4, 4), 4).ok()); // Seal 2 -> merge queued.
        ASSERT_TRUE(h.index->insert(make_vec(4, 5), 5).ok());

        std::promise<void> paused;
        std::promise<void> release;
        std::future<void> paused_fut = paused.get_future();
        std::shared_future<void> release_fut = release.get_future().share();
        h.backend->set_before_return_hook([&]() {
            paused.set_value();
            release_fut.wait();
        });

        std::thread merge_thread([&]() { EXPECT_TRUE(h.executor->run_next()); });
        PausedThreadGuard merge_guard(release, merge_thread);
        ASSERT_EQ(paused_fut.wait_for(std::chrono::seconds(10)), std::future_status::ready);

        // Poison the core while the merge is paused inside execute().
        h.wal->fail_next_flush();
        EXPECT_EQ(h.index->insert(make_vec(4, 6), 6).code(), StatusCode::io_error);
        ASSERT_TRUE(h.index->is_poisoned());
        auto pre_release_snap = h.index->snapshot();
        ASSERT_TRUE(pre_release_snap.ok());
        const std::size_t pre_units = pre_release_snap.value().units.size();

        merge_guard.release_and_join();
        h.backend->set_before_return_hook({});

        EXPECT_TRUE(h.index->is_poisoned());
        EXPECT_EQ(h.index->shutdown(true).code(), StatusCode::io_error);
        auto post_release_snap = h.index->snapshot();
        ASSERT_TRUE(post_release_snap.ok());
        EXPECT_EQ(post_release_snap.value().units.size(), pre_units);
        EXPECT_EQ(tombstone_ids(post_release_snap.value()), (std::vector<VecId>{1}));
        EXPECT_EQ(total_live_count(post_release_snap.value()), 4U);
        EXPECT_EQ(live_ids_in(post_release_snap.value()), (std::vector<VecId>{2, 3, 4, 5}));
        EXPECT_EQ(h.index->cascade_metrics().committed_merges, 0U);
        EXPECT_EQ(h.index->cascade_metrics().aborted_merges, 0U);
    }

    // Late failed_before_commit merge after poison aborts its reservation without clearing poison.
    {
        std::promise<void> paused;
        std::promise<void> release;
        std::future<void> paused_fut = paused.get_future();
        std::shared_future<void> release_fut = release.get_future().share();
        auto failing_backend = std::make_shared<PausedFailedMergeBackend>(paused, release_fut);

        auto h = IntegrationHarness::create(
            {.seal_threshold = 2, .durability = Durability::sync_on_write, .max_pending_merges = 2},
            false, failing_backend);
        ASSERT_TRUE(h.index->insert(make_vec(4, 1), 1).ok());
        ASSERT_TRUE(h.index->insert(make_vec(4, 2), 2).ok()); // Seal 1.
        ASSERT_TRUE(h.index->remove(1).ok());
        ASSERT_TRUE(h.index->insert(make_vec(4, 3), 3).ok());
        ASSERT_TRUE(h.index->insert(make_vec(4, 4), 4).ok()); // Seal 2 -> merge queued.
        ASSERT_TRUE(h.index->insert(make_vec(4, 5), 5).ok());

        std::thread merge_thread([&]() { EXPECT_TRUE(h.executor->run_next()); });
        PausedThreadGuard merge_guard(release, merge_thread);
        ASSERT_EQ(paused_fut.wait_for(std::chrono::seconds(10)), std::future_status::ready);

        h.wal->fail_next_flush();
        EXPECT_EQ(h.index->remove(2).code(), StatusCode::io_error);
        ASSERT_TRUE(h.index->is_poisoned());

        merge_guard.release_and_join();

        EXPECT_TRUE(h.index->is_poisoned());
        EXPECT_EQ(h.index->shutdown(true).code(), StatusCode::io_error);
        auto post_release_snap = h.index->snapshot();
        ASSERT_TRUE(post_release_snap.ok());
        EXPECT_EQ(tombstone_ids(post_release_snap.value()), (std::vector<VecId>{1}));
        EXPECT_EQ(total_live_count(post_release_snap.value()), 4U);
        EXPECT_EQ(live_ids_in(post_release_snap.value()), (std::vector<VecId>{2, 3, 4, 5}));
        EXPECT_EQ(h.index->cascade_metrics().committed_merges, 0U);
        EXPECT_EQ(h.index->cascade_metrics().aborted_merges, 1U);
    }
}

TEST(LsmTombstoneIntegrationTest, SingleWriterConcurrentReadersObserveCoherentSnapshots) {
    auto h = IntegrationHarness::create({.seal_threshold = 4,
                                         .backpressure = Backpressure::reject_inserts,
                                         .max_pending_merges = 4},
                                        true);

    std::atomic<bool> stop{false};
    std::atomic<bool> coherent{true};
    std::vector<std::thread> readers;
    ReaderJoinGuard reader_guard(stop, readers);
    readers.reserve(4);
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&]() {
            while (!stop.load(std::memory_order_acquire)) {
                auto snap_or = h.index->snapshot();
                if (!snap_or.ok() || !snap_or.value().tombstones) {
                    coherent.store(false, std::memory_order_relaxed);
                    return;
                }
                const LsmSnapshot& snap = snap_or.value();
                if (as_tombstone_snapshot(snap) == nullptr) {
                    coherent.store(false, std::memory_order_relaxed);
                    return;
                }
                std::set<VecId> sealed_seen;
                for (const auto& unit : snap.units) {
                    auto read_or = unit.segment->read();
                    if (!read_or.ok()) {
                        coherent.store(false, std::memory_order_relaxed);
                        return;
                    }
                    const VectorStore& vectors = read_or.value()->vectors();
                    std::uint64_t live = 0;
                    for (std::uint64_t r = 0; r < vectors.size(); ++r) {
                        const auto id_or = vectors.id(static_cast<RowId>(r));
                        if (!id_or.ok()) {
                            coherent.store(false, std::memory_order_relaxed);
                            return;
                        }
                        if (!unit.active && !sealed_seen.insert(id_or.value()).second) {
                            coherent.store(false, std::memory_order_relaxed);
                            return;
                        }
                        if (!snap.tombstones->contains(id_or.value())) {
                            ++live;
                        }
                    }
                    if (!unit.active) {
                        if (live != unit.live_vectors) {
                            coherent.store(false, std::memory_order_relaxed);
                            return;
                        }
                    } else if (live < unit.live_vectors || vectors.size() > 4U) {
                        // Active segment is mutable and snapshot() does not hold its read lock;
                        // rows may have been appended (up to seal_threshold) after snapshot().
                        coherent.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        });
    }

    for (VecId id = 1; id <= 80; ++id) {
        ASSERT_TRUE(h.index->insert(make_vec(4, static_cast<std::uint8_t>(id)), id).ok());
        if (id % 3 == 0) {
            ASSERT_TRUE(h.index->remove(id).ok());
        }
        if (id > 10 && id % 5 == 0) {
            const VecId target = id - 5;
            const Status del_st = h.index->remove(target);
            // Targets divisible by 3 were deleted earlier and may already be reclaimed by merge.
            if (target % 3 == 0) {
                ASSERT_TRUE(del_st.ok() || del_st.code() == StatusCode::not_found)
                    << del_st.message();
            } else {
                ASSERT_TRUE(del_st.ok()) << del_st.message();
            }
        }
    }

    reader_guard.stop_and_join();
    EXPECT_TRUE(coherent.load());
    EXPECT_FALSE(h.index->is_poisoned());
}

} // namespace
} // namespace vdb::lsm
