#include "cascade.hpp"
#include "lsm_index.hpp"
#include "manifest.hpp"
#include "merge.hpp"
#include "support/lsm_test_doubles.hpp"
#include "tombstones.hpp"

#include "vdb/lsm.hpp"

#include <benchmark/benchmark.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <vector>

namespace {

class BenchSegment final : public vdb::Segment {
  public:
    explicit BenchSegment(vdb::SegmentId id) : id_(id) {}
    vdb::SegmentId id() const noexcept override { return id_; }
    vdb::StatusOr<std::unique_ptr<vdb::SegmentRead>> read() const override {
        return vdb::Status{vdb::StatusCode::unimplemented, "bench stub"};
    }

  private:
    vdb::SegmentId id_;
};

void BM_QueryPlanAllocate(benchmark::State& state) {
    const auto unit_count = static_cast<std::size_t>(state.range(0));
    const auto budget = static_cast<std::uint32_t>(state.range(1));

    std::vector<vdb::LiveUnit> units;
    units.reserve(unit_count);
    std::size_t nonempty = 0;
    for (std::size_t i = 0; i < unit_count; ++i) {
        // Geometric level-like live vector counts with periodic empty units.
        const std::uint64_t live = (i % 7U == 5U) ? 0ULL : (std::uint64_t{64} << (i % 10U));
        if (live > 0ULL) {
            ++nonempty;
        }
        units.push_back(vdb::LiveUnit{
            .segment = std::make_shared<BenchSegment>(static_cast<vdb::SegmentId>(i + 1U)),
            .live_vectors = live,
            .level = static_cast<std::uint32_t>(i % 4U),
            .active = (i + 1U == unit_count),
        });
    }

    // Validate correctness before timing.
    const auto check = vdb::QueryPlan::allocate(units, vdb::SearchParams{.posting_budget = budget});
    if (!check.ok() || check.value().size() != nonempty) {
        state.SkipWithError("QueryPlan::allocate validation failed");
        return;
    }
    std::size_t total_postings = 0;
    std::size_t max_postings = 0;
    std::size_t total_beam = 0;
    for (const auto& a : check.value()) {
        total_postings += a.postings;
        max_postings = std::max(max_postings, a.postings);
        total_beam += a.beam;
    }
    const std::size_t expected_budget = std::max<std::size_t>(budget, nonempty);
    if (total_postings != expected_budget) {
        state.SkipWithError("QueryPlan::allocate budget sum mismatch");
        return;
    }

    for (auto _ : state) {
        (void)_;
        auto res = vdb::QueryPlan::allocate(units, vdb::SearchParams{.posting_budget = budget});
        benchmark::DoNotOptimize(res);
    }

    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(unit_count));
    state.counters["nonempty_units"] = static_cast<double>(nonempty);
    state.counters["effective_budget"] = static_cast<double>(total_postings);
    state.counters["max_postings"] = static_cast<double>(max_postings);
    state.counters["total_beam"] = static_cast<double>(total_beam);
}

void BM_CascadeWriteAmplification(benchmark::State& state) {
    const auto merge_factor = static_cast<std::uint32_t>(state.range(0));
    const auto seals = static_cast<std::uint64_t>(state.range(1));
    constexpr std::uint64_t seal_size = 256;

    // Exact architecture-doc summation for validation.
    std::uint64_t expected_rewrites = 0;
    std::uint64_t power = 1;
    while (power <= seals / merge_factor) {
        power *= merge_factor;
        expected_rewrites += (seals / power) * power * seal_size;
    }

    double last_wa = 0.0;
    std::uint64_t last_merges = 0;
    std::size_t last_live = 0;

    for (auto _ : state) {
        (void)_;
        auto cascade_or = vdb::lsm::Cascade::create(
            vdb::lsm::CascadeOptions{.merge_factor = merge_factor, .max_pending_jobs = 8});
        if (!cascade_or.ok()) {
            state.SkipWithError("Cascade::create failed");
            return;
        }
        vdb::lsm::Cascade cascade = std::move(cascade_or).value();
        vdb::SegmentId next_id = 1;
        for (std::uint64_t s = 0; s < seals; ++s) {
            if (!cascade.register_sealed(next_id++, seal_size).ok()) {
                state.SkipWithError("register_sealed failed");
                return;
            }
            while (true) {
                auto job_or = cascade.reserve_next_merge();
                if (!job_or.ok()) {
                    state.SkipWithError("reserve_next_merge failed");
                    return;
                }
                const auto& maybe_job = job_or.value();
                if (!maybe_job.has_value()) {
                    break;
                }
                const auto& job = *maybe_job;
                std::uint64_t merged = 0;
                for (const auto& entry : cascade.live_entries()) {
                    if (entry.reserved_by == job.job_id) {
                        merged += entry.vector_count;
                    }
                }
                if (!cascade
                         .commit_job(vdb::lsm::CommitRequest{job.job_id, next_id++,
                                                             job.output_level, merged})
                         .ok()) {
                    state.SkipWithError("commit_job failed");
                    return;
                }
            }
        }
        if (cascade.metrics().output_vectors_written != expected_rewrites) {
            state.SkipWithError("Cascade WA mismatch against exact summation");
            return;
        }
        last_wa = cascade.metrics().write_amplification();
        last_merges = cascade.metrics().committed_merges;
        last_live = cascade.total_live_segments();
        benchmark::DoNotOptimize(last_wa);
    }

    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(seals));
    state.counters["write_amp"] = last_wa;
    state.counters["merges"] = static_cast<double>(last_merges);
    state.counters["live_segments"] = static_cast<double>(last_live);
    state.counters["rewritten_vectors"] = static_cast<double>(expected_rewrites);
}

void BM_CoreLsmInsertAndMerge(benchmark::State& state) {
    const auto merge_factor = static_cast<std::uint32_t>(state.range(0));
    const auto max_pending = static_cast<std::uint32_t>(state.range(1));
    constexpr std::uint32_t dim = 32;
    constexpr std::uint64_t seal_threshold = 16;
    constexpr std::uint64_t total_inserts = 512;

    const std::vector<std::uint8_t> vec(dim, 7U);
    double last_wa = 0.0;
    std::uint64_t last_merges = 0;
    std::size_t last_live_units = 0;
    std::size_t peak_pending = 0;

    for (auto _ : state) {
        (void)_;
        vdb::Config cfg;
        cfg.dimension = dim;
        cfg.seal_threshold = seal_threshold;
        cfg.durability = vdb::Durability::explicit_flush;
        cfg.backpressure = vdb::Backpressure::reject_inserts;
        cfg.merge_factor = merge_factor;
        cfg.max_pending_merges = max_pending;

        auto wal = std::make_shared<vdb::lsm::test::FakeWal>();
        vdb::lsm::test::ManualExecutor bg(false);
        auto backend = std::make_shared<vdb::lsm::test::FakeMergeBackend>(dim);

        vdb::lsm::CoreLsmDependencies deps;
        deps.config = cfg;
        deps.active_factory =
            [&](vdb::SegmentId id) -> vdb::StatusOr<std::shared_ptr<vdb::MutableSegment>> {
            return std::shared_ptr<vdb::MutableSegment>(
                std::make_shared<vdb::lsm::test::FakeMutableSegment>(id, dim));
        };
        deps.wal = wal;
        deps.background_pool = &bg;
        deps.merge_backend = backend;

        auto index_or = vdb::lsm::CoreLsmIndex::create(std::move(deps));
        if (!index_or.ok()) {
            state.SkipWithError("CoreLsmIndex::create failed");
            return;
        }
        auto& index = *index_or.value();

        peak_pending = 0;
        for (vdb::VecId id = 1; id <= total_inserts; ++id) {
            while (index.pending_merge_count() >= max_pending) {
                if (!bg.run_next()) {
                    break;
                }
            }
            const auto st = index.insert(vec, id);
            if (!st.ok()) {
                state.SkipWithError("CoreLsmIndex::insert failed");
                return;
            }
            peak_pending = std::max(peak_pending, index.pending_merge_count());
        }
        (void)bg.run_all();

        const auto snap_or = index.snapshot();
        if (!snap_or.ok()) {
            state.SkipWithError("snapshot failed");
            return;
        }
        std::uint64_t live_sum = 0;
        std::size_t nonempty_units = 0;
        for (const auto& u : snap_or.value().units) {
            live_sum += u.live_vectors;
            if (u.live_vectors > 0U) {
                ++nonempty_units;
            }
        }
        if (live_sum != total_inserts) {
            state.SkipWithError("live vector count mismatch");
            return;
        }

        const auto metrics = index.cascade_metrics();
        last_wa = metrics.write_amplification();
        last_merges = metrics.committed_merges;
        last_live_units = nonempty_units;
        (void)index.shutdown(true);
    }

    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(total_inserts));
    state.counters["write_amp"] = last_wa;
    state.counters["merges"] = static_cast<double>(last_merges);
    state.counters["live_units"] = static_cast<double>(last_live_units);
    state.counters["peak_pending"] = static_cast<double>(peak_pending);
}

void BM_SnapshotAndQueryPlanScaling(benchmark::State& state) {
    const auto merge_factor = static_cast<std::uint32_t>(state.range(0));
    const auto seals = static_cast<std::uint64_t>(state.range(1));
    constexpr std::uint32_t dim = 32;
    constexpr std::uint64_t seal_threshold = 8;
    constexpr std::uint32_t query_budget = 64;

    vdb::Config cfg;
    cfg.dimension = dim;
    cfg.seal_threshold = seal_threshold;
    cfg.durability = vdb::Durability::explicit_flush;
    cfg.backpressure = vdb::Backpressure::reject_inserts;
    cfg.merge_factor = merge_factor;
    cfg.max_pending_merges = 8;

    auto wal = std::make_shared<vdb::lsm::test::FakeWal>();
    vdb::lsm::test::ManualExecutor bg(true);
    auto backend = std::make_shared<vdb::lsm::test::FakeMergeBackend>(dim);

    vdb::lsm::CoreLsmDependencies deps;
    deps.config = cfg;
    deps.active_factory =
        [&](vdb::SegmentId id) -> vdb::StatusOr<std::shared_ptr<vdb::MutableSegment>> {
        return std::shared_ptr<vdb::MutableSegment>(
            std::make_shared<vdb::lsm::test::FakeMutableSegment>(id, dim));
    };
    deps.wal = wal;
    deps.background_pool = &bg;
    deps.merge_backend = backend;

    auto index_or = vdb::lsm::CoreLsmIndex::create(std::move(deps));
    if (!index_or.ok()) {
        state.SkipWithError("CoreLsmIndex::create failed");
        return;
    }
    auto& index = *index_or.value();
    const std::vector<std::uint8_t> vec(dim, 3U);
    // Insert seals * seal_threshold + 3 so the active segment is also nonempty.
    const std::uint64_t total_vectors = seals * seal_threshold + 3U;
    for (vdb::VecId id = 1; id <= total_vectors; ++id) {
        if (!index.insert(vec, id).ok()) {
            state.SkipWithError("setup insert failed");
            return;
        }
    }

    std::size_t live_units = 0;
    std::size_t effective_budget = 0;
    std::size_t total_beam = 0;

    for (auto _ : state) {
        (void)_;
        auto snap_or = index.snapshot();
        if (!snap_or.ok()) {
            state.SkipWithError("snapshot failed");
            return;
        }
        auto plan_or = vdb::QueryPlan::allocate(snap_or.value().units,
                                                vdb::SearchParams{.posting_budget = query_budget});
        if (!plan_or.ok()) {
            state.SkipWithError("QueryPlan::allocate failed");
            return;
        }
        live_units = plan_or.value().size();
        effective_budget = 0;
        total_beam = 0;
        for (const auto& a : plan_or.value()) {
            effective_budget += a.postings;
            total_beam += a.beam;
        }
        benchmark::DoNotOptimize(effective_budget);
        benchmark::DoNotOptimize(total_beam);
    }

    (void)index.shutdown(true);
    state.counters["live_units"] = static_cast<double>(live_units);
    state.counters["effective_budget"] = static_cast<double>(effective_budget);
    state.counters["total_beam"] = static_cast<double>(total_beam);
}

void BM_CompositeMergeZeroCopy(benchmark::State& state) {
    const auto input_count = static_cast<std::size_t>(state.range(0));
    const auto rows_per_seg = static_cast<std::size_t>(state.range(1));
    constexpr std::uint32_t dim = 32;
    constexpr std::uint32_t stride = 32;

    std::vector<vdb::lsm::MergeInputSegment> inputs;
    inputs.reserve(input_count);
    vdb::lsm::TombstoneSet tombstones;
    vdb::VecId next_id = 1;
    for (std::size_t s = 0; s < input_count; ++s) {
        std::vector<vdb::lsm::test::StoredRow> rows(rows_per_seg);
        for (std::size_t r = 0; r < rows_per_seg; ++r) {
            rows[r].id = next_id++;
            rows[r].vec.assign(stride, static_cast<std::uint8_t>((r + s) & 0xFFU));
            if (r % 4U == 0U) {
                (void)tombstones.add(rows[r].id);
            }
        }
        auto seg = std::make_shared<vdb::lsm::test::FakeImmutableSegment>(
            static_cast<vdb::SegmentId>(s + 1U), dim, stride, std::move(rows));
        inputs.push_back(
            vdb::lsm::MergeInputSegment{seg, static_cast<vdb::SegmentId>(s + 1U), 0U});
    }
    auto tomb_snap = tombstones.snapshot().value();
    const std::size_t expected_surviving =
        input_count * (rows_per_seg - (rows_per_seg + 3U) / 4U);

    for (auto _ : state) {
        (void)_;
        auto view_or =
            vdb::lsm::CompositeMergeView::create(inputs, tomb_snap.get(), dim);
        if (!view_or.ok() || view_or.value().surviving_count != expected_surviving) {
            state.SkipWithError("CompositeMergeView validation failed");
            return;
        }
        benchmark::DoNotOptimize(view_or.value().vectors->size());
    }

    state.SetItemsProcessed(state.iterations() *
                            static_cast<std::int64_t>(input_count * rows_per_seg));
    state.counters["surviving_rows"] = static_cast<double>(expected_surviving);
}

void BM_GlobalManifestEncodeDecode(benchmark::State& state) {
    const auto seg_count = static_cast<std::size_t>(state.range(0));
    const auto tomb_count = static_cast<std::size_t>(state.range(1));

    vdb::lsm::TombstoneSet ts;
    for (std::size_t i = 1; i <= tomb_count; ++i) {
        (void)ts.add(static_cast<vdb::VecId>(i * 7U));
    }
    auto snap = ts.snapshot().value();

    vdb::lsm::GlobalManifest m;
    m.generation = 42U;
    m.config.dimension = 128;
    m.config.seal_threshold = 1000;
    m.config.durability = vdb::Durability::sync_on_write;
    m.config.backpressure = vdb::Backpressure::reject_inserts;
    m.next_segment_id = static_cast<vdb::SegmentId>(seg_count + 10U);
    m.wal_checkpoint_lsn = 5000U;
    m.wal_truncated_through = 4000U;
    m.tombstone_blob = vdb::lsm::TombstoneSet::serialize(*snap).value();
    for (std::size_t s = 1; s <= seg_count; ++s) {
        m.segments.push_back(vdb::lsm::GlobalSegmentEntry{
            .id = static_cast<vdb::SegmentId>(s),
            .level = static_cast<std::uint32_t>(s % 4U),
            .vector_count = 1000U,
            .live_vectors = 900U,
            .relative_dir = "segments/seg_" + std::to_string(s),
        });
    }

    auto verify_enc = vdb::lsm::encode_global_manifest(m);
    if (!verify_enc.ok() || !vdb::lsm::decode_global_manifest(verify_enc.value()).ok()) {
        state.SkipWithError("GlobalManifest round-trip validation failed");
        return;
    }

    std::size_t encoded_bytes = 0;
    for (auto _ : state) {
        (void)_;
        auto enc = vdb::lsm::encode_global_manifest(m);
        if (!enc.ok()) {
            state.SkipWithError("encode failed");
            return;
        }
        encoded_bytes = enc.value().size();
        auto dec = vdb::lsm::decode_global_manifest(enc.value());
        if (!dec.ok()) {
            state.SkipWithError("decode failed");
            return;
        }
        benchmark::DoNotOptimize(dec.value().generation);
    }

    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(encoded_bytes));
    state.counters["manifest_bytes"] = static_cast<double>(encoded_bytes);
}

// NOLINTBEGIN(bugprone-throwing-static-initialization)
BENCHMARK(BM_QueryPlanAllocate)
    ->ArgPair(4, 16)
    ->ArgPair(16, 64)
    ->ArgPair(64, 256)
    ->ArgPair(128, 64);

BENCHMARK(BM_CascadeWriteAmplification)
    ->ArgPair(2, 64)
    ->ArgPair(2, 256)
    ->ArgPair(3, 256)
    ->ArgPair(4, 256)
    ->ArgPair(8, 256);

BENCHMARK(BM_CoreLsmInsertAndMerge)->ArgPair(2, 1)->ArgPair(2, 4)->ArgPair(4, 2);

BENCHMARK(BM_SnapshotAndQueryPlanScaling)
    ->ArgPair(2, 31)
    ->ArgPair(4, 31)
    ->ArgPair(2, 127)
    ->ArgPair(4, 127);

BENCHMARK(BM_CompositeMergeZeroCopy)->ArgPair(2, 512)->ArgPair(4, 1024);

BENCHMARK(BM_GlobalManifestEncodeDecode)->ArgPair(16, 256)->ArgPair(64, 2048);
// NOLINTEND(bugprone-throwing-static-initialization)

} // namespace
