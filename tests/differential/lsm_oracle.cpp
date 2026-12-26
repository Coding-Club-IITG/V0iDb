#include "cascade.hpp"
#include "lsm_index.hpp"
#include "recovery.hpp"
#include "support/lsm_test_doubles.hpp"
#include "vacuum.hpp"

#include "vdb/lsm.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vdb::lsm::test {
namespace {

constexpr std::uint8_t kOpInsert = 1;
constexpr std::uint8_t kOpRemove = 2;
constexpr std::uint8_t kOpDrainOne = 3;
constexpr std::uint8_t kOpDrainAll = 4;
constexpr std::uint8_t kOpCheckpoint = 5;
constexpr std::uint8_t kOpVacuum = 6;
constexpr std::uint8_t kOpCrashReopen = 7;
constexpr std::uint32_t kWorkloadDim = 8;

std::uint64_t read_uint(std::istream& input, unsigned bytes) {
    std::uint64_t value = 0;
    for (unsigned i = 0; i < bytes; ++i) {
        const auto ch = input.get();
        if (ch == std::char_traits<char>::eof()) {
            throw std::runtime_error("truncated LSM oracle fixture");
        }
        value |= static_cast<std::uint64_t>(static_cast<unsigned char>(ch)) << (8U * i);
    }
    return value;
}

class IdOnlySegment final : public Segment {
  public:
    explicit IdOnlySegment(SegmentId id) : id_(id) {}
    SegmentId id() const noexcept override { return id_; }
    StatusOr<std::unique_ptr<SegmentRead>> read() const override {
        return Status{StatusCode::unimplemented, "id-only segment"};
    }

  private:
    SegmentId id_;
};

struct QueryPlanUnitSpec {
    SegmentId seg_id = 0;
    std::uint64_t live_vectors = 0;
    std::uint32_t level = 0;
    bool active = false;
};

struct ExpectedAlloc {
    std::uint64_t unit_index = 0;
    std::uint64_t postings = 0;
    std::uint64_t beam = 0;
};

struct QueryPlanCase {
    std::uint32_t budget = 0;
    bool expect_ok = true;
    std::vector<QueryPlanUnitSpec> units;
    std::vector<ExpectedAlloc> expected;
};

struct CascadeStepSpec {
    std::uint64_t rewritten = 0;
    std::uint64_t sealed_total = 0;
    std::uint32_t total_live = 0;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> levels;
};

struct CascadeTraceSpec {
    std::uint32_t merge_factor = 2;
    std::uint64_t seal_size = 1;
    std::vector<CascadeStepSpec> steps;
};

struct WorkloadOp {
    std::uint8_t kind = 0;
    VecId id = 0;
    std::uint8_t seed_byte = 0;
    std::uint8_t meta_len = 0;
    std::uint32_t vacuum_threshold_pct = 0;
    std::uint32_t query_budget = 0;
    std::uint32_t expected_sealed_count = 0;
    std::uint32_t expected_active_live = 0;
    std::vector<VecId> expected_live_ids;
    std::vector<VecId> expected_tombstone_ids;
    std::vector<ExpectedAlloc> expected_allocs;
};

struct WorkloadSpec {
    std::uint32_t merge_factor = 2;
    std::uint64_t seal_threshold = 4;
    std::uint32_t max_pending_merges = 4;
    std::vector<WorkloadOp> ops;
};

std::vector<std::uint8_t> deterministic_vector(const WorkloadOp& op) {
    std::vector<std::uint8_t> vec(kWorkloadDim, 0);
    for (std::uint32_t d = 0; d < kWorkloadDim; ++d) {
        vec[d] = static_cast<std::uint8_t>(
            (op.id + op.seed_byte + static_cast<std::uint64_t>(d) * 19ULL) & 0xFFULL);
    }
    return vec;
}

std::vector<std::byte> deterministic_metadata(const WorkloadOp& op) {
    std::vector<std::byte> meta(op.meta_len);
    for (std::uint8_t i = 0; i < op.meta_len; ++i) {
        meta[i] = static_cast<std::byte>((op.id * 7ULL + static_cast<std::uint64_t>(i) * 13ULL) &
                                         0xFFULL);
    }
    return meta;
}

class LsmOracleTest : public testing::Test {
  protected:
    void SetUp() override {
        std::ifstream input(VDB_LSM_ORACLE_FIXTURE, std::ios::binary);
        ASSERT_TRUE(input.is_open()) << "Cannot open " << VDB_LSM_ORACLE_FIXTURE;

        char tag[8]{};
        input.read(tag, 8);
        ASSERT_EQ(std::string(tag, 8), "VDBLSM02");
        ASSERT_EQ(read_uint(input, 8), 20261225ULL);

        const auto query_count = static_cast<std::uint32_t>(read_uint(input, 4));
        const auto cascade_count = static_cast<std::uint32_t>(read_uint(input, 4));
        const auto workload_count = static_cast<std::uint32_t>(read_uint(input, 4));
        const auto recovery_count = static_cast<std::uint32_t>(read_uint(input, 4));
        ASSERT_GT(query_count, 0U);
        ASSERT_GT(cascade_count, 0U);
        ASSERT_GT(workload_count, 0U);
        ASSERT_GT(recovery_count, 0U);

        query_cases_.reserve(query_count);
        for (std::uint32_t c = 0; c < query_count; ++c) {
            QueryPlanCase qcase;
            qcase.budget = static_cast<std::uint32_t>(read_uint(input, 4));
            const auto unit_count = static_cast<std::uint32_t>(read_uint(input, 4));
            qcase.expect_ok = read_uint(input, 1) != 0U;
            qcase.units.reserve(unit_count);
            for (std::uint32_t u = 0; u < unit_count; ++u) {
                QueryPlanUnitSpec spec;
                spec.seg_id = read_uint(input, 8);
                spec.live_vectors = read_uint(input, 8);
                spec.level = static_cast<std::uint32_t>(read_uint(input, 4));
                spec.active = read_uint(input, 1) != 0U;
                qcase.units.push_back(spec);
            }
            if (qcase.expect_ok) {
                const auto alloc_count = static_cast<std::uint32_t>(read_uint(input, 4));
                qcase.expected.reserve(alloc_count);
                for (std::uint32_t a = 0; a < alloc_count; ++a) {
                    ExpectedAlloc exp;
                    exp.unit_index = read_uint(input, 8);
                    exp.postings = read_uint(input, 8);
                    exp.beam = read_uint(input, 8);
                    qcase.expected.push_back(exp);
                }
            }
            query_cases_.push_back(std::move(qcase));
        }

        cascade_traces_.reserve(cascade_count);
        for (std::uint32_t t = 0; t < cascade_count; ++t) {
            CascadeTraceSpec trace;
            trace.merge_factor = static_cast<std::uint32_t>(read_uint(input, 4));
            trace.seal_size = read_uint(input, 8);
            const auto step_count = static_cast<std::uint32_t>(read_uint(input, 4));
            trace.steps.reserve(step_count);
            for (std::uint32_t s = 0; s < step_count; ++s) {
                CascadeStepSpec step;
                step.rewritten = read_uint(input, 8);
                step.sealed_total = read_uint(input, 8);
                step.total_live = static_cast<std::uint32_t>(read_uint(input, 4));
                const auto level_cnt = static_cast<std::uint32_t>(read_uint(input, 4));
                step.levels.reserve(level_cnt);
                for (std::uint32_t l = 0; l < level_cnt; ++l) {
                    const auto lvl = static_cast<std::uint32_t>(read_uint(input, 4));
                    const auto cnt = static_cast<std::uint32_t>(read_uint(input, 4));
                    step.levels.emplace_back(lvl, cnt);
                }
                trace.steps.push_back(std::move(step));
            }
            cascade_traces_.push_back(std::move(trace));
        }

        auto read_workloads = [&](std::uint32_t count, std::vector<WorkloadSpec>& out) {
            out.reserve(count);
            for (std::uint32_t w = 0; w < count; ++w) {
                WorkloadSpec wl;
                wl.merge_factor = static_cast<std::uint32_t>(read_uint(input, 4));
                wl.seal_threshold = read_uint(input, 8);
                wl.max_pending_merges = static_cast<std::uint32_t>(read_uint(input, 4));
                const auto op_count = static_cast<std::uint32_t>(read_uint(input, 4));
                wl.ops.reserve(op_count);
                for (std::uint32_t o = 0; o < op_count; ++o) {
                    WorkloadOp op;
                    op.kind = static_cast<std::uint8_t>(read_uint(input, 1));
                    if (op.kind == kOpInsert) {
                        op.id = read_uint(input, 8);
                        op.seed_byte = static_cast<std::uint8_t>(read_uint(input, 1));
                        op.meta_len = static_cast<std::uint8_t>(read_uint(input, 1));
                    } else if (op.kind == kOpRemove) {
                        op.id = read_uint(input, 8);
                    } else if (op.kind == kOpVacuum) {
                        op.vacuum_threshold_pct = static_cast<std::uint32_t>(read_uint(input, 4));
                    } else if (op.kind == kOpCheckpoint) {
                        op.query_budget = static_cast<std::uint32_t>(read_uint(input, 4));
                        const auto live_cnt = static_cast<std::uint32_t>(read_uint(input, 4));
                        const auto tomb_cnt = static_cast<std::uint32_t>(read_uint(input, 4));
                        op.expected_sealed_count = static_cast<std::uint32_t>(read_uint(input, 4));
                        op.expected_active_live = static_cast<std::uint32_t>(read_uint(input, 4));
                        const auto alloc_cnt = static_cast<std::uint32_t>(read_uint(input, 4));
                        op.expected_live_ids.reserve(live_cnt);
                        for (std::uint32_t i = 0; i < live_cnt; ++i) {
                            op.expected_live_ids.push_back(read_uint(input, 8));
                        }
                        op.expected_tombstone_ids.reserve(tomb_cnt);
                        for (std::uint32_t i = 0; i < tomb_cnt; ++i) {
                            op.expected_tombstone_ids.push_back(read_uint(input, 8));
                        }
                        op.expected_allocs.reserve(alloc_cnt);
                        for (std::uint32_t i = 0; i < alloc_cnt; ++i) {
                            ExpectedAlloc exp;
                            exp.unit_index = read_uint(input, 8);
                            exp.postings = read_uint(input, 8);
                            exp.beam = read_uint(input, 8);
                            op.expected_allocs.push_back(exp);
                        }
                    }
                    wl.ops.push_back(std::move(op));
                }
                out.push_back(std::move(wl));
            }
        };

        read_workloads(workload_count, workloads_);
        read_workloads(recovery_count, recovery_workloads_);

        ASSERT_EQ(input.peek(), std::char_traits<char>::eof());
    }

    using PayloadMap =
        std::unordered_map<VecId, std::pair<std::vector<std::uint8_t>, std::vector<std::byte>>>;

    void verify_checkpoint(CoreLsmIndex& index, const WorkloadOp& op, const PayloadMap& payloads) {
        auto snap_or = index.snapshot();
        ASSERT_TRUE(snap_or.ok()) << snap_or.status().message();
        const LsmSnapshot& snap = snap_or.value();
        ASSERT_NE(snap.tombstones, nullptr);

        std::uint32_t sealed_units = 0;
        std::uint32_t active_live = 0;
        std::vector<VecId> observed_live;
        std::vector<VecId> observed_tombstoned_physical;

        for (const auto& unit : snap.units) {
            if (unit.active) {
                active_live = static_cast<std::uint32_t>(unit.live_vectors);
            } else {
                ++sealed_units;
            }
            auto read_or = unit.segment->read();
            ASSERT_TRUE(read_or.ok()) << read_or.status().message();
            const auto& guard = read_or.value();
            const VectorStore& vectors = guard->vectors();
            const MetadataStore& metadata = guard->metadata();
            ASSERT_EQ(vectors.dimension(), kWorkloadDim);
            ASSERT_GE(vectors.stride(), kWorkloadDim);
            std::uint64_t unit_live = 0;
            for (std::uint64_t r = 0; r < vectors.size(); ++r) {
                const auto row = static_cast<RowId>(r);
                const auto id_or = vectors.id(row);
                ASSERT_TRUE(id_or.ok()) << id_or.status().message();
                const auto ext_id = id_or.value();
                if (snap.tombstones->contains(ext_id)) {
                    observed_tombstoned_physical.push_back(ext_id);
                    continue;
                }
                ++unit_live;
                observed_live.push_back(ext_id);

                const auto it = payloads.find(ext_id);
                ASSERT_NE(it, payloads.end());
                const auto view_or = vectors.at(row);
                ASSERT_TRUE(view_or.ok()) << view_or.status().message();
                const auto view = view_or.value();
                ASSERT_EQ(view.size(), vectors.stride());
                for (std::uint32_t d = 0; d < kWorkloadDim; ++d) {
                    EXPECT_EQ(view[d], it->second.first[d]);
                }
                for (std::uint32_t d = kWorkloadDim; d < vectors.stride(); ++d) {
                    EXPECT_EQ(view[d], 0U);
                }
                const auto meta_or = metadata.at(row);
                ASSERT_TRUE(meta_or.ok()) << meta_or.status().message();
                const auto meta_blob = meta_or.value();
                ASSERT_EQ(meta_blob.size(), it->second.second.size());
                EXPECT_TRUE(std::equal(meta_blob.begin(), meta_blob.end(),
                                       it->second.second.begin(), it->second.second.end()));
            }
            EXPECT_EQ(unit_live, unit.live_vectors);
        }

        EXPECT_EQ(sealed_units, op.expected_sealed_count);
        EXPECT_EQ(active_live, op.expected_active_live);

        std::sort(observed_live.begin(), observed_live.end());
        EXPECT_EQ(observed_live, op.expected_live_ids);

        std::sort(observed_tombstoned_physical.begin(), observed_tombstoned_physical.end());
        EXPECT_EQ(observed_tombstoned_physical, op.expected_tombstone_ids);

        for (const VecId dead : op.expected_tombstone_ids) {
            EXPECT_TRUE(snap.tombstones->contains(dead));
            EXPECT_EQ(index.metadata_copy(dead).status().code(), StatusCode::not_found);
        }

        const auto plan_or =
            QueryPlan::allocate(snap.units, SearchParams{.posting_budget = op.query_budget});
        ASSERT_TRUE(plan_or.ok()) << plan_or.status().message();
        const auto& allocs = plan_or.value();
        ASSERT_EQ(allocs.size(), op.expected_allocs.size());
        for (std::size_t a = 0; a < allocs.size(); ++a) {
            EXPECT_EQ(allocs[a].unit_index, op.expected_allocs[a].unit_index);
            EXPECT_EQ(allocs[a].postings, op.expected_allocs[a].postings);
            EXPECT_EQ(allocs[a].beam, op.expected_allocs[a].beam);
        }
    }

    void run_workload(const WorkloadSpec& wl, bool use_builder_backend) {
        Config cfg;
        cfg.dimension = kWorkloadDim;
        cfg.seal_threshold = wl.seal_threshold;
        cfg.durability = Durability::sync_on_write;
        cfg.backpressure = Backpressure::reject_inserts;
        cfg.merge_factor = wl.merge_factor;
        cfg.max_pending_merges = wl.max_pending_merges;

        auto wal = std::make_shared<FakeWal>();
        ManualExecutor fg(true);
        ManualExecutor bg(false);
        std::shared_ptr<MergeBackend> backend;
        if (use_builder_backend) {
            auto builder = std::make_shared<FakeSegmentBuilder>();
            backend = std::make_shared<BuilderMergeBackend>(cfg, std::move(builder), fg, bg);
        } else {
            backend = std::make_shared<FakeMergeBackend>(cfg.dimension);
        }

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

        PayloadMap payloads;

        for (std::size_t op_idx = 0; op_idx < wl.ops.size(); ++op_idx) {
            const auto& op = wl.ops[op_idx];
            SCOPED_TRACE("op_idx=" + std::to_string(op_idx) +
                         " backend=" + (use_builder_backend ? "builder" : "fake"));
            if (op.kind == kOpInsert) {
                auto vec = deterministic_vector(op);
                auto meta = deterministic_metadata(op);
                ASSERT_TRUE(index.insert(vec, op.id, meta).ok());
                payloads.emplace(op.id, std::make_pair(std::move(vec), std::move(meta)));
            } else if (op.kind == kOpRemove) {
                ASSERT_TRUE(index.remove(op.id).ok());
            } else if (op.kind == kOpDrainOne) {
                (void)bg.run_next();
            } else if (op.kind == kOpDrainAll) {
                (void)bg.run_all();
            } else if (op.kind == kOpCheckpoint) {
                verify_checkpoint(index, op, payloads);
            }
        }

        (void)bg.run_all();
        ASSERT_TRUE(index.shutdown(true).ok());
    }

    void run_recovery_workload(const WorkloadSpec& wl) {
        static std::atomic<std::uint64_t> dir_seq{0};
        const std::filesystem::path index_dir =
            std::filesystem::temp_directory_path() /
            ("vdb_lsm_oracle_rec_" + std::to_string(dir_seq.fetch_add(1U)));
        std::error_code ec;
        std::filesystem::remove_all(index_dir, ec);

        Config cfg;
        cfg.dimension = kWorkloadDim;
        cfg.seal_threshold = wl.seal_threshold;
        cfg.durability = Durability::sync_on_write;
        cfg.backpressure = Backpressure::reject_inserts;
        cfg.merge_factor = wl.merge_factor;
        cfg.max_pending_merges = wl.max_pending_merges;

        auto wal = std::make_shared<FakeWal>();
        ManualExecutor fg(true);
        ManualExecutor bg(true);
        auto builder = std::make_shared<FakeSegmentBuilder>();
        std::unordered_map<SegmentId, std::shared_ptr<const Segment>> segment_registry;

        auto active_factory = [&](SegmentId id) -> StatusOr<std::shared_ptr<MutableSegment>> {
            return std::shared_ptr<MutableSegment>(
                std::make_shared<FakeMutableSegment>(id, cfg.dimension));
        };
        auto seg_opener = [&](const std::filesystem::path&,
                              SegmentId id) -> StatusOr<std::shared_ptr<const Segment>> {
            const auto it = segment_registry.find(id);
            if (it == segment_registry.end()) {
                return Status{StatusCode::not_found, "missing segment in oracle registry"};
            }
            return it->second;
        };

        auto open_index = [&]() -> RecoveredIndex {
            RecoveryOptions ropts;
            ropts.index_dir = index_dir;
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
            EXPECT_TRUE(rec_or.ok()) << rec_or.status().message();
            return std::move(rec_or).value();
        };

        RecoveredIndex session = open_index();
        PayloadMap payloads;

        for (std::size_t op_idx = 0; op_idx < wl.ops.size(); ++op_idx) {
            const auto& op = wl.ops[op_idx];
            SCOPED_TRACE("recovery_op_idx=" + std::to_string(op_idx));
            if (op.kind == kOpInsert) {
                auto vec = deterministic_vector(op);
                auto meta = deterministic_metadata(op);
                ASSERT_TRUE(session.index->insert(vec, op.id, meta).ok());
                payloads.emplace(op.id, std::make_pair(std::move(vec), std::move(meta)));
            } else if (op.kind == kOpRemove) {
                ASSERT_TRUE(session.index->remove(op.id).ok());
            } else if (op.kind == kOpDrainOne) {
                (void)bg.run_next();
            } else if (op.kind == kOpDrainAll) {
                (void)bg.run_all();
            } else if (op.kind == kOpVacuum) {
                const VacuumPolicy policy{
                    .deletion_threshold = static_cast<double>(op.vacuum_threshold_pct) / 100.0,
                    .max_jobs_per_pass = 1U,
                };
                auto vac_or = run_vacuum_pass(*session.index, policy);
                ASSERT_TRUE(vac_or.ok()) << vac_or.status().message();
                (void)bg.run_all();
            } else if (op.kind == kOpCrashReopen) {
                const LsmSnapshot pre_crash = session.index->snapshot().value();
                for (const auto& u : pre_crash.units) {
                    if (!u.active) {
                        segment_registry[u.segment->id()] = u.segment;
                    }
                }
                ASSERT_TRUE(session.index->shutdown(true).ok());
                const std::size_t appends_before = wal->append_count();
                session = open_index();
                EXPECT_EQ(wal->append_count(), appends_before);
            } else if (op.kind == kOpCheckpoint) {
                verify_checkpoint(*session.index, op, payloads);
            }
        }

        ASSERT_TRUE(session.index->shutdown(true).ok());
        std::filesystem::remove_all(index_dir, ec);
    }

    std::vector<QueryPlanCase> query_cases_;
    std::vector<CascadeTraceSpec> cascade_traces_;
    std::vector<WorkloadSpec> workloads_;
    std::vector<WorkloadSpec> recovery_workloads_;
};

TEST_F(LsmOracleTest, QueryPlanMatchesPythonOracle) {
    for (std::size_t c = 0; c < query_cases_.size(); ++c) {
        const auto& qcase = query_cases_[c];
        SCOPED_TRACE("query_case=" + std::to_string(c) + " budget=" + std::to_string(qcase.budget));

        std::vector<LiveUnit> units;
        units.reserve(qcase.units.size());
        for (const auto& u : qcase.units) {
            units.push_back(LiveUnit{
                .segment = std::make_shared<IdOnlySegment>(u.seg_id),
                .live_vectors = u.live_vectors,
                .level = u.level,
                .active = u.active,
            });
        }

        const auto actual =
            QueryPlan::allocate(units, SearchParams{.posting_budget = qcase.budget});
        if (!qcase.expect_ok) {
            EXPECT_FALSE(actual.ok());
            EXPECT_EQ(actual.status().code(), StatusCode::invalid_argument);
            continue;
        }
        if constexpr (sizeof(std::size_t) < 8) {
            if (qcase.budget == std::numeric_limits<std::uint32_t>::max()) {
                continue;
            }
        }
        ASSERT_TRUE(actual.ok()) << actual.status().message();
        ASSERT_EQ(actual.value().size(), qcase.expected.size());
        for (std::size_t i = 0; i < qcase.expected.size(); ++i) {
            EXPECT_EQ(actual.value()[i].unit_index, qcase.expected[i].unit_index);
            EXPECT_EQ(actual.value()[i].postings, qcase.expected[i].postings);
            EXPECT_EQ(actual.value()[i].beam, qcase.expected[i].beam);
        }
    }
}

TEST_F(LsmOracleTest, CascadeAndExactWriteAmplificationMatchPythonOracle) {
    for (std::size_t t = 0; t < cascade_traces_.size(); ++t) {
        const auto& trace = cascade_traces_[t];
        SCOPED_TRACE("trace=" + std::to_string(t) + " T=" + std::to_string(trace.merge_factor));

        auto cascade_or = Cascade::create(CascadeOptions{
            .merge_factor = trace.merge_factor,
            .max_pending_jobs = 8,
        });
        ASSERT_TRUE(cascade_or.ok());
        Cascade cascade = std::move(cascade_or).value();

        SegmentId next_id = 1;
        for (std::size_t s = 0; s < trace.steps.size(); ++s) {
            ASSERT_TRUE(cascade.register_sealed(next_id++, trace.seal_size).ok());
            while (true) {
                auto job_or = cascade.reserve_next_merge();
                ASSERT_TRUE(job_or.ok());
                const auto& maybe_job = job_or.value();
                if (!maybe_job.has_value()) {
                    break;
                }
                const MergeJob& job = *maybe_job;
                std::uint64_t merged_vectors = 0;
                for (const auto& entry : cascade.live_entries()) {
                    if (entry.reserved_by == job.job_id) {
                        merged_vectors += entry.vector_count;
                    }
                }
                ASSERT_TRUE(cascade
                                .commit_job(CommitRequest{job.job_id, next_id++, job.output_level,
                                                          merged_vectors})
                                .ok());
            }

            const auto& step = trace.steps[s];
            EXPECT_EQ(cascade.metrics().output_vectors_written, step.rewritten);
            EXPECT_EQ(cascade.metrics().sealed_vectors, step.sealed_total);
            EXPECT_EQ(cascade.total_live_segments(), step.total_live);
            const double expected_wa =
                step.sealed_total == 0U
                    ? 0.0
                    : static_cast<double>(step.rewritten) / static_cast<double>(step.sealed_total);
            EXPECT_DOUBLE_EQ(cascade.metrics().write_amplification(), expected_wa);

            std::map<std::uint32_t, std::uint32_t> actual_levels;
            for (const auto& entry : cascade.live_entries()) {
                ++actual_levels[entry.level];
            }
            ASSERT_EQ(actual_levels.size(), step.levels.size());
            for (const auto& [lvl, cnt] : step.levels) {
                EXPECT_EQ(actual_levels[lvl], cnt);
            }
        }
    }
}

TEST_F(LsmOracleTest, WorkloadsMatchPythonOracleWithBothBackends) {
    for (std::size_t w = 0; w < workloads_.size(); ++w) {
        SCOPED_TRACE("workload=" + std::to_string(w));
        run_workload(workloads_[w], /*use_builder_backend=*/false);
        run_workload(workloads_[w], /*use_builder_backend=*/true);
    }
}

TEST_F(LsmOracleTest, CrashRecoveryAndVacuumMatchPythonOracle) {
    for (std::size_t w = 0; w < recovery_workloads_.size(); ++w) {
        SCOPED_TRACE("recovery_workload=" + std::to_string(w));
        run_recovery_workload(recovery_workloads_[w]);
    }
}

} // namespace
} // namespace vdb::lsm::test
