#include "insert.hpp"
#include "mutable_segment.hpp"
#include "support/inplace_support.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace vdb::inplace {
namespace {

TEST(InsertPlanTest, DoublePrecisionSeparatesCapacityFromGeometry) {
    ActiveState state(Params{.dimension = 1});
    state.postings.resize(2);
    state.postings[0].owned.resize(301);
    state.postings[1].owned.resize(300);
    const std::array candidates{Scored{0, 65536}, Scored{1, 65536}};
    const auto plan = plan_insert(state, candidates).value();
    EXPECT_EQ(plan.row.nearest, 0u);
    EXPECT_EQ(plan.row.d1, 65536);
    EXPECT_EQ(plan.row.owner, 1u);
    ASSERT_EQ(plan.row.overlap.size(), 1u);
    EXPECT_EQ(plan.row.overlap.front().posting, 0u);
    state.postings[0].owned.resize(300);
    EXPECT_EQ(plan_insert(state, candidates).value().row.owner, 0u);
}

TEST(InsertPlanTest, BoundaryInclusiveAndOverlapsSortedByPosting) {
    ActiveState state(Params{.dimension = 1});
    state.postings.resize(4);
    const float edge = state.overlap_factor();
    const std::array candidates{Scored{0, 1}, Scored{3, std::nextafter(edge, 0.0F)},
                                Scored{2, edge}, Scored{1, std::nextafter(edge, 2.0F)}};
    const auto plan = plan_insert(state, candidates).value();
    ASSERT_EQ(plan.row.overlap.size(), 2u);
    EXPECT_EQ(plan.row.overlap[0].posting, 2u);
    EXPECT_EQ(plan.row.overlap[0].distance, edge);
    EXPECT_EQ(plan.row.overlap[1].posting, 3u);
    const std::array zeros{Scored{0, 0}, Scored{1, 0}};
    EXPECT_EQ(plan_insert(state, zeros).value().row.overlap.size(), 1u);
    EXPECT_EQ(plan_insert(state, std::span{zeros}.first(1)).value().row.overlap.capacity(), 0u);
}

TEST(InsertPlanTest, DisplacedOwnerOutsideBoundaryUpdatesOnlyItsRadius) {
    ActiveState state(Params{.dimension = 1});
    test::bulk_load(state, {{0}, {0}, {0}}, {{0}, {0.03125F}}, {0, 0, 0});
    state.reserve_rows(4);
    const std::array input{std::uint8_t{0}};
    const std::array candidates{Scored{0, 0}, Scored{1, 1.0F / 1024}};
    auto plan = plan_insert(state, candidates).value();
    ASSERT_EQ(plan.row.owner, 1u);
    ASSERT_EQ(plan.row.overlap.size(), 1u);
    EXPECT_EQ(plan.row.overlap.front().posting, 0u);
    Counters counters;
    auto prepared = apply_row(state, input, std::move(plan), {}, counters);
    ASSERT_TRUE(prepared.ok());
    EXPECT_EQ(state.row_count(), 3u);
    prepared.value().publish(state, input, 3, counters);
    EXPECT_EQ(counters.displaced_vectors, 1u);
    EXPECT_EQ(state.postings[1].radius_sq, candidates[1].distance);
    EXPECT_EQ(state.postings[0].radius_sq, 0);
    EXPECT_TRUE(nearest_index_check(state).ok());
    EXPECT_EQ(test::compare_full(state), "");
}

TEST(InsertPlanTest, RejectsRepeatedMembershipBeforeReservingOrPublishing) {
    ActiveState state(Params{.dimension = 1});
    test::bulk_load(state, {{1}, {3}}, {{1}, {3}}, {0, 1});
    const std::array input{std::uint8_t{2}};
    const std::array candidates{Scored{0, 1}, Scored{1, 1}};
    auto plan = plan_insert(state, candidates).value();
    plan.row.overlap.push_back({1, 1});
    Counters counters;
    const auto before = test::state_hash(state);
    EXPECT_EQ(apply_row(state, input, std::move(plan), {}, counters).status().code(),
              StatusCode::internal);
    EXPECT_EQ(test::state_hash(state), before);
}

TEST(InsertRouting, RejectsInvalidRootAndTruncatedCentroidStorage) {
    ActiveState state(Params{.dimension = 1});
    test::bulk_load(state, {{1}, {8}}, {{1}, {8}}, {0, 1});
    const RoutingView view{state.hierarchy, state.posting_count()};
    const RoutingOptions options{RoutingMode::beam, 16};
    std::array<RoutingScratch, 1> slots;
    const auto root = state.hierarchy.root;
    state.hierarchy.root = state.hierarchy.leaf_of.front();
    EXPECT_EQ(prepare_scratch(view, options, slots).code(), StatusCode::internal);
    state.hierarchy.root = root;
    const auto original = state.hierarchy.snapshot;
    auto snapshot = std::make_shared<Hierarchy::Snapshot>();
    snapshot->views = original->views;
    snapshot->views.front().centroids.data = original->views.front().centroids.data.first(32);
    state.hierarchy.snapshot = snapshot;
    EXPECT_EQ(prepare_scratch(view, options, slots).code(), StatusCode::internal);
}

TEST(InsertRouting, RejectsBrokenResultsAndAcceptsOneCandidate) {
    EXPECT_EQ(validate_route({}, 2).code(), StatusCode::internal);
    const std::array good{Scored{0, 1}};
    EXPECT_TRUE(validate_route(good, 2).ok());
    const std::array bad{Scored{1, 0}, Scored{1, 1}};
    EXPECT_EQ(validate_route(bad, 2).code(), StatusCode::internal);
    const std::array invalid{Scored{2, 0}};
    EXPECT_EQ(validate_route(invalid, 2).code(), StatusCode::internal);
    const std::array unordered{Scored{1, 1}, Scored{0, 1}};
    EXPECT_EQ(validate_route(unordered, 2).code(), StatusCode::internal);
    const std::array nan{Scored{0, std::numeric_limits<float>::quiet_NaN()}};
    EXPECT_EQ(validate_route(nan, 2).code(), StatusCode::internal);
}

TEST(InsertRouting, InvalidChildCannotEscapeAsAValidOrStaleRoute) {
    ActiveState state(Params{.dimension = 1});
    test::bulk_load(state, {{1}, {8}}, {{1}, {8}}, {0, 1});
    const auto original = state.hierarchy.snapshot;
    auto snapshot = std::make_shared<Hierarchy::Snapshot>();
    snapshot->views = original->views;
    const std::array<NodeId, 2> children{0, 2};
    snapshot->views.back().owned_children.entries = children;
    RouteResult result;
    result.candidates.push_back({0, 0});
    Counters work;
    beam_descend({snapshot->views}, state.row(0), 16, result.candidates, work);
    EXPECT_TRUE(result.candidates.empty());
    EXPECT_EQ(work.centroid_distances, 1u);
}

TEST(InsertRouting, ReusesPaddedQueriesAndRoutesAgainstExportedLeaves) {
    ActiveState state(Params{.dimension = 1});
    test::bulk_load(state, {{1}, {8}}, {{1}, {8}}, {0, 1});
    const RoutingView view{state.hierarchy, state.posting_count()};
    std::array<RoutingScratch, 1> slots;
    RouteResult result;
    for (auto mode : {RoutingMode::beam, RoutingMode::exhaustive}) {
        const RoutingOptions options{mode, 16};
        ASSERT_TRUE(prepare_scratch(view, options, slots).ok());
        auto& slot = slots.front();
        std::fill(slot.query.begin(), slot.query.end(), std::uint8_t{255});
        const std::array input{std::uint8_t{7}};
        ASSERT_TRUE(route_row(view, input, options, slot, result).ok());
        ASSERT_EQ(result.candidates.size(), 2u);
        EXPECT_EQ(result.candidates[0].posting, 1u);
        EXPECT_EQ(result.candidates[0].distance, 1);
        EXPECT_EQ(result.candidates[1].distance, 36);
        EXPECT_TRUE(
            std::all_of(slot.query.begin() + 1, slot.query.end(), [](auto x) { return x == 0; }));
    }
}

// Let the tasks finish, then inject a scheduling error before publication.
class FailingPool final : public ThreadPool {
  public:
    std::size_t calls = 0;
    std::size_t fail_at = 0;
    bool throw_on_failure = false;

    Status parallel_for(std::size_t count, std::size_t grain, const ChunkTask& task) override {
        ++calls;
        if (auto s = serial_.parallel_for(count, grain, task); !s.ok()) {
            return s;
        }
        if (calls == fail_at) {
            if (throw_on_failure) {
                throw std::runtime_error("injected exception after join");
            }
            return {StatusCode::unavailable, "injected pool failure"};
        }
        return {};
    }
    StatusOr<std::future<Status>> submit(Task task) override {
        return serial_.submit(std::move(task));
    }
    std::size_t size() const noexcept override { return 1; }

  private:
    test::TestPool serial_{1};
};

TEST(InsertStage, JoinedWorkCountsEvenWhenRepairDispatchThrows) {
    ActiveState state(Params{.dimension = 1});
    test::bulk_load(state, {{0}, {2}, {4}, {9}}, {{1}, {9}}, {0, 0, 0, 1});
    const auto before = test::state_hash(state);
    for (const auto dispatch : {1u, 2u}) {
        SCOPED_TRACE(dispatch);
        FailingPool pool;
        SplitOptions options;
        options.repair.pool = &pool;
        SplitReport report;
        Counters failed;
        pool.fail_at = dispatch;
        ASSERT_EQ(split_and_repair(state, 0, options, report, failed).code(),
                  StatusCode::unavailable);
        Counters thrown;
        pool.calls = 0;
        pool.throw_on_failure = true;
        EXPECT_THROW((void)split_and_repair(state, 0, options, report, thrown), std::runtime_error);
        EXPECT_EQ(thrown.centroid_distances, failed.centroid_distances);
        EXPECT_EQ(thrown.repair_candidates, failed.repair_candidates);
        EXPECT_EQ(thrown.splits, 0u);
        EXPECT_EQ(state.split_counter, 0u);
        EXPECT_EQ(test::state_hash(state), before);
    }
}

TEST(InsertStage, DirectRepairHasNoPendingRow) {
    ActiveState state(Params{.dimension = 1});
    test::bulk_load(state, {{0}, {8}}, {{0}, {8}}, {0, 1});
    state.postings[0].nearest_of.clear();
    state.postings[1].nearest_of.clear();
    SplitEvent event;
    event.removed = event.child_a = 0;
    event.child_b = 1;
    event.old_owned = {0, 1};
    event.old_nearest_of = {0, 1, 2};
    RepairStats stats;
    Counters work;
    EXPECT_EQ(repair_after_split(state, event, {}, stats, work).code(),
              StatusCode::failed_precondition);
    EXPECT_EQ(work.centroid_distances, 0u);
    EXPECT_EQ(state.scratch_epoch, 0u);
}

TEST(InsertStage, ChildRepairFailureDiscardsParentAndPendingRow) {
    ActiveState state(Params{.dimension = 1, .target_size = 2, .split_threshold = 2});
    test::bulk_load(state, {{0}, {1}, {2}, {240}}, {{0}}, {0, 0, 0, 0});
    state.reserve_rows(5);
    const auto before = test::state_hash(state);
    const auto snapshot = state.hierarchy.snapshot;
    const std::array input{std::uint8_t{245}};
    const std::array candidates{Scored{0, 245 * 245}};
    FailingPool pool;
    pool.fail_at = 4; // Parent filter + rescore, then child filter + rescore.
    SplitOptions options;
    options.repair.pool = &pool;
    Counters counters;
    auto prepare = [&] {
        return apply_row(state, input, plan_insert(state, candidates).value(), options, counters);
    };
    auto failed = prepare();
    ASSERT_FALSE(failed.ok());
    EXPECT_EQ(failed.status().code(), StatusCode::unavailable);
    EXPECT_GT(counters.centroid_distances, 0u);
    EXPECT_EQ(counters.splits, 0u);
    EXPECT_EQ(state.split_counter, 0u);
    EXPECT_EQ(state.hierarchy.snapshot, snapshot);
    EXPECT_EQ(test::state_hash(state), before);

    auto retry = prepare();
    ASSERT_TRUE(retry.ok()) << retry.status().message();
    EXPECT_EQ(test::state_hash(state), before);
    EXPECT_EQ(state.hierarchy.snapshot, snapshot);
    retry.value().publish(state, input, 4, counters);
    EXPECT_EQ(counters.splits, 2u);
    EXPECT_EQ(state.row_count(), 5u);
    EXPECT_TRUE(hierarchy_check(state).ok());
    EXPECT_TRUE(nearest_index_check(state).ok());
    EXPECT_EQ(test::compare_full(state), "");
}

TEST(InsertStage, SoftCapChangesOnlyOnCommittedAttempts) {
    ActiveState state(Params{.dimension = 1});
    test::bulk_load(state,
                    std::vector<std::vector<std::uint8_t>>(450, std::vector<std::uint8_t>{0}),
                    {{0}}, std::vector<PostingId>(450, 0));
    state.reserve_rows(677);
    const auto snapshot = state.hierarchy.snapshot;
    const std::array input{std::uint8_t{0}};
    const std::array candidates{Scored{0, 0}};
    Counters counters;
    for (std::size_t n = 451; n <= 677; ++n) {
        auto prepared =
            apply_row(state, input, plan_insert(state, candidates).value(), {}, counters);
        ASSERT_TRUE(prepared.ok());
        EXPECT_EQ(state.row_count(), n - 1);
        prepared.value().publish(state, input, n, counters);
        EXPECT_EQ(state.split_counter, n < 677 ? 1u : 2u);
        EXPECT_EQ(state.postings.front().soft_cap_until, n < 677 ? 676u : 1015u);
    }
    EXPECT_EQ(state.hierarchy.snapshot, snapshot);
    EXPECT_EQ(counters.splits, 0u);
    EXPECT_EQ(test::check_consistency(state), "");
}

TEST(InsertStage, FailedRepairPreservesPrefixAndIdForRetry) {
    FailingPool pool;
    ExecutionContext execution{pool, pool};
    Config config{.dimension = 1,
                  .seal_threshold = 1000,
                  .durability = Durability::explicit_flush,
                  .backpressure = Backpressure::block_inserts};
    auto segment = create_mutable_segment(8, config, execution).value();
    Counters counters;
    const std::array input{std::uint8_t{255}};
    const std::array metadata{std::byte{42}};
    for (VecId id = 0; id < 450; ++id) {
        const std::array row{static_cast<std::uint8_t>(id % 2 ? 0 : 255)};
        ASSERT_TRUE(segment->insert(row, id, {}, counters).ok());
    }
    EXPECT_EQ(pool.calls, 0u);
    pool.fail_at = 2;
    const auto work = counters.centroid_distances;
    EXPECT_EQ(segment->insert(input, 450, metadata, counters).code(), StatusCode::unavailable);
    EXPECT_GT(counters.centroid_distances, work);
    EXPECT_EQ(counters.splits, 0u);
    {
        const auto read = segment->read().value();
        EXPECT_EQ(read->vectors().size(), 450u);
        EXPECT_EQ(read->posting_count(), 1u);
        EXPECT_EQ(read->metadata().encoding(), MetadataEncoding::none);
    }
    ASSERT_TRUE(segment->insert(input, 450, metadata, counters).ok());
    EXPECT_EQ(counters.splits, 1u);
    const auto read = segment->read().value();
    EXPECT_EQ(read->vectors().id(450).value(), 450u);
    EXPECT_TRUE(std::ranges::equal(read->metadata().at(450).value(), metadata));
}

TEST(InsertStage, LaterChunkRoutingErrorLeavesExactlyTheCommittedPrefix) {
    FailingPool pool;
    ExecutionContext execution{pool, pool};
    Config config{.dimension = 1,
                  .seal_threshold = 1100,
                  .durability = Durability::explicit_flush,
                  .backpressure = Backpressure::block_inserts};
    auto segment = create_mutable_segment(8, config, execution).value();
    Counters counters;
    counters.centroid_distances = 7;
    const std::array row{std::uint8_t{3}};
    ASSERT_TRUE(segment->insert(row, 0, {}, counters).ok());

    // Identical rows hit soft caps without submitting repair tasks.
    std::vector<VecId> ids(1025);
    std::vector<std::uint8_t> input(ids.size(), 3);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i] = i + 1;
    }
    pool.fail_at = 2;
    EXPECT_EQ(segment->insert_batch(input, ids, {}, counters).code(), StatusCode::unavailable);
    EXPECT_EQ(segment->read().value()->vectors().size(), 1025u);
    EXPECT_EQ(counters.centroid_distances, 7u + ids.size());
    EXPECT_EQ(segment->insert(row, 1024, {}, counters).code(), StatusCode::already_exists);
    ASSERT_TRUE(segment->insert(row, 1025, {}, counters).ok());
}

TEST(InsertStream, FiftyThousandRowsPreserveGeometryAndMirrors) {
    constexpr std::size_t count = 50000;
    constexpr std::uint32_t dim = 32;
    const auto data = test::make_data(test::DataKind::blobs, {count, dim}, 77);
    ActiveState state(Params{.dimension = dim});
    state.reserve_rows(count);
    SplitOptions options;
    options.repair.routing = {RoutingMode::beam, Baseline::assignment_probes};
    std::array<RoutingScratch, 1> scratch;
    RouteResult result;
    Counters counters;
    const auto first = VectorView(data).first(dim);
    auto seed = bootstrap_row(state, first);
    ASSERT_TRUE(seed.ok());
    seed.value().publish(state, first, 0, counters);
    for (std::size_t i = 1; i < count; ++i) {
        const auto input = VectorView(data).subspan(i * dim, dim);
        const RoutingView view{state.hierarchy, state.posting_count()};
        ASSERT_TRUE(prepare_scratch(view, options.repair.routing, scratch).ok());
        ASSERT_TRUE(route_row(view, input, options.repair.routing, scratch[0], result).ok());
        auto plan = plan_insert(state, result.candidates);
        ASSERT_TRUE(plan.ok());
        auto prepared = apply_row(state, input, std::move(plan).value(), options, counters);
        ASSERT_TRUE(prepared.ok()) << prepared.status().message();
        prepared.value().publish(state, input, i, counters);
    }
    EXPECT_EQ(state.row_count(), count);
    EXPECT_GT(counters.splits, 0u);
    EXPECT_TRUE(nearest_index_check(state).ok());
    EXPECT_TRUE(hierarchy_check(state).ok());
    EXPECT_EQ(test::check_consistency(state), "");
}

} // namespace
} // namespace vdb::inplace
