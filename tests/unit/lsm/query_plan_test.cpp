#include "vdb/lsm.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace vdb::lsm {
namespace {

class StubSegment final : public Segment {
  public:
    explicit StubSegment(SegmentId id) : id_(id) {}
    SegmentId id() const noexcept override { return id_; }
    StatusOr<std::unique_ptr<SegmentRead>> read() const override {
        return Status{StatusCode::unimplemented, "stub segment does not support read"};
    }

  private:
    SegmentId id_;
};

LiveUnit make_unit(SegmentId id, std::uint64_t live_vectors, std::uint32_t level = 0,
                   bool active = false) {
    return LiveUnit{
        .segment = std::make_shared<StubSegment>(id),
        .live_vectors = live_vectors,
        .level = level,
        .active = active,
    };
}

std::size_t sum_postings(const std::vector<QueryAllocation>& allocs) {
    std::size_t total = 0;
    for (const auto& a : allocs) {
        total += a.postings;
    }
    return total;
}

std::size_t expected_beam(std::size_t postings) {
    return postings + (postings / 4U) + ((postings % 4U) != 0U ? 1U : 0U);
}

TEST(QueryPlanTest, RejectsZeroPostingBudget) {
    const std::vector<LiveUnit> units = {make_unit(1, 100, 0, true)};
    const auto res = QueryPlan::allocate(units, SearchParams{.posting_budget = 0});
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().code(), StatusCode::invalid_argument);
}

TEST(QueryPlanTest, RejectsNullSegmentOnNonemptyUnit) {
    const std::vector<LiveUnit> units = {
        LiveUnit{.segment = nullptr, .live_vectors = 10, .level = 0, .active = false},
    };
    const auto res = QueryPlan::allocate(units, SearchParams{.posting_budget = 8});
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().code(), StatusCode::invalid_argument);
}

TEST(QueryPlanTest, EmptyIndexReturnsEmptyAllocations) {
    const std::vector<LiveUnit> empty_units;
    const auto res = QueryPlan::allocate(empty_units, SearchParams{.posting_budget = 16});
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_TRUE(res.value().empty());
}

TEST(QueryPlanTest, AllEmptyUnitsReturnsEmptyAllocations) {
    const std::vector<LiveUnit> units = {
        make_unit(1, 0, 0, false),
        LiveUnit{.segment = nullptr, .live_vectors = 0, .level = 0, .active = true},
        make_unit(2, 0, 1, false),
    };
    const auto res = QueryPlan::allocate(units, SearchParams{.posting_budget = 16});
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_TRUE(res.value().empty());
}

TEST(QueryPlanTest, SingleActiveSegmentReceivesFullBudget) {
    const std::vector<LiveUnit> units = {make_unit(42, 500, 0, true)};
    const auto res = QueryPlan::allocate(units, SearchParams{.posting_budget = 16});
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().size(), 1U);
    EXPECT_EQ(res.value()[0].unit_index, 0U);
    EXPECT_EQ(res.value()[0].postings, 16U);
    EXPECT_EQ(res.value()[0].beam, 20U);
}

TEST(QueryPlanTest, InsufficientBudgetRaisesEffectiveBudgetToNonemptyCount) {
    const std::vector<LiveUnit> units = {
        make_unit(10, 1000, 1, false),
        make_unit(20, 0, 0, false),
        make_unit(30, 50, 0, false),
        make_unit(40, 250, 0, true),
    };
    const auto res = QueryPlan::allocate(units, SearchParams{.posting_budget = 1});
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().size(), 3U);

    EXPECT_EQ(res.value()[0].unit_index, 0U);
    EXPECT_EQ(res.value()[0].postings, 1U);
    EXPECT_EQ(res.value()[0].beam, 2U);

    EXPECT_EQ(res.value()[1].unit_index, 2U);
    EXPECT_EQ(res.value()[1].postings, 1U);
    EXPECT_EQ(res.value()[1].beam, 2U);

    EXPECT_EQ(res.value()[2].unit_index, 3U);
    EXPECT_EQ(res.value()[2].postings, 1U);
    EXPECT_EQ(res.value()[2].beam, 2U);
}

TEST(QueryPlanTest, ExactBudgetEqualsNonemptyCountAssignsOneEach) {
    const std::vector<LiveUnit> units = {
        make_unit(1, 5000, 2, false),
        make_unit(2, 1, 0, true),
    };
    const auto res = QueryPlan::allocate(units, SearchParams{.posting_budget = 2});
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().size(), 2U);
    EXPECT_EQ(res.value()[0].postings, 1U);
    EXPECT_EQ(res.value()[1].postings, 1U);
    EXPECT_EQ(res.value()[0].beam, 2U);
    EXPECT_EQ(res.value()[1].beam, 2U);
}

TEST(QueryPlanTest, SkipsEmptyUnitsAndPreservesOriginalUnitOrder) {
    // Remaining budget = 13 - 3 = 10, weights 1:3:6 => floor shares 1, 3, 6 -> postings 2, 4, 7.
    const std::vector<LiveUnit> units = {
        make_unit(100, 0, 0, false),  make_unit(50, 100, 1, false), make_unit(200, 0, 0, false),
        make_unit(10, 300, 2, false), make_unit(5, 600, 0, true),   make_unit(300, 0, 3, false),
    };
    const auto res = QueryPlan::allocate(units, SearchParams{.posting_budget = 13});
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().size(), 3U);

    EXPECT_EQ(res.value()[0].unit_index, 1U);
    EXPECT_EQ(res.value()[0].postings, 2U);
    EXPECT_EQ(res.value()[0].beam, 3U);

    EXPECT_EQ(res.value()[1].unit_index, 3U);
    EXPECT_EQ(res.value()[1].postings, 4U);
    EXPECT_EQ(res.value()[1].beam, 5U);

    EXPECT_EQ(res.value()[2].unit_index, 4U);
    EXPECT_EQ(res.value()[2].postings, 7U);
    EXPECT_EQ(res.value()[2].beam, 9U);
}

TEST(QueryPlanTest, LargestRemainderDistribution) {
    // 3 units with weights 1, 2, 7 (total 10). Budget 8 => 1 each + remaining 5.
    // Exact shares of 5: 0.5, 1.0, 3.5 -> floors 0, 1, 3 (sum 4), remainders 5, 0, 5 (mod 10).
    // Tie between unit 0 (seg id 30) and unit 2 (seg id 10) -> seg id 10 wins!
    const std::vector<LiveUnit> units = {
        make_unit(30, 1, 0, false),
        make_unit(20, 2, 1, false),
        make_unit(10, 7, 2, true),
    };
    const auto res = QueryPlan::allocate(units, SearchParams{.posting_budget = 8});
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().size(), 3U);
    EXPECT_EQ(sum_postings(res.value()), 8U);

    EXPECT_EQ(res.value()[0].unit_index, 0U);
    EXPECT_EQ(res.value()[0].postings, 1U);
    EXPECT_EQ(res.value()[1].unit_index, 1U);
    EXPECT_EQ(res.value()[1].postings, 2U);
    EXPECT_EQ(res.value()[2].unit_index, 2U);
    EXPECT_EQ(res.value()[2].postings, 5U);
}

TEST(QueryPlanTest, EqualRemaindersBreakTiesBySegmentIdRegardlessOfInputOrder) {
    // 4 equal-sized units, budget 6 => 1 each + remaining 2.
    // All 4 have exact remainder 2 (mod 4). Two smallest SegmentIds (3 and 7) get +1.
    const std::vector<LiveUnit> units = {
        make_unit(99, 100, 0, false),
        make_unit(7, 100, 1, false),
        make_unit(42, 100, 2, false),
        make_unit(3, 100, 0, true),
    };
    const auto res = QueryPlan::allocate(units, SearchParams{.posting_budget = 6});
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().size(), 4U);
    EXPECT_EQ(sum_postings(res.value()), 6U);

    // Order preserved: indices 0, 1, 2, 3.
    EXPECT_EQ(res.value()[0].unit_index, 0U);
    EXPECT_EQ(res.value()[0].postings, 1U); // seg 99
    EXPECT_EQ(res.value()[1].unit_index, 1U);
    EXPECT_EQ(res.value()[1].postings, 2U); // seg 7
    EXPECT_EQ(res.value()[2].unit_index, 2U);
    EXPECT_EQ(res.value()[2].postings, 1U); // seg 42
    EXPECT_EQ(res.value()[3].unit_index, 3U);
    EXPECT_EQ(res.value()[3].postings, 2U); // seg 3
}

TEST(QueryPlanTest, BeamWidthFormulaForSmallPostings) {
    const std::vector<LiveUnit> units = {make_unit(1, 10, 0, true)};
    const std::vector<std::pair<std::uint32_t, std::size_t>> cases = {
        {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 7}, {6, 8}, {7, 9}, {8, 10}, {9, 12}, {100, 125},
    };
    for (const auto& [budget, want_beam] : cases) {
        SCOPED_TRACE(budget);
        const auto res = QueryPlan::allocate(units, SearchParams{.posting_budget = budget});
        ASSERT_TRUE(res.ok()) << res.status().message();
        ASSERT_EQ(res.value().size(), 1U);
        EXPECT_EQ(res.value()[0].postings, budget);
        EXPECT_EQ(res.value()[0].beam, want_beam);
        EXPECT_EQ(res.value()[0].beam, expected_beam(res.value()[0].postings));
    }
}

TEST(QueryPlanTest, LargeCountsWhoseSumExceedsUint64MaxDoNotOverflow) {
    constexpr std::uint64_t big = std::numeric_limits<std::uint64_t>::max();
    // Total live = 3 * UINT64_MAX (exceeds uint64_t).
    // Budget 10 => 1 each + remaining 7 => floor 2 each, leftover 1 -> smallest SegmentId (5).
    const std::vector<LiveUnit> units = {
        make_unit(50, big, 0, false),
        make_unit(5, big, 1, false),
        make_unit(20, big, 2, false),
    };
    const auto res = QueryPlan::allocate(units, SearchParams{.posting_budget = 10});
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().size(), 3U);
    EXPECT_EQ(sum_postings(res.value()), 10U);

    EXPECT_EQ(res.value()[0].postings, 3U);
    EXPECT_EQ(res.value()[1].postings, 4U);
    EXPECT_EQ(res.value()[2].postings, 3U);
}

TEST(QueryPlanTest, AsymmetricLargeUint64CountsKeepExactRatios) {
    constexpr std::uint64_t max_u64 = std::numeric_limits<std::uint64_t>::max();
    // Unit 0: 1/4 of max_u64 (~2^62), Unit 1: 3/4 of max_u64 (~3*2^62), Unit 2: max_u64 (~4*2^62)
    // Exact weights: 1 * 2^62, 3 * 2^62, 4 * 2^62 (total = 8 * 2^62 = 2^65 > UINT64_MAX).
    constexpr std::uint64_t q = std::uint64_t{1} << 62U;
    const std::vector<LiveUnit> units = {
        make_unit(1, q, 0, false),
        make_unit(2, 3U * q, 1, false),
        make_unit(3, max_u64 - 3U, 2, false), // 4*q - 4
    };
    // Budget 19 => 1 each + remaining 16.
    // Shares:
    //   unit 0: 16 * q / (8*q - 4) = 2 + 8/(8q-4)
    //   unit 1: 48 * q / (8*q - 4) = 6 + 24/(8q-4)
    //   unit 2: 16 * (4q-4) / (8q-4) = (64q-64)/(8q-4) = 7 + (8q-36)/(8q-4) -> largest remainder!
    // Sum of floors = 2 + 6 + 7 = 15, leftover = 1 -> goes to unit 2!
    const auto res = QueryPlan::allocate(units, SearchParams{.posting_budget = 19});
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().size(), 3U);
    EXPECT_EQ(sum_postings(res.value()), 19U);

    EXPECT_EQ(res.value()[0].postings, 3U); // 1 + 2
    EXPECT_EQ(res.value()[1].postings, 7U); // 1 + 6
    EXPECT_EQ(res.value()[2].postings, 9U); // 1 + 7 + 1
}

TEST(QueryPlanTest, MaxUint32BudgetComputesBeamWithout32BitOverflow) {
    constexpr std::uint32_t max_budget = std::numeric_limits<std::uint32_t>::max();
    const std::vector<LiveUnit> units = {make_unit(1, 1, 0, true)};
    const auto res = QueryPlan::allocate(units, SearchParams{.posting_budget = max_budget});
    if constexpr (sizeof(std::size_t) >= 8) {
        ASSERT_TRUE(res.ok()) << res.status().message();
        ASSERT_EQ(res.value().size(), 1U);
        EXPECT_EQ(res.value()[0].postings, static_cast<std::size_t>(max_budget));
        // ceil(5 * 4294967295 / 4) = 4294967295 + 1073741824 = 5368709119.
        EXPECT_EQ(res.value()[0].beam, std::size_t{5368709119ULL});
    } else {
        ASSERT_FALSE(res.ok());
        EXPECT_EQ(res.status().code(), StatusCode::resource_exhausted);
    }
}

TEST(QueryPlanTest, MaxUint32BudgetAcrossMultipleHugeUnits) {
    constexpr std::uint32_t max_budget = std::numeric_limits<std::uint32_t>::max();
    constexpr std::uint64_t big = std::numeric_limits<std::uint64_t>::max();
    const std::vector<LiveUnit> units = {
        make_unit(2, big, 0, false),
        make_unit(1, big, 1, false),
    };
    const auto res = QueryPlan::allocate(units, SearchParams{.posting_budget = max_budget});
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().size(), 2U);
    EXPECT_EQ(sum_postings(res.value()), static_cast<std::size_t>(max_budget));
    // Budget is odd (2^32 - 1): remaining = 2^32 - 3 (odd), split equally -> tie goes to seg 1.
    EXPECT_EQ(res.value()[0].postings, std::size_t{2147483647ULL});
    EXPECT_EQ(res.value()[1].postings, std::size_t{2147483648ULL});
    EXPECT_EQ(res.value()[0].beam, expected_beam(res.value()[0].postings));
    EXPECT_EQ(res.value()[1].beam, expected_beam(res.value()[1].postings));
}

TEST(QueryPlanTest, DeterministicAcrossRepeatedInvocations) {
    const std::vector<LiveUnit> units = {
        make_unit(77, 13, 0, false), make_unit(3, 17, 0, false),  make_unit(19, 13, 1, false),
        make_unit(5, 0, 1, false),   make_unit(11, 29, 2, false), make_unit(2, 13, 0, true),
    };
    const auto first = QueryPlan::allocate(units, SearchParams{.posting_budget = 25});
    ASSERT_TRUE(first.ok()) << first.status().message();
    for (int iter = 0; iter < 5; ++iter) {
        const auto next = QueryPlan::allocate(units, SearchParams{.posting_budget = 25});
        ASSERT_TRUE(next.ok());
        ASSERT_EQ(next.value().size(), first.value().size());
        for (std::size_t i = 0; i < first.value().size(); ++i) {
            EXPECT_EQ(next.value()[i].unit_index, first.value()[i].unit_index);
            EXPECT_EQ(next.value()[i].postings, first.value()[i].postings);
            EXPECT_EQ(next.value()[i].beam, first.value()[i].beam);
        }
    }
}

TEST(QueryPlanTest, ExtremeRatioWithExactPowerOfTwo128Sum) {
    // 1 + UINT64_MAX == 2^64 (Uint128{hi=1, lo=0}), testing exact 128-bit power-of-two division.
    constexpr std::uint64_t max_u64 = std::numeric_limits<std::uint64_t>::max();
    const std::vector<LiveUnit> units = {
        make_unit(1, 1U, 0, true),
        make_unit(2, max_u64, 1, false),
    };
    const auto res = QueryPlan::allocate(units, SearchParams{.posting_budget = 12});
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().size(), 2U);
    EXPECT_EQ(sum_postings(res.value()), 12U);
    EXPECT_EQ(res.value()[0].postings, 1U);
    EXPECT_EQ(res.value()[1].postings, 11U);
}

} // namespace
} // namespace vdb::lsm
