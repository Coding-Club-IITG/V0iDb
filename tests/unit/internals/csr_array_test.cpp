#include "csr_array.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <vector>

namespace vdb {
namespace {

TEST(CsrArrayTest, ReturnsListsIncludingEmptyBoundaries) {
    auto result = CsrArray<RowId>::create({0, 0, 2, 2, 5, 5}, {2, 5, 1, 4, 7});
    ASSERT_TRUE(result.ok());
    const auto& csr = result.value();
    EXPECT_EQ(csr.list_count(), 5u);

    for (const auto index : {0u, 2u, 4u}) {
        auto list = csr.list(index);
        ASSERT_TRUE(list.ok());
        EXPECT_TRUE(list.value().empty());
    }

    auto first = csr.list(1);
    ASSERT_TRUE(first.ok());
    ASSERT_EQ(first.value().size(), 2u);
    EXPECT_EQ(first.value()[0], 2u);
    EXPECT_EQ(first.value()[1], 5u);

    auto second = csr.list(3);
    ASSERT_TRUE(second.ok());
    ASSERT_EQ(second.value().size(), 3u);
    EXPECT_EQ(second.value()[0], 1u);
    EXPECT_EQ(second.value()[1], 4u);
    EXPECT_EQ(second.value()[2], 7u);
}

TEST(CsrArrayTest, DistinguishesZeroListsFromOneEmptyList) {
    CsrArray<RowId> default_array;
    EXPECT_EQ(default_array.list_count(), 0u);
    ASSERT_EQ(default_array.view().offsets.size(), 1u);
    EXPECT_EQ(default_array.view().offsets[0], 0u);
    EXPECT_TRUE(default_array.view().entries.empty());

    auto zero = CsrArray<RowId>::create({0}, {});
    ASSERT_TRUE(zero.ok());
    EXPECT_EQ(zero.value().list_count(), 0u);

    auto one = CsrArray<RowId>::create({0, 0}, {});
    ASSERT_TRUE(one.ok());
    EXPECT_EQ(one.value().list_count(), 1u);
    auto list = one.value().list(0);
    ASSERT_TRUE(list.ok());
    EXPECT_TRUE(list.value().empty());
}

TEST(CsrArrayTest, RejectsInvalidOffsets) {
    // Each case breaks a structural invariant; none requires a large allocation.
    const std::vector<std::vector<std::uint64_t>> cases{
        {},           // No terminating offset.
        {1, 2},       // Nonzero first offset.
        {0, 2, 1, 2}, // Decreasing offsets, even with a valid end.
        {0, 1},       // Final offset below the entry count.
        {0, 3},       // Final offset above the entry count.
        {0, std::numeric_limits<std::uint64_t>::max()}};
    for (const auto& offsets : cases) {
        SCOPED_TRACE(::testing::PrintToString(offsets));
        auto result = CsrArray<RowId>::create(offsets, {2, 5});
        ASSERT_FALSE(result.ok());
        EXPECT_EQ(result.status().code(), StatusCode::invalid_argument);
    }
}

TEST(CsrArrayTest, RejectsOutOfRangeListIndices) {
    auto result = CsrArray<RowId>::create({0, 1}, {2});
    ASSERT_TRUE(result.ok());
    for (const auto index : {std::size_t{1}, std::numeric_limits<std::size_t>::max()}) {
        auto list = result.value().list(index);
        ASSERT_FALSE(list.ok());
        EXPECT_EQ(list.status().code(), StatusCode::not_found);
    }

    CsrArray<RowId> empty;
    auto list = empty.list(0);
    ASSERT_FALSE(list.ok());
    EXPECT_EQ(list.status().code(), StatusCode::not_found);
}

TEST(CsrArrayTest, ViewsAndListsBorrowTheSameStorage) {
    auto result = CsrArray<RowId>::create({0, 2, 3}, {2, 5, 7});
    ASSERT_TRUE(result.ok());
    const auto& csr = result.value();
    const CsrView<RowId> view = csr.view();
    const auto another_view = csr.view();
    EXPECT_EQ(view.offsets.data(), another_view.offsets.data());
    EXPECT_EQ(view.entries.data(), another_view.entries.data());

    auto list = csr.list(1);
    ASSERT_TRUE(list.ok());
    EXPECT_EQ(list.value().data(), view.entries.data() + 2);
}

TEST(CsrArrayTest, CopiesLvalueInputsIntoOwnedStorage) {
    std::vector<std::uint64_t> offsets{0, 1};
    std::vector<RowId> entries{9};
    auto result = CsrArray<RowId>::create(offsets, entries);
    ASSERT_TRUE(result.ok());

    offsets[1] = 0;
    entries[0] = 42;
    EXPECT_EQ(result.value().view().offsets[1], 1u);
    EXPECT_EQ(result.value().view().entries[0], 9u);
}

TEST(CsrArrayTest, PreservesOverlapRowsAndDistances) {
    auto result = CsrArray<OverlapEntry>::create({0, 2}, {{3, 1.25F}, {8, 2.5F}});
    ASSERT_TRUE(result.ok());
    auto list = result.value().list(0);
    ASSERT_TRUE(list.ok());
    ASSERT_EQ(list.value().size(), 2u);
    EXPECT_EQ(list.value()[0].row, 3u);
    EXPECT_FLOAT_EQ(list.value()[0].distance, 1.25F);
    EXPECT_EQ(list.value()[1].row, 8u);
    EXPECT_FLOAT_EQ(list.value()[1].distance, 2.5F);
}

TEST(CsrArrayTest, SupportsHierarchyNodeIds) {
    auto result = CsrArray<NodeId>::create({0, 2}, {4, 6});
    ASSERT_TRUE(result.ok());
    const CsrView<NodeId> view = result.value().view();
    ASSERT_EQ(view.entries.size(), 2u);
    EXPECT_EQ(view.entries[0], 4u);
    EXPECT_EQ(view.entries[1], 6u);
}

} // namespace
} // namespace vdb
