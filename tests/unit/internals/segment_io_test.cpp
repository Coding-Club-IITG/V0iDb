#include "segment_io.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <vector>

namespace vdb::segment_io {
namespace {

class SegmentIOValidationTest : public testing::Test {
  protected:
    // Four scalar vectors, padded to 32, split between two nonempty postings.
    std::vector<std::uint8_t> vectors = std::vector<std::uint8_t>(std::size_t{4} * 32, 0);
    std::vector<VecId> ids{100, 200, 300, 400};
    std::vector<std::uint64_t> owned_offsets{0, 2, 4};
    std::vector<RowId> owned{0, 1, 2, 3};
    std::vector<std::uint64_t> overlap_offsets{0, 1, 2};
    std::vector<RowId> overlap{2, 1};
    std::vector<float> distances{2.25F, 2.25F};
    std::vector<float> centroids = std::vector<float>(std::size_t{2} * 32, 0);
    std::vector<float> radii{0.5F, 0.5F};

    void SetUp() override {
        vectors[0] = 0;
        vectors[32] = 1;
        vectors[64] = 2;
        vectors[96] = 3;
        centroids[0] = 0.5F;
        centroids[32] = 2.5F;
    }

    // Construct fresh spans after mutations, since vector growth can invalidate spans.
    PostingDataView view(bool clustered = false) const {
        return {{vectors, 4, 1, 32},
                ids,
                {owned_offsets, owned},
                {overlap_offsets, overlap},
                distances,
                {centroids, 2, 1, 32},
                radii,
                clustered};
    }

    static void expect_invalid(const PostingDataView& input) {
        const auto status = validate_postings(input);
        EXPECT_EQ(status.code(), StatusCode::invalid_argument) << status.message();
    }
};

TEST_F(SegmentIOValidationTest, AcceptsClusteredAndInsertionOrderRows) {
    EXPECT_TRUE(validate_postings(view(true)).ok());
    owned = {0, 2, 1, 3};
    overlap = {1, 2};
    EXPECT_TRUE(validate_postings(view(false)).ok());
    expect_invalid(view(true));
}

TEST_F(SegmentIOValidationTest, AcceptsEmptyOverlapLists) {
    overlap_offsets = {0, 0, 0};
    overlap.clear();
    distances.clear();
    EXPECT_TRUE(validate_postings(view()).ok());
}

TEST_F(SegmentIOValidationTest, RejectsEmptySegmentsAndInvalidRowCounts) {
    auto input = view();
    input.vectors.rows = 0;
    expect_invalid(input);
    input = view();
    input.vectors.rows = std::uint64_t{1} << 32;
    expect_invalid(input);
    input = view();
    input.centroids.rows = 0;
    expect_invalid(input);
    input.centroids.rows = 5;
    expect_invalid(input);
}

TEST_F(SegmentIOValidationTest, RejectsInvalidMatrixShapesAndParallelCounts) {
    auto input = view();
    input.vectors.dimension = 0;
    expect_invalid(input);
    input = view();
    input.vectors.dimension = max_dimension + 1;
    expect_invalid(input);
    input = view();
    input.vectors.stride = 0;
    expect_invalid(input);
    input = view();
    input.vectors.stride = 64;
    expect_invalid(input);
    input = view();
    input.centroids.dimension = 2;
    expect_invalid(input);
    input = view();
    input.centroids.data = input.centroids.data.first(63);
    expect_invalid(input);
    input = view();
    input.ids = input.ids.first(3);
    expect_invalid(input);
    input = view();
    input.radii = input.radii.first(1);
    expect_invalid(input);
    input = view();
    input.overlap_distances = input.overlap_distances.first(1);
    expect_invalid(input);
}

TEST_F(SegmentIOValidationTest, RejectsMalformedOwnedAndOverlapOffsets) {
    const std::vector<std::vector<std::uint64_t>> cases{
        {},        {0, 4},    {1, 2, 4},
        {0, 5, 4}, {0, 2, 3}, {0, 2, std::numeric_limits<std::uint64_t>::max()}};
    for (const auto& offsets : cases) {
        SCOPED_TRACE(testing::PrintToString(offsets));
        owned_offsets = offsets;
        expect_invalid(view());
    }
    owned_offsets = {0, 2, 4};
    const std::vector<std::vector<std::uint64_t>> overlap_cases{
        {}, {0, 2}, {1, 1, 2}, {0, 3, 2}, {0, 1, 1}};
    for (const auto& offsets : overlap_cases) {
        SCOPED_TRACE(testing::PrintToString(offsets));
        overlap_offsets = offsets;
        expect_invalid(view());
    }
}

TEST_F(SegmentIOValidationTest, RejectsEmptyOwnedPosting) {
    owned_offsets = {0, 0, 4};
    expect_invalid(view());
}

TEST_F(SegmentIOValidationTest, RequiresSortedInRangeUniqueOwnership) {
    const std::vector<std::vector<RowId>> cases{
        {1, 0, 2, 3}, // Unsorted within a posting.
        {0, 0, 2, 3}, // Duplicate within a posting.
        {0, 1, 1, 3}, // Duplicate across postings.
        {0, 1, 2, 4}  // Out of range.
    };
    for (const auto& rows : cases) {
        SCOPED_TRACE(testing::PrintToString(rows));
        owned = rows;
        expect_invalid(view());
    }
    owned = {0, 1, 2};
    owned_offsets = {0, 2, 3};
    expect_invalid(view()); // Row 3 has no owner.
}

TEST_F(SegmentIOValidationTest, RejectsUnsortedDuplicateAndOutOfRangeOverlap) {
    overlap_offsets = {0, 2, 2};
    const std::vector<std::vector<RowId>> cases{{3, 2}, {2, 2}, {2, 4}};
    for (const auto& rows : cases) {
        SCOPED_TRACE(testing::PrintToString(rows));
        overlap = rows;
        expect_invalid(view());
    }
}

TEST_F(SegmentIOValidationTest, RejectsOverlapWithOwnRows) {
    overlap = {0, 1};
    expect_invalid(view());
    overlap = {2, 3};
    expect_invalid(view());
}

TEST_F(SegmentIOValidationTest, RejectsNonzeroVectorAndCentroidPadding) {
    vectors[31] = 1;
    expect_invalid(view());
    vectors[31] = 0;
    centroids[63] = 1;
    expect_invalid(view());
    // -0.0 compares equal to zero, but its sign bit is nonzero padding.
    centroids[63] = -0.0F;
    expect_invalid(view());
}

TEST_F(SegmentIOValidationTest, RejectsNonfiniteFloatsAndNegativeDistances) {
    for (const float value :
         {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
          -std::numeric_limits<float>::infinity()}) {
        centroids[0] = value;
        expect_invalid(view());
        centroids[0] = 0.5F;
        radii[0] = value;
        expect_invalid(view());
        radii[0] = 0.5F;
        distances[0] = value;
        expect_invalid(view());
        distances[0] = 2.25F;
    }
    radii[0] = -1;
    expect_invalid(view());
    radii[0] = 0.5F;
    distances[0] = -1;
    expect_invalid(view());
}

TEST_F(SegmentIOValidationTest, LeavesNumericalInvariantChecksToAudit) {
    // Finite but incorrect values remain structurally valid: audit recomputes them.
    centroids[0] = 100;
    radii[0] = 100;
    distances[0] = 100;
    EXPECT_TRUE(validate_postings(view()).ok());
}

} // namespace
} // namespace vdb::segment_io
