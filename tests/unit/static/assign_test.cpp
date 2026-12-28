#include "assign.hpp"
#include "static_clustering_test_support.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <span>
#include <vector>

namespace vdb::clustering {
namespace {

using test_support::TestPool;
using test_support::TestVectors;

struct FittingShape {
    std::size_t count;
    std::uint32_t dimension;
};

KMeansResult make_fitting(FittingShape shape) {
    KMeansResult fitting;
    fitting.dimension = shape.dimension;
    fitting.stride = ((shape.dimension + 31U) / 32U) * 32U;
    fitting.centroids.assign(shape.count * fitting.stride, 0.0F);
    fitting.cluster_counts.assign(shape.count, 300.0);
    return fitting;
}

class MockSelector final : public CandidateSelector {
  public:
    explicit MockSelector(std::vector<std::vector<routing::Candidate>> per_row,
                          std::size_t max_cands = 0)
        : per_row_(std::move(per_row)), max_cands_(max_cands) {
        if (max_cands_ == 0U) {
            for (const auto& row : per_row_) {
                max_cands_ = std::max(max_cands_, row.size());
            }
        }
    }

    [[nodiscard]] std::size_t max_candidates() const noexcept override { return max_cands_; }
    [[nodiscard]] std::size_t scratch_bytes() const noexcept override { return 0U; }

    [[nodiscard]] StatusOr<std::size_t> select(RowId row, VectorView /*query*/,
                                               std::span<routing::Candidate> out,
                                               std::span<std::byte> /*scratch*/,
                                               Counters& counters) const override {
        if (force_error.has_value()) {
            return force_error.value();
        }
        if (return_oversized) {
            return out.size() + 1U;
        }
        const auto& src = per_row_[row];
        if (src.size() > out.size()) {
            return Status(StatusCode::internal, "mock output buffer too small");
        }
        std::copy(src.begin(), src.end(), out.begin());
        counters.centroid_distances += src.size();
        return src.size();
    }

    std::optional<Status> force_error;
    bool return_oversized = false;

  private:
    std::vector<std::vector<routing::Candidate>> per_row_;
    std::size_t max_cands_;
};

void expect_valid_csr_invariants(const AssignmentResult& result, bool allow_empty_owned = true) {
    ASSERT_EQ(result.owners.size(), result.row_count);
    ASSERT_EQ(result.nearest.size(), result.row_count);
    ASSERT_EQ(result.d1.size(), result.row_count);
    ASSERT_EQ(result.d2.size(), result.row_count);
    ASSERT_EQ(result.retained_counts.size(), result.row_count);
    ASSERT_EQ(result.retained_candidates.size(), result.row_count * retained_candidate_count);
    ASSERT_EQ(result.owned_offsets.size(), result.posting_count + 1U);
    ASSERT_EQ(result.owned_entries.size(), result.row_count);
    ASSERT_EQ(result.overlap_offsets.size(), result.posting_count + 1U);
    ASSERT_EQ(result.overlap_rows.size(), result.overlap_distances.size());
    EXPECT_EQ(result.owned_offsets.front(), 0U);
    EXPECT_EQ(result.owned_offsets.back(), result.row_count);
    EXPECT_EQ(result.overlap_offsets.front(), 0U);
    EXPECT_EQ(result.overlap_offsets.back(), result.overlap_rows.size());

    std::vector<std::uint8_t> seen(result.row_count, 0U);
    for (std::size_t p = 0; p < result.posting_count; ++p) {
        const auto own_begin = static_cast<std::size_t>(result.owned_offsets[p]);
        const auto own_end = static_cast<std::size_t>(result.owned_offsets[p + 1U]);
        EXPECT_LE(own_begin, own_end);
        if (!allow_empty_owned) {
            EXPECT_LT(own_begin, own_end);
        }
        std::set<RowId> owned_set;
        for (std::size_t i = own_begin; i < own_end; ++i) {
            const RowId row = result.owned_entries[i];
            ASSERT_LT(row, result.row_count);
            if (i > own_begin) {
                EXPECT_GT(row, result.owned_entries[i - 1U]);
            }
            EXPECT_EQ(result.owners[row], static_cast<PostingId>(p));
            EXPECT_EQ(seen[row], 0U);
            seen[row] = 1U;
            owned_set.insert(row);
        }

        const auto ov_begin = static_cast<std::size_t>(result.overlap_offsets[p]);
        const auto ov_end = static_cast<std::size_t>(result.overlap_offsets[p + 1U]);
        EXPECT_LE(ov_begin, ov_end);
        for (std::size_t i = ov_begin; i < ov_end; ++i) {
            const RowId row = result.overlap_rows[i];
            ASSERT_LT(row, result.row_count);
            if (i > ov_begin) {
                EXPECT_GT(row, result.overlap_rows[i - 1U]);
            }
            EXPECT_EQ(owned_set.count(row), 0U);
            EXPECT_TRUE(std::isfinite(result.overlap_distances[i]));
            EXPECT_GE(result.overlap_distances[i], 0.0F);
        }
    }
    for (std::size_t row = 0; row < result.row_count; ++row) {
        EXPECT_EQ(seen[row], 1U);
    }
}

TEST(AssignTest, RejectsInvalidInputsAndOptions) {
    TestPool fg(1), bg(1);
    ExecutionContext exec{fg, bg};
    Counters counters;
    AssignOptions options;

    TestVectors empty(0, 4);
    auto fit = make_fitting({2, 4});
    EXPECT_FALSE(assign_vectors(empty, fit, options, exec, counters).ok());

    TestVectors vectors(2, 4);
    auto bad_dim = make_fitting({2, 8});
    EXPECT_FALSE(assign_vectors(vectors, bad_dim, options, exec, counters).ok());

    KMeansResult empty_fit;
    empty_fit.dimension = 4;
    empty_fit.stride = 32;
    EXPECT_FALSE(assign_vectors(vectors, empty_fit, options, exec, counters).ok());

    auto bad_pad = make_fitting({2, 4});
    bad_pad.centroids[4] = 1.0F;
    EXPECT_FALSE(assign_vectors(vectors, bad_pad, options, exec, counters).ok());

    auto bad_count = make_fitting({2, 4});
    bad_count.cluster_counts[0] = -1.0;
    EXPECT_FALSE(assign_vectors(vectors, bad_count, options, exec, counters).ok());

    auto nan_count = make_fitting({2, 4});
    nan_count.cluster_counts[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(assign_vectors(vectors, nan_count, options, exec, counters).ok());

    AssignOptions bad_opts = options;
    bad_opts.branching_factor = 1;
    EXPECT_FALSE(assign_vectors(vectors, fit, bad_opts, exec, counters).ok());

    bad_opts = options;
    bad_opts.probes = 0;
    EXPECT_FALSE(assign_vectors(vectors, fit, bad_opts, exec, counters).ok());

    bad_opts = options;
    bad_opts.target_posting_size = 0;
    EXPECT_FALSE(assign_vectors(vectors, fit, bad_opts, exec, counters).ok());

    bad_opts = options;
    bad_opts.capacity_weight = -0.1F;
    EXPECT_FALSE(assign_vectors(vectors, fit, bad_opts, exec, counters).ok());

    bad_opts = options;
    bad_opts.overlap_tolerance = -0.1F;
    EXPECT_FALSE(assign_vectors(vectors, fit, bad_opts, exec, counters).ok());

    bad_opts = options;
    bad_opts.overlap_tolerance = std::numeric_limits<float>::infinity();
    EXPECT_FALSE(assign_vectors(vectors, fit, bad_opts, exec, counters).ok());

    bad_opts = options;
    bad_opts.overlap_tolerance = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(assign_vectors(vectors, fit, bad_opts, exec, counters).ok());

    bad_opts = options;
    bad_opts.capacity_weight = std::numeric_limits<float>::infinity();
    EXPECT_FALSE(assign_vectors(vectors, fit, bad_opts, exec, counters).ok());

    auto huge_count = make_fitting({2, 4});
    huge_count.cluster_counts[0] = std::numeric_limits<double>::max();
    bad_opts = options;
    bad_opts.target_posting_size = 1;
    bad_opts.capacity_weight = 10.0F;
    EXPECT_FALSE(assign_vectors(vectors, huge_count, bad_opts, exec, counters).ok());

    // Zero max_candidates on selector.
    MockSelector zero_max({{}, {}}, 0);
    EXPECT_FALSE(assign_vectors(vectors, fit, options, zero_max, exec, counters).ok());

    // Vector read failure and invalid row shape/padding.
    vectors.fail_reads = true;
    auto read_err = assign_vectors(vectors, fit, options, exec, counters);
    ASSERT_FALSE(read_err.ok());
    EXPECT_EQ(read_err.status().code(), StatusCode::io_error);

    vectors.fail_reads = false;
    vectors.short_rows = true;
    EXPECT_FALSE(assign_vectors(vectors, fit, options, exec, counters).ok());

    vectors.short_rows = false;
    vectors.data[4] = 9;
    EXPECT_FALSE(assign_vectors(vectors, fit, options, exec, counters).ok());
}

TEST(AssignTest, RejectsInvalidSelectorOutputs) {
    TestVectors vectors(1, 4);
    auto fit = make_fitting({3, 4});
    AssignOptions options;
    TestPool fg(1), bg(1);
    ExecutionContext exec{fg, bg};
    Counters counters;

    MockSelector empty_sel({{}}, 4);
    EXPECT_EQ(assign_vectors(vectors, fit, options, empty_sel, exec, counters).status().code(),
              StatusCode::failed_precondition);

    MockSelector oob_sel({{{3, 1.0F}}}, 4);
    EXPECT_EQ(assign_vectors(vectors, fit, options, oob_sel, exec, counters).status().code(),
              StatusCode::failed_precondition);

    MockSelector neg_sel({{{0, -0.5F}}}, 4);
    EXPECT_EQ(assign_vectors(vectors, fit, options, neg_sel, exec, counters).status().code(),
              StatusCode::failed_precondition);

    MockSelector nan_sel({{{0, std::numeric_limits<float>::quiet_NaN()}}}, 4);
    EXPECT_EQ(assign_vectors(vectors, fit, options, nan_sel, exec, counters).status().code(),
              StatusCode::failed_precondition);

    MockSelector dup_sel({{{1, 2.0F}, {1, 2.0F}}}, 4);
    EXPECT_EQ(assign_vectors(vectors, fit, options, dup_sel, exec, counters).status().code(),
              StatusCode::failed_precondition);

    MockSelector oversized({{{0, 1.0F}}}, 4);
    oversized.return_oversized = true;
    EXPECT_EQ(assign_vectors(vectors, fit, options, oversized, exec, counters).status().code(),
              StatusCode::failed_precondition);
}

TEST(AssignTest, CapacityPenaltySeparatesOwnerFromNearestAndHandlesTies) {
    TestVectors vectors(2, 4);
    auto fit = make_fitting({3, 4});
    // Posting 0 has huge count (penalty = 0.25 * (1500 - 300) / 300 = +1.0).
    // Posting 1 has count 300 (penalty = 0.0).
    // Posting 2 has count 300 (penalty = 0.0).
    fit.cluster_counts = {1500.0, 300.0, 300.0};
    const auto frozen_before = fit.cluster_counts;

    // Row 0 (unsorted input from selector):
    //   p0: d=10.0, score=11.0 (nearest, NOT owner)
    //   p1: d=10.5, score=10.5 (tie with p2 -> p1 wins because 1 < 2!)
    //   p2: d=10.5, score=10.5
    // Overlap threshold = 1.44 * 10.0 = 14.4 -> p0 (10.0) and p2 (10.5) enter overlap; p1 is owner.
    // Row 1: exact geometric & score tie between p2 and p1 (both d=5.0, penalty 0.0).
    //   nearest = 1, owner = 1, p2 enters overlap.
    MockSelector selector({
        {{2, 10.5F}, {0, 10.0F}, {1, 10.5F}},
        {{2, 5.0F}, {1, 5.0F}},
    });
    AssignOptions options;
    TestPool fg(1), bg(2);
    ExecutionContext exec{fg, bg};
    Counters counters;

    auto res = assign_vectors(vectors, fit, options, selector, exec, counters);
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto& r = res.value();
    expect_valid_csr_invariants(r);

    EXPECT_EQ(fit.cluster_counts, frozen_before);
    EXPECT_EQ(r.owners, (std::vector<PostingId>{1, 1}));
    EXPECT_EQ(r.nearest, (std::vector<PostingId>{0, 1}));
    EXPECT_FLOAT_EQ(r.d1[0], 10.0F);
    EXPECT_FLOAT_EQ(r.d2[0], 10.5F);
    EXPECT_FLOAT_EQ(r.d1[1], 5.0F);
    EXPECT_FLOAT_EQ(r.d2[1], 5.0F);

    EXPECT_EQ(counters.boundary_checks, 2U);
    EXPECT_EQ(counters.boundary_misses, 1U);
    EXPECT_EQ(counters.retained_candidates_exhausted, 0U);
    EXPECT_EQ(counters.centroid_distances, 5U);

    // Retained order for row 0 must be (0, 10.0), (1, 10.5), (2, 10.5).
    const auto ret0 = r.retained_for(0);
    ASSERT_EQ(ret0.size(), 3U);
    EXPECT_EQ(ret0[0].posting, 0U);
    EXPECT_EQ(ret0[1].posting, 1U);
    EXPECT_EQ(ret0[2].posting, 2U);

    // Posting 0 overlap has row 0 (d=10.0). Posting 1 owns both rows, overlap empty.
    // Posting 2 overlap has row 0 (10.5) and row 1 (5.0).
    EXPECT_EQ(r.overlap_offsets, (std::vector<std::uint64_t>{0, 1, 1, 3}));
    EXPECT_EQ(r.overlap_rows, (std::vector<RowId>{0, 0, 1}));
    EXPECT_FLOAT_EQ(r.overlap_distances[0], 10.0F);
    EXPECT_FLOAT_EQ(r.overlap_distances[1], 10.5F);
    EXPECT_FLOAT_EQ(r.overlap_distances[2], 5.0F);
}

TEST(AssignTest, SingleCandidateLeavesD2InfiniteAndSkipsBoundaryCounters) {
    TestVectors vectors(1, 4);
    auto fit = make_fitting({1, 4});
    MockSelector selector({{{0, 3.25F}}});
    AssignOptions options;
    TestPool fg(1), bg(1);
    ExecutionContext exec{fg, bg};
    Counters counters;

    auto res = assign_vectors(vectors, fit, options, selector, exec, counters);
    ASSERT_TRUE(res.ok());
    const auto& r = res.value();
    expect_valid_csr_invariants(r, /*allow_empty_owned=*/false);
    EXPECT_EQ(r.owners[0], 0U);
    EXPECT_EQ(r.nearest[0], 0U);
    EXPECT_FLOAT_EQ(r.d1[0], 3.25F);
    EXPECT_TRUE(std::isinf(r.d2[0]) && r.d2[0] > 0.0F);
    EXPECT_EQ(r.retained_counts[0], 1U);
    EXPECT_EQ(counters.boundary_checks, 0U);
    EXPECT_EQ(counters.boundary_misses, 0U);
    EXPECT_EQ(counters.retained_candidates_exhausted, 0U);
    EXPECT_TRUE(r.overlap_rows.empty());
}

TEST(AssignTest, OverlapThresholdExactBoundaryAndZeroDistance) {
    TestVectors vectors(2, 4);
    auto fit = make_fitting({4, 4});
    // With delta = 0.2F, scale = (1.0 + static_cast<double>(0.2F))^2.
    const double factor = 1.0 + static_cast<double>(0.2F);
    const double exact_bound = factor * factor * 100.0;
    const auto just_in = static_cast<float>(exact_bound);
    const auto just_out = std::nextafter(just_in, std::numeric_limits<float>::infinity());
    ASSERT_LE(static_cast<double>(just_in), exact_bound);
    ASSERT_GT(static_cast<double>(just_out), exact_bound);

    MockSelector selector({
        {{0, 100.0F}, {1, just_in}, {2, just_out}},
        {{0, 0.0F}, {1, 0.0F}, {2, 1e-6F}},
    });
    AssignOptions options;
    TestPool fg(1), bg(1);
    ExecutionContext exec{fg, bg};
    Counters counters;

    auto res = assign_vectors(vectors, fit, options, selector, exec, counters);
    ASSERT_TRUE(res.ok());
    const auto& r = res.value();
    expect_valid_csr_invariants(r);

    // Row 0: posting 1 (just_in) overlaps; posting 2 (just_out) does not.
    // Row 1: posting 1 (0.0) overlaps; posting 2 (1e-6) does not (since d1 == 0).
    EXPECT_EQ(r.overlap_offsets, (std::vector<std::uint64_t>{0, 0, 2, 2, 2}));
    EXPECT_EQ(r.overlap_rows, (std::vector<RowId>{0, 1}));
    EXPECT_FLOAT_EQ(r.overlap_distances[0], just_in);
    EXPECT_FLOAT_EQ(r.overlap_distances[1], 0.0F);
}

TEST(AssignTest, TopEightRetentionExhaustionAndOwnerOutsideTopEight) {
    TestVectors vectors(4, 4);
    auto fit = make_fitting({10, 4});
    // Give posting 9 a very negative penalty relative to 0..8 so row 3 can pick posting 9
    // as owner even though posting 9 is the 10th nearest geometrically.
    fit.cluster_counts.assign(10, 100000.0);
    fit.cluster_counts[9] = 0.0;
    AssignOptions options;
    options.capacity_weight = 1.0F;
    options.target_posting_size = 100;
    // penalty(0..8) = 1.0 * (100000 - 100) / 100 = +999.0
    // penalty(9)    = 1.0 * (0 - 100) / 100 = -1.0 (gap = 1000.0)

    // Row 0: 8 candidates, all qualify -> NOT exhausted (selected_count == 8).
    std::vector<routing::Candidate> row0;
    row0.reserve(8);
    for (PostingId p = 0; p < 8; ++p) {
        row0.push_back({p, 10.0F + 0.1F * static_cast<float>(p)});
    }
    // Row 1: 9 candidates, 8th qualifies (10.7 <= 14.4) -> EXHAUSTED.
    auto row1 = row0;
    row1.push_back({8, 10.8F});
    // Row 2: 9 candidates, 8th exceeds threshold (15.0 > 14.4) -> NOT exhausted.
    std::vector<routing::Candidate> row2;
    row2.reserve(9);
    for (PostingId p = 0; p < 7; ++p) {
        row2.push_back({p, 10.0F + 0.1F * static_cast<float>(p)});
    }
    row2.push_back({7, 15.0F});
    row2.push_back({8, 16.0F});
    // Row 3: 10 candidates; posting 9 has d=100.0 (score=99.0 < 10.0+999.0=1009.0),
    // so owner == 9 (outside top 8!), nearest == 0, all top-8 qualify -> EXHAUSTED,
    // and posting 0..7 ALL enter overlap (since owner 9 is not among top 8!).
    std::vector<routing::Candidate> row3;
    row3.reserve(10);
    for (PostingId p = 0; p < 9; ++p) {
        row3.push_back({p, 10.0F + 0.1F * static_cast<float>(p)});
    }
    row3.push_back({9, 100.0F});

    MockSelector selector({row0, row1, row2, row3});
    TestPool fg(1), bg(2);
    ExecutionContext exec{fg, bg};
    Counters counters;

    auto res = assign_vectors(vectors, fit, options, selector, exec, counters);
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto& r = res.value();
    expect_valid_csr_invariants(r);

    EXPECT_EQ(r.retained_counts, (std::vector<std::uint8_t>{8, 8, 8, 8}));
    EXPECT_EQ(counters.retained_candidates_exhausted, 2U); // rows 1 and 3 only
    EXPECT_EQ(counters.boundary_checks, 4U);
    EXPECT_EQ(counters.boundary_misses, 1U); // row 3 only
    EXPECT_EQ(r.owners, (std::vector<PostingId>{0, 0, 0, 9}));
    EXPECT_EQ(r.nearest, (std::vector<PostingId>{0, 0, 0, 0}));

    // Row 1's 9th candidate (posting 8) must NOT be in overlap even though 10.8 <= 14.4.
    EXPECT_EQ(r.overlap_offsets[9] - r.overlap_offsets[8], 0U);
    // Row 3's owner (posting 9) must have empty overlap.
    EXPECT_EQ(r.overlap_offsets[10] - r.overlap_offsets[9], 0U);
    // Posting 0 gets row 3 in overlap (rows 0, 1, 2 are owned by posting 0).
    EXPECT_EQ(r.overlap_offsets[1] - r.overlap_offsets[0], 1U);
    EXPECT_EQ(r.overlap_rows[0], 3U);
}

TEST(AssignTest, DefaultCentroidIndexOverloadUsesRealKernels) {
    TestVectors vectors(12, 33);
    for (std::size_t row = 0; row < vectors.size(); ++row) {
        vectors.data[row * vectors.stride()] = static_cast<std::uint8_t>(row * 20);
        vectors.data[row * vectors.stride() + 32] = static_cast<std::uint8_t>(row % 3);
    }
    auto fit = make_fitting({6, 33});
    for (std::size_t c = 0; c < 6; ++c) {
        fit.centroids[c * fit.stride] = static_cast<float>(c * 40);
        fit.centroids[c * fit.stride + 32] = static_cast<float>(c % 3);
    }

    AssignOptions options;
    options.branching_factor = 2; // 3 parents -> exercises multi-parent CentroidIndex.
    options.probes = 2;
    options.seed = 123;
    TestPool fg(1), bg(2);
    ExecutionContext exec{fg, bg};
    Counters counters;

    auto res = assign_vectors(vectors, fit, options, exec, counters);
    ASSERT_TRUE(res.ok()) << res.status().message();
    expect_valid_csr_invariants(res.value());
    EXPECT_EQ(fg.calls, 0U);
    EXPECT_GT(counters.centroid_distances, 0U);

    // Mutate inputs after return to confirm AssignmentResult owns its storage.
    vectors.data.assign(vectors.data.size(), 255);
    fit.centroids.assign(fit.centroids.size(), 999.0F);
    EXPECT_EQ(res.value().row_count, 12U);
    EXPECT_EQ(res.value().posting_count, 6U);
}

TEST(AssignTest, ReportsLowestChunkFailureAndRetainsCompletedCounters) {
    TestVectors vectors(12288, 4); // 3 chunks of 4096
    auto fit = make_fitting({2, 4});
    vectors.failed_row = 5000;         // chunk 1 -> io_error
    vectors.second_failed_row = 10000; // chunk 2 -> not_found

    std::vector<std::vector<routing::Candidate>> per_row(12288, {{0, 1.0F}, {1, 2.0F}});
    MockSelector selector(std::move(per_row));
    AssignOptions options;
    TestPool fg(1), bg(3, /*reverse=*/true);
    ExecutionContext exec{fg, bg};
    Counters counters;

    auto failed = assign_vectors(vectors, fit, options, selector, exec, counters);
    ASSERT_FALSE(failed.ok());
    EXPECT_EQ(failed.status().code(), StatusCode::io_error);
    // Chunk 0 (4096 rows) completed and its distances/boundary checks were retained.
    EXPECT_GE(counters.centroid_distances, 4096U * 2U);
    EXPECT_GE(counters.boundary_checks, 4096U);

    // Scheduling failure.
    vectors.failed_row = invalid_posting;
    vectors.second_failed_row = invalid_posting;
    bg.fail_call = bg.calls + 1U;
    auto sched_err = assign_vectors(vectors, fit, options, selector, exec, counters);
    ASSERT_FALSE(sched_err.ok());
    EXPECT_EQ(sched_err.status().code(), StatusCode::unavailable);
}

TEST(AssignTest, DetectsCounterOverflowOnBuildAndReduction) {
    TestVectors vectors(1, 4);
    auto fit = make_fitting({2, 4});
    AssignOptions options;
    TestPool fg(1), bg(1);
    ExecutionContext exec{fg, bg};

    Counters build_overflow;
    build_overflow.centroid_distances = std::numeric_limits<std::uint64_t>::max();
    EXPECT_EQ(assign_vectors(vectors, fit, options, exec, build_overflow).status().code(),
              StatusCode::resource_exhausted);

    MockSelector selector({{{0, 1.0F}, {1, 2.0F}}});
    Counters reduce_overflow;
    reduce_overflow.centroid_distances = std::numeric_limits<std::uint64_t>::max() - 1U;
    EXPECT_EQ(
        assign_vectors(vectors, fit, options, selector, exec, reduce_overflow).status().code(),
        StatusCode::resource_exhausted);
}

TEST(AssignTest, RejectsNegativeZeroPaddingAndCanonicalizesNegativeZeroDistance) {
    TestVectors vectors(1, 4);
    auto fit = make_fitting({2, 4});
    AssignOptions options;
    TestPool fg(1), bg(1);
    ExecutionContext exec{fg, bg};
    Counters counters;

    // -0.0F in centroid padding must be rejected (matches segment_io::validate_postings).
    fit.centroids[4] = std::bit_cast<float>(std::uint32_t{0x80000000U});
    EXPECT_EQ(assign_vectors(vectors, fit, options, exec, counters).status().code(),
              StatusCode::invalid_argument);
    fit.centroids[4] = 0.0F;

    // Finite maximum penalty still picks the unpenalized posting cleanly.
    auto extreme_fit = make_fitting({2, 4});
    extreme_fit.cluster_counts = {std::numeric_limits<double>::max(), 0.0};
    AssignOptions extreme_opts = options;
    extreme_opts.target_posting_size = 1;
    extreme_opts.capacity_weight = 1.0F;
    MockSelector huge_dist({{{0, 1e38F}, {1, 1.0F}}});
    auto extreme_ok = assign_vectors(vectors, extreme_fit, extreme_opts, huge_dist, exec, counters);
    ASSERT_TRUE(extreme_ok.ok());
    EXPECT_EQ(extreme_ok.value().owners[0], 1U);

    // -0.0F candidate distance is canonicalized to +0.0F (positive zero bit pattern).
    const float neg_zero = std::bit_cast<float>(std::uint32_t{0x80000000U});
    MockSelector neg_zero_sel({{{0, neg_zero}, {1, neg_zero}}});
    auto nz_res = assign_vectors(vectors, fit, options, neg_zero_sel, exec, counters);
    ASSERT_TRUE(nz_res.ok()) << nz_res.status().message();
    const auto& r = nz_res.value();
    EXPECT_EQ(std::bit_cast<std::uint32_t>(r.d1[0]), 0U);
    EXPECT_EQ(std::bit_cast<std::uint32_t>(r.d2[0]), 0U);
    ASSERT_EQ(r.overlap_distances.size(), 1U);
    EXPECT_EQ(std::bit_cast<std::uint32_t>(r.overlap_distances[0]), 0U);
    for (const auto& c : r.retained_for(0)) {
        EXPECT_EQ(std::bit_cast<std::uint32_t>(c.distance), 0U);
    }
}

TEST(AssignTest, HandlesEdgeShapesIdenticalVectorsEmptyOwnedAndZeroPolicies) {
    TestPool fg(1), bg(4, /*reverse=*/true);
    ExecutionContext exec{fg, bg};

    // K == 1 via default CentroidIndex overload.
    {
        TestVectors vectors(5, 32);
        auto fit = make_fitting({1, 32});
        Counters counters;
        auto res = assign_vectors(vectors, fit, AssignOptions{}, exec, counters);
        ASSERT_TRUE(res.ok()) << res.status().message();
        expect_valid_csr_invariants(res.value(), /*allow_empty_owned=*/false);
        EXPECT_EQ(counters.boundary_checks, 0U);
        EXPECT_EQ(counters.boundary_misses, 0U);
        EXPECT_EQ(counters.retained_candidates_exhausted, 0U);
        EXPECT_EQ(counters.centroid_distances, 1U + 5U * 2U); // build(1) + 5*(parent(1)+leaf(1))
        for (std::size_t i = 0; i < 5; ++i) {
            EXPECT_TRUE(std::isinf(res.value().d2[i]));
        }
    }

    // K > N produces valid CSR with empty owned postings (deferred to Part 4).
    {
        TestVectors vectors(3, 31);
        auto fit = make_fitting({10, 31});
        AssignOptions options;
        options.branching_factor = 2;
        options.probes = 100; // > parent_count
        Counters counters;
        auto res = assign_vectors(vectors, fit, options, exec, counters);
        ASSERT_TRUE(res.ok()) << res.status().message();
        expect_valid_csr_invariants(res.value(), /*allow_empty_owned=*/true);
        // All vectors and centroids are identical -> owner & nearest are 0; 1..7 overlap.
        EXPECT_EQ(res.value().owners, (std::vector<PostingId>{0, 0, 0}));
        EXPECT_EQ(res.value().nearest, (std::vector<PostingId>{0, 0, 0}));
        EXPECT_EQ(res.value().owned_offsets[1], 3U);
        EXPECT_EQ(res.value().owned_offsets[10], 3U);
        EXPECT_EQ(counters.retained_candidates_exhausted, 3U); // 10 > 8 and 8th (0.0) <= 0.0
        EXPECT_EQ(counters.boundary_checks, 3U);
        EXPECT_EQ(counters.boundary_misses, 0U);
    }

    // Zero capacity_weight and zero overlap_tolerance -> pure geometric, no overlap except ties.
    {
        TestVectors vectors(4, 1);
        auto fit = make_fitting({4, 1});
        fit.cluster_counts = {10000.0, 1.0, 5000.0, 0.0};
        for (std::size_t i = 0; i < 4; ++i) {
            vectors.data[i * 32U] = static_cast<std::uint8_t>(i * 50U);
            fit.centroids[i * 32U] = static_cast<float>(i * 50U);
        }
        AssignOptions options;
        options.capacity_weight = 0.0F;
        options.overlap_tolerance = 0.0F;
        options.index_max_iterations = 0; // clamped to 1 inside CentroidIndex::build
        Counters counters;
        auto res = assign_vectors(vectors, fit, options, exec, counters);
        ASSERT_TRUE(res.ok()) << res.status().message();
        expect_valid_csr_invariants(res.value(), /*allow_empty_owned=*/false);
        EXPECT_EQ(res.value().owners, (std::vector<PostingId>{0, 1, 2, 3}));
        EXPECT_EQ(counters.boundary_misses, 0U);
        EXPECT_TRUE(res.value().overlap_rows.empty());
    }

    // max_dimension (33024) smoke test.
    {
        TestVectors vectors(2, max_dimension);
        vectors.data[max_dimension - 1U] = 255;
        auto fit = make_fitting({2, max_dimension});
        fit.centroids[fit.stride + max_dimension - 1U] = 255.0F;
        Counters counters;
        auto res = assign_vectors(vectors, fit, AssignOptions{}, exec, counters);
        ASSERT_TRUE(res.ok()) << res.status().message();
        expect_valid_csr_invariants(res.value(), /*allow_empty_owned=*/false);
        EXPECT_EQ(res.value().owners, (std::vector<PostingId>{1, 0}));
    }
}

TEST(AssignTest, DetectsBadPaddingInLaterChunkAndExactBuildCounterBoundary) {
    // Non-zero padding in row 4096 (chunk 1) must be caught.
    TestVectors vectors(4098, 4);
    vectors.data[4096U * vectors.stride() + 4U] = 7;
    auto fit = make_fitting({2, 4});
    TestPool fg(1), bg(2, /*reverse=*/true);
    ExecutionContext exec{fg, bg};
    Counters counters;
    EXPECT_EQ(assign_vectors(vectors, fit, AssignOptions{}, exec, counters).status().code(),
              StatusCode::invalid_argument);

    // Exact CentroidIndex::build() counter overflow boundary (p == 1 -> iters == 1, k * p == 4).
    TestVectors small(1, 4);
    auto fit4 = make_fitting({4, 4});
    AssignOptions opts;
    opts.branching_factor = 16; // p == 1
    opts.probes = 1;
    // build = 4, probe = parent(1) + leaves(4) = 5 -> total = 9 distances.
    Counters exact_ok;
    exact_ok.centroid_distances = std::numeric_limits<std::uint64_t>::max() - 9U;
    auto ok_res = assign_vectors(small, fit4, opts, exec, exact_ok);
    ASSERT_TRUE(ok_res.ok()) << ok_res.status().message();
    EXPECT_EQ(exact_ok.centroid_distances, std::numeric_limits<std::uint64_t>::max());

    Counters one_short;
    one_short.centroid_distances = std::numeric_limits<std::uint64_t>::max() - 3U;
    EXPECT_EQ(assign_vectors(small, fit4, opts, exec, one_short).status().code(),
              StatusCode::resource_exhausted);
}

} // namespace
} // namespace vdb::clustering
