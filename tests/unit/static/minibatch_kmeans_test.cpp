#include "minibatch_kmeans.hpp"
#include "static_clustering_test_support.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace vdb::clustering {
namespace {

using test_support::TestPool;
using test_support::TestVectors;

struct CentroidShape {
    std::uint32_t dimension;
    std::size_t count;
};

KMeansResult make_centroids(CentroidShape shape) {
    KMeansResult result;
    result.dimension = shape.dimension;
    result.stride = ((shape.dimension + 31) / 32) * 32;
    result.centroids.assign(shape.count * result.stride, 0.0F);
    result.cluster_counts.assign(shape.count, 300.0);
    return result;
}

TEST(MiniBatchKMeansTest, InitializesOwnedPaddedCentroidsAndUniformCounts) {
    TestVectors vectors(7, 1);
    for (std::size_t row = 0; row < 7; ++row) {
        vectors.data[row * vectors.stride()] = static_cast<std::uint8_t>(row);
    }
    KMeansOptions options;
    options.centroid_count = 3;
    options.seed = 42;
    std::mt19937 random;
    auto result = detail::initialize_minibatch_kmeans(vectors, options, random);
    ASSERT_TRUE(result.ok());
    const auto& fit = result.value();
    ASSERT_EQ(fit.centroids.size(), 96u);
    EXPECT_EQ(fit.cluster_counts, (std::vector<double>{7.0 / 3, 7.0 / 3, 7.0 / 3}));
    EXPECT_LT(fit.centroids[0], fit.centroids[32]);
    EXPECT_LT(fit.centroids[32], fit.centroids[64]);
    for (std::size_t i = 0; i < fit.centroids.size(); ++i) {
        if (i % fit.stride != 0) {
            EXPECT_EQ(fit.centroids[i], 0.0F);
        }
    }
    vectors.data.assign(vectors.data.size(), 255);
    EXPECT_LT(fit.centroids[0], 7.0F); // Result owns its storage.
}

TEST(MiniBatchKMeansTest, AllowsMoreCentroidsThanRows) {
    TestVectors vectors(1, 1);
    vectors.data[0] = 17;
    KMeansOptions options;
    options.centroid_count = 3;
    std::mt19937 random;
    auto fit = detail::initialize_minibatch_kmeans(vectors, options, random);
    ASSERT_TRUE(fit.ok());
    EXPECT_EQ(fit.value().cluster_counts, (std::vector<double>{1.0 / 3, 1.0 / 3, 1.0 / 3}));
    for (const auto offset : {0u, 32u, 64u}) {
        EXPECT_EQ(fit.value().centroids[offset], 17.0F);
    }
}

TEST(MiniBatchKMeansTest, RejectsInvalidInitializationAndReadErrors) {
    TestVectors vectors(2, 1);
    KMeansOptions options;
    std::mt19937 random;
    EXPECT_FALSE(detail::initialize_minibatch_kmeans(vectors, options, random).ok());
    options.centroid_count = 1;
    options.batch_size = 0;
    EXPECT_FALSE(detail::initialize_minibatch_kmeans(vectors, options, random).ok());
    options.batch_size = 2;
    options.seed = std::uint64_t{1} << 32;
    EXPECT_FALSE(detail::initialize_minibatch_kmeans(vectors, options, random).ok());
    options.seed = 0;
    vectors.fail_reads = true;
    auto failure = detail::initialize_minibatch_kmeans(vectors, options, random);
    ASSERT_FALSE(failure.ok());
    EXPECT_EQ(failure.status().code(), StatusCode::io_error);
    TestVectors empty(0, 1);
    EXPECT_FALSE(detail::initialize_minibatch_kmeans(empty, options, random).ok());
}

TEST(MiniBatchKMeansTest, SamplesDistinctSortedRowsAndContinuesRandomState) {
    std::mt19937 first(42), second(42);
    for (int step = 0; step < 5; ++step) {
        auto a = detail::sample_minibatch_rows(97, 13, first);
        auto b = detail::sample_minibatch_rows(97, 13, second);
        ASSERT_TRUE(a.ok());
        ASSERT_TRUE(b.ok());
        EXPECT_EQ(a.value(), b.value());
        EXPECT_EQ(a.value().size(), 13u);
        EXPECT_TRUE(std::is_sorted(a.value().begin(), a.value().end()));
        EXPECT_EQ(std::adjacent_find(a.value().begin(), a.value().end()), a.value().end());
        EXPECT_LT(a.value().back(), 97u);
    }
    EXPECT_EQ(first, second);
    auto full = detail::sample_minibatch_rows(3, 100, first);
    ASSERT_TRUE(full.ok());
    EXPECT_EQ(full.value(), (std::vector<RowId>{0, 1, 2}));
}

TEST(MiniBatchKMeansTest, InvalidSamplingLeavesRandomStateUnchanged) {
    std::mt19937 random(42);
    const auto before = random;
    EXPECT_FALSE(detail::sample_minibatch_rows(0, 1, random).ok());
    EXPECT_FALSE(detail::sample_minibatch_rows(std::uint64_t{1} << 32, 1, random).ok());
    EXPECT_FALSE(detail::sample_minibatch_rows(1, 0, random).ok());
    EXPECT_EQ(random, before);
}

TEST(MiniBatchKMeansTest, CapacityPenaltyCanChooseANonNearestCentroid) {
    TestVectors vectors(2, 1);
    auto fit = make_centroids({1, 2});
    fit.centroids[32] = 0.25F;
    fit.cluster_counts = {1000.0, 0.0};
    const auto old_centroids = fit.centroids;
    const auto old_counts = fit.cluster_counts;
    TestPool foreground(1), background(4);
    ExecutionContext execution{foreground, background};
    Counters counters;
    counters.centroid_distances = 17;
    const std::vector<RowId> rows{0, 1};
    auto assigned = detail::assign_minibatch(vectors, rows, fit, execution, counters);
    ASSERT_TRUE(assigned.ok());
    EXPECT_EQ(assigned.value(), (std::vector<PostingId>{1, 1}));
    EXPECT_EQ(counters.centroid_distances, 21u);
    EXPECT_EQ(fit.centroids, old_centroids);
    EXPECT_EQ(fit.cluster_counts, old_counts);
    EXPECT_EQ(foreground.calls, 0u);
}

TEST(MiniBatchKMeansTest, TiesChooseLowestIdWithoutAHardCapacityLimit) {
    TestVectors vectors(2, 1);
    auto fit = make_centroids({1, 2});
    fit.cluster_counts = {1000, 1000};
    TestPool pool(2);
    ExecutionContext execution{pool, pool};
    Counters counters;
    const std::vector<RowId> rows{0, 1};
    auto assigned = detail::assign_minibatch(vectors, rows, fit, execution, counters);
    ASSERT_TRUE(assigned.ok());
    EXPECT_EQ(assigned.value(), (std::vector<PostingId>{0, 0}));
}

TEST(MiniBatchKMeansTest, RejectsInvalidFittingStateBeforeScheduling) {
    TestVectors vectors(1, 1);
    auto fit = make_centroids({1, 2});
    TestPool pool(2);
    ExecutionContext execution{pool, pool};
    Counters counters;
    const std::vector<RowId> rows{0};
    fit.cluster_counts[0] = -1;
    EXPECT_FALSE(detail::assign_minibatch(vectors, rows, fit, execution, counters).ok());
    fit.cluster_counts[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(detail::assign_minibatch(vectors, rows, fit, execution, counters).ok());
    fit.cluster_counts[0] = 300;
    fit.centroids[0] = std::numeric_limits<float>::infinity();
    EXPECT_FALSE(detail::assign_minibatch(vectors, rows, fit, execution, counters).ok());
    fit.centroids[0] = 0;
    fit.centroids[1] = 1; // Nonzero padding.
    EXPECT_FALSE(detail::assign_minibatch(vectors, rows, fit, execution, counters).ok());
    fit.centroids[1] = 0;
    fit.centroids.pop_back();
    EXPECT_FALSE(detail::assign_minibatch(vectors, rows, fit, execution, counters).ok());
    EXPECT_EQ(pool.calls, 0u);
    EXPECT_EQ(counters.centroid_distances, 0u);
}

TEST(MiniBatchKMeansTest, RejectsInvalidSampledRowsAndCounterOverflow) {
    TestVectors vectors(1, 1);
    auto fit = make_centroids({1, 1});
    TestPool pool(2);
    ExecutionContext execution{pool, pool};
    Counters counters;
    const std::vector<RowId> invalid{1}, valid{0};
    EXPECT_FALSE(detail::assign_minibatch(vectors, invalid, fit, execution, counters).ok());
    counters.centroid_distances = std::numeric_limits<std::uint64_t>::max();
    auto overflow = detail::assign_minibatch(vectors, valid, fit, execution, counters);
    ASSERT_FALSE(overflow.ok());
    EXPECT_EQ(overflow.status().code(), StatusCode::resource_exhausted);
    EXPECT_EQ(pool.calls, 0u);
}

TEST(MiniBatchKMeansTest, AssignmentJoinsChunksAndReturnsLowestChunkError) {
    TestVectors vectors(12289, 1);
    vectors.failed_row = 4097;
    vectors.second_failed_row = 8194;
    auto fit = make_centroids({1, 2});
    std::vector<RowId> rows(12289);
    std::iota(rows.begin(), rows.end(), RowId{0});
    for (const auto workers : {1u, 2u, 4u, 16u}) {
        TestPool pool(workers, true);
        ExecutionContext execution{pool, pool};
        Counters counters;
        auto result = detail::assign_minibatch(vectors, rows, fit, execution, counters);
        ASSERT_FALSE(result.ok());
        EXPECT_EQ(result.status().code(), StatusCode::io_error);
        EXPECT_EQ(counters.centroid_distances, 8200u);
    }
}

TEST(MiniBatchKMeansTest, UpdatesByCumulativeWeightAndPreservesUntouchedCentroids) {
    TestVectors vectors(4, 1);
    vectors.data[0] = 0;
    vectors.data[32] = 2;
    vectors.data[64] = 8;
    vectors.data[96] = 10;
    auto fit = make_centroids({1, 3});
    fit.centroids[64] = 77;
    const auto frozen = fit.cluster_counts;
    detail::KMeansUpdateState state;
    TestPool pool(4);
    ExecutionContext execution{pool, pool};
    const std::vector<RowId> rows{0, 1, 2, 3}, next{2, 3};
    const std::vector<PostingId> labels{0, 0, 1, 1}, next_labels{0, 0};
    auto first = detail::update_minibatch_centroids(vectors, rows, labels, fit, state, execution);
    ASSERT_TRUE(first.ok());
    EXPECT_EQ(first.value(), (std::vector<std::uint64_t>{2, 2, 0}));
    EXPECT_EQ(fit.centroids[0], 1.0F);
    EXPECT_EQ(fit.centroids[32], 9.0F);
    auto second =
        detail::update_minibatch_centroids(vectors, next, next_labels, fit, state, execution);
    ASSERT_TRUE(second.ok());
    EXPECT_EQ(fit.centroids[0], 5.0F);
    EXPECT_EQ(fit.centroids[32], 9.0F);
    EXPECT_EQ(fit.centroids[64], 77.0F);
    EXPECT_EQ(state.cumulative_counts, (std::vector<std::uint64_t>{4, 2, 0}));
    EXPECT_EQ(fit.cluster_counts, frozen);
}

TEST(MiniBatchKMeansTest, UpdateErrorsLeaveCentroidsAndCumulativeStateUnchanged) {
    TestVectors vectors(2, 1);
    auto fit = make_centroids({1, 2});
    const auto before = fit.centroids;
    const auto frozen = fit.cluster_counts;
    detail::KMeansUpdateState state;
    state.cumulative_counts = {7, 9};
    TestPool pool(4);
    ExecutionContext execution{pool, pool};
    const std::vector<RowId> rows{0, 1};
    const std::vector<PostingId> labels{0, 1};
    vectors.failed_row = 1;
    auto failed = detail::update_minibatch_centroids(vectors, rows, labels, fit, state, execution);
    ASSERT_FALSE(failed.ok());
    EXPECT_EQ(failed.status().code(), StatusCode::io_error);
    EXPECT_EQ(fit.centroids, before);
    EXPECT_EQ(fit.cluster_counts, frozen);
    EXPECT_EQ(state.cumulative_counts, (std::vector<std::uint64_t>{7, 9}));
    vectors.failed_row = invalid_posting;
    state.cumulative_counts[0] = std::numeric_limits<std::uint64_t>::max();
    auto overflow =
        detail::update_minibatch_centroids(vectors, rows, labels, fit, state, execution);
    ASSERT_FALSE(overflow.ok());
    EXPECT_EQ(overflow.status().code(), StatusCode::resource_exhausted);
    EXPECT_EQ(fit.centroids, before);
    EXPECT_EQ(state.cumulative_counts[0], std::numeric_limits<std::uint64_t>::max());
}

TEST(MiniBatchKMeansTest, EmptyBatchesDoNotScheduleOrMutateState) {
    TestVectors vectors(1, 1);
    auto fit = make_centroids({1, 2});
    detail::KMeansUpdateState state;
    TestPool pool(2);
    ExecutionContext execution{pool, pool};
    Counters counters;
    auto assigned = detail::assign_minibatch(vectors, {}, fit, execution, counters);
    auto updated = detail::update_minibatch_centroids(vectors, {}, {}, fit, state, execution);
    ASSERT_TRUE(assigned.ok());
    ASSERT_TRUE(updated.ok());
    EXPECT_TRUE(assigned.value().empty());
    EXPECT_EQ(updated.value(), (std::vector<std::uint64_t>{0, 0}));
    EXPECT_TRUE(state.cumulative_counts.empty());
    EXPECT_EQ(pool.calls, 0u);
}

TEST(MiniBatchKMeansTest, FreezesForSampledEpochAndReturnsBlendedCounts) {
    TestVectors vectors(5, 1); // All equal: the penalty alone determines ownership.
    KMeansOptions options;
    options.centroid_count = 2;
    options.batch_size = 2; // Three batches/epoch: six samples, scaled back to N=5.
    for (const auto steps : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u}) {
        SCOPED_TRACE(steps);
        options.max_iterations = steps;
        TestPool pool(4, true);
        ExecutionContext execution{pool, pool};
        Counters counters;
        auto result = fit_minibatch_kmeans(vectors, options, execution, counters);
        ASSERT_TRUE(result.ok());
        const auto actual_steps = steps == 0 ? 3u : steps;
        const std::vector<double> expected = actual_steps < 3   ? std::vector<double>{2.5, 2.5}
                                             : actual_steps < 6 ? std::vector<double>{3.125, 1.875}
                                             : actual_steps < 9
                                                 ? std::vector<double>{2.34375, 2.65625}
                                                 : std::vector<double>{3.0078125, 1.9921875};
        EXPECT_EQ(result.value().cluster_counts, expected);
        EXPECT_EQ(counters.centroid_distances, actual_steps * 4u);
        EXPECT_EQ(pool.calls, actual_steps * 2u); // No extra full-dataset assignment.
    }
}

TEST(MiniBatchKMeansTest, EpochsRunCompletePassesOnlyWithoutAStepLimit) {
    TestVectors vectors(5, 1);
    KMeansOptions options;
    options.centroid_count = 2;
    options.batch_size = 2; // Three batches per epoch, two calls per batch.
    options.epochs = 3;
    for (const auto steps : {0u, 1u}) {
        options.max_iterations = steps;
        TestPool pool(2);
        ExecutionContext execution{pool, pool};
        Counters counters;
        ASSERT_TRUE(fit_minibatch_kmeans(vectors, options, execution, counters).ok());
        EXPECT_EQ(pool.calls, steps == 0 ? 18u : 2u);
    }
}

TEST(MiniBatchKMeansTest, RejectsInvalidCapacityOptions) {
    TestVectors vectors(5, 1);
    TestPool pool(2);
    ExecutionContext execution{pool, pool};
    Counters counters;
    const auto rejected = [&](auto change) {
        KMeansOptions options;
        options.centroid_count = 2;
        change(options);
        return fit_minibatch_kmeans(vectors, options, execution, counters).status().code() ==
               StatusCode::invalid_argument;
    };
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(rejected([](KMeansOptions& o) { o.epochs = 0; }));
    EXPECT_TRUE(rejected([](KMeansOptions& o) { o.capacity_weight = -1.0; }));
    EXPECT_TRUE(rejected([](KMeansOptions& o) { o.capacity_weight = nan; }));
    EXPECT_TRUE(rejected([](KMeansOptions& o) { o.count_blend = 0.0; }));
    EXPECT_TRUE(rejected([](KMeansOptions& o) { o.count_blend = 1.5; }));
    EXPECT_TRUE(rejected([](KMeansOptions& o) { o.count_blend = nan; }));
    EXPECT_EQ(pool.calls, 0u);
}

TEST(MiniBatchKMeansTest, CapacityWeightScalesWithSpreadAndIgnoresOffsets) {
    for (const auto offset : {0u, 100u}) {
        TestVectors vectors(5000, 2);
        for (std::size_t row = 0; row < 5000; ++row) {
            vectors.data[row * vectors.stride()] =
                static_cast<std::uint8_t>(offset + (row % 2 == 0 ? 0u : 20u));
            vectors.data[row * vectors.stride() + 1] = static_cast<std::uint8_t>(offset);
        }
        for (const auto workers : {1u, 4u}) {
            TestPool pool(workers, true);
            ExecutionContext execution{pool, pool};
            const auto weight = scaled_capacity_weight(vectors, execution);
            ASSERT_TRUE(weight.ok());
            // Every row is 10 from the mean: 0.25 * 0.5 * 100.
            EXPECT_DOUBLE_EQ(weight.value(), 12.5);
        }
    }
    TestVectors failing(5000, 1);
    failing.failed_row = 4500;
    TestPool pool(2);
    ExecutionContext execution{pool, pool};
    EXPECT_EQ(scaled_capacity_weight(failing, execution).status().code(), StatusCode::io_error);
}

TEST(MiniBatchKMeansTest, FullBatchSingleClusterIsArithmeticMean) {
    TestVectors vectors(4, 1);
    vectors.data[32] = 2;
    vectors.data[64] = 8;
    vectors.data[96] = 10;
    KMeansOptions options;
    options.centroid_count = 1;
    options.max_iterations = 3;
    TestPool pool(2);
    ExecutionContext execution{pool, pool};
    Counters counters;
    auto result = fit_minibatch_kmeans(vectors, options, execution, counters);
    ASSERT_TRUE(result.ok());
    EXPECT_EQ(result.value().centroids[0], 5.0F);
    EXPECT_EQ(result.value().cluster_counts, (std::vector<double>{4}));
    EXPECT_EQ(counters.centroid_distances, 12u);
}

TEST(MiniBatchKMeansTest, FitPropagatesSchedulingErrorsAndPreservesCompletedWorkCounts) {
    TestVectors vectors(5, 1);
    KMeansOptions options;
    options.centroid_count = 2;
    options.batch_size = 2;
    options.max_iterations = 4;
    for (const auto fail_call : {1u, 2u, 3u, 4u}) {
        TestPool pool(4);
        pool.fail_call = fail_call;
        ExecutionContext execution{pool, pool};
        Counters counters;
        auto result = fit_minibatch_kmeans(vectors, options, execution, counters);
        ASSERT_FALSE(result.ok());
        EXPECT_EQ(result.status().code(), StatusCode::unavailable);
        EXPECT_EQ(counters.centroid_distances, (fail_call / 2u) * 4u);
    }
}

TEST(MiniBatchKMeansTest, FitIsBitIdenticalAcrossWorkerCountsAndSchedulingOrders) {
    struct Case {
        std::uint32_t rows, dimension, centroids, batch, steps;
    };
    const Case cases[] = {{1, 1, 3, 1, 3},       {4095, 1, 3, 4095, 2},  {4096, 33, 3, 4096, 2},
                          {4097, 1, 4, 4096, 4}, {8193, 33, 4, 4097, 5}, {20501, 1, 4, 16385, 4}};
    for (const auto& test : cases) {
        SCOPED_TRACE(test.rows);
        TestVectors vectors(test.rows, test.dimension);
        for (std::size_t row = 0; row < test.rows; ++row) {
            for (std::uint32_t d = 0; d < test.dimension; ++d) {
                vectors.data[row * vectors.stride() + d] =
                    static_cast<std::uint8_t>((row * 17 + static_cast<std::size_t>(d) * 13) % 256);
            }
        }
        const auto original = vectors.data;
        KMeansOptions options;
        options.centroid_count = test.centroids;
        options.batch_size = test.batch;
        options.max_iterations = test.steps;
        options.seed = 42;
        std::vector<float> expected_centroids;
        std::vector<double> expected_counts;
        for (const auto workers : {1u, 2u, 4u, 16u}) {
            for (const auto reverse : {false, true}) {
                SCOPED_TRACE(workers);
                SCOPED_TRACE(reverse);
                TestPool foreground(1), background(workers, reverse);
                ExecutionContext execution{foreground, background};
                Counters counters;
                counters.centroid_distances = 17;
                counters.scan_distances = 23;
                auto result = fit_minibatch_kmeans(vectors, options, execution, counters);
                ASSERT_TRUE(result.ok());
                const auto& fit = result.value();
                if (workers == 1 && !reverse) {
                    expected_centroids = fit.centroids;
                    expected_counts = fit.cluster_counts;
                }
                ASSERT_EQ(fit.centroids.size(), expected_centroids.size());
                for (std::size_t i = 0; i < fit.centroids.size(); ++i) {
                    ASSERT_EQ(std::bit_cast<std::uint32_t>(fit.centroids[i]),
                              std::bit_cast<std::uint32_t>(expected_centroids[i]));
                    if (i % fit.stride >= fit.dimension) {
                        ASSERT_EQ(fit.centroids[i], 0.0F);
                    }
                }
                EXPECT_EQ(fit.cluster_counts, expected_counts);
                EXPECT_EQ(counters.centroid_distances, 17 + static_cast<std::uint64_t>(test.steps) *
                                                                std::min(test.rows, test.batch) *
                                                                test.centroids);
                EXPECT_EQ(counters.scan_distances, 23u);
                EXPECT_EQ(foreground.calls, 0u);
                EXPECT_EQ(vectors.data, original);
            }
        }
    }
}

} // namespace
} // namespace vdb::clustering
