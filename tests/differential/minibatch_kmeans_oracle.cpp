#include "minibatch_kmeans.hpp"
#include "static_clustering_test_support.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vdb::clustering {
namespace {

using test_support::TestPool;
using test_support::TestVectors;

struct OracleResult {
    KMeansResult fitting;
    std::uint64_t distances = 0;
};

// Serial reference for assignment, mean updates and sampled-epoch accounting.
// It reads the raw test data and uses exact integer sums, with no production
// assignment/update helper, distance kernel or thread pool. Initialization and
// sampling are shared, separately tested helpers: this oracle does not validate
// their RNG compatibility or production distance/thread-pool implementations.
OracleResult fit_serial(const TestVectors& vectors, const KMeansOptions& options) {
    std::mt19937 random;
    auto initialized = detail::initialize_minibatch_kmeans(vectors, options, random);
    if (!initialized.ok()) {
        throw std::runtime_error(initialized.status().message());
    }
    OracleResult result{std::move(initialized).value(), 0};
    auto& fit = result.fitting;
    const auto k = options.centroid_count;
    const auto dimension = vectors.dimension();
    const auto rows_per_batch = std::min<std::uint64_t>(vectors.size(), options.batch_size);
    const auto batches_per_epoch = (vectors.size() + rows_per_batch - 1) / rows_per_batch;
    const auto steps =
        options.max_iterations == 0 ? batches_per_epoch * options.epochs : options.max_iterations;
    std::vector<std::uint64_t> seen(k, 0), epoch_counts(k, 0);
    std::uint64_t epoch_rows = 0, batches_in_epoch = 0;
    for (std::uint64_t step = 0; step < steps; ++step) {
        auto sampled = detail::sample_minibatch_rows(vectors.size(), options.batch_size, random);
        if (!sampled.ok()) {
            throw std::runtime_error(sampled.status().message());
        }
        std::vector<std::uint64_t> batch_counts(k, 0);
        std::vector<std::uint64_t> sums(static_cast<std::size_t>(k) * dimension, 0);
        for (const auto row : sampled.value()) {
            double best_score = std::numeric_limits<double>::infinity();
            std::uint32_t best_id = 0;
            for (std::uint32_t c = 0; c < k; ++c) {
                float squared_distance = 0.0F;
                for (std::uint32_t d = 0; d < dimension; ++d) {
                    const auto difference =
                        static_cast<float>(
                            vectors.data[static_cast<std::size_t>(row) * fit.stride + d]) -
                        fit.centroids[static_cast<std::size_t>(c) * fit.stride + d];
                    squared_distance += difference * difference;
                }
                ++result.distances;
                // The target literal is intentionally independent of the production
                // penalty calculation, so a changed target is detected.
                const auto score =
                    static_cast<double>(squared_distance) +
                    options.capacity_weight * ((fit.cluster_counts[c] - 300.0) / 300.0);
                if (score < best_score) {
                    best_score = score;
                    best_id = c;
                }
            }
            ++batch_counts[best_id];
            for (std::uint32_t d = 0; d < dimension; ++d) {
                sums[static_cast<std::size_t>(best_id) * dimension + d] +=
                    vectors.data[static_cast<std::size_t>(row) * fit.stride + d];
            }
        }
        for (std::uint32_t c = 0; c < k; ++c) {
            epoch_counts[c] += batch_counts[c];
            if (batch_counts[c] == 0) {
                continue;
            }
            seen[c] += batch_counts[c];
            const auto learning_rate =
                static_cast<double>(batch_counts[c]) / static_cast<double>(seen[c]);
            for (std::uint32_t d = 0; d < dimension; ++d) {
                auto& value = fit.centroids[static_cast<std::size_t>(c) * fit.stride + d];
                const auto mean =
                    static_cast<double>(sums[static_cast<std::size_t>(c) * dimension + d]) /
                    static_cast<double>(batch_counts[c]);
                value = static_cast<float>(static_cast<double>(value) +
                                           learning_rate * (mean - static_cast<double>(value)));
            }
        }
        epoch_rows += sampled.value().size();
        ++batches_in_epoch;
        if (batches_in_epoch == batches_per_epoch) {
            for (std::uint32_t c = 0; c < k; ++c) {
                const auto observed = static_cast<double>(vectors.size()) *
                                      static_cast<double>(epoch_counts[c]) /
                                      static_cast<double>(epoch_rows);
                fit.cluster_counts[c] = (1.0 - options.count_blend) * fit.cluster_counts[c] +
                                        options.count_blend * observed;
            }
            std::fill(epoch_counts.begin(), epoch_counts.end(), 0);
            epoch_rows = 0;
            batches_in_epoch = 0;
        }
    }
    return result;
}

void check_against_serial(const TestVectors& vectors, const KMeansOptions& options) {
    const auto expected = fit_serial(vectors, options);
    for (const auto workers : {1u, 2u, 4u, 16u}) {
        for (const auto reverse : {false, true}) {
            SCOPED_TRACE(workers);
            SCOPED_TRACE(reverse);
            TestPool foreground(1), background(workers, reverse);
            ExecutionContext execution{foreground, background};
            Counters counters;
            counters.centroid_distances = 17;
            auto actual = fit_minibatch_kmeans(vectors, options, execution, counters);
            ASSERT_TRUE(actual.ok()) << actual.status().message();
            const auto& fit = actual.value();
            ASSERT_EQ(fit.centroids.size(), expected.fitting.centroids.size());
            for (std::size_t i = 0; i < fit.centroids.size(); ++i) {
                ASSERT_EQ(std::bit_cast<std::uint32_t>(fit.centroids[i]),
                          std::bit_cast<std::uint32_t>(expected.fitting.centroids[i]))
                    << i;
            }
            EXPECT_EQ(fit.cluster_counts, expected.fitting.cluster_counts);
            EXPECT_EQ(counters.centroid_distances, 17 + expected.distances);
            EXPECT_EQ(foreground.calls, 0u);
        }
    }
}

TEST(MiniBatchKMeansOracleTest, SampledFitsMatchSerialWithCompleteAndPartialEpochs) {
    TestVectors vectors(97, 7);
    for (std::size_t row = 0; row < vectors.size(); ++row) {
        for (std::uint32_t d = 0; d < vectors.dimension(); ++d) {
            vectors.data[row * vectors.stride() + d] = static_cast<std::uint8_t>(
                (row * 37 + static_cast<std::size_t>(d) * 19 + row / 3) % 256);
        }
    }
    for (const auto seed : {0u, 42u, std::numeric_limits<std::uint32_t>::max()}) {
        for (const auto steps : {0u, 2u, 5u, 6u, 10u}) {
            SCOPED_TRACE(seed);
            SCOPED_TRACE(steps);
            KMeansOptions options;
            options.centroid_count = 5;
            options.batch_size = 23; // Five batches per epoch, including repeated samples.
            options.max_iterations = steps;
            options.seed = seed;
            check_against_serial(vectors, options);
        }
    }
}

TEST(MiniBatchKMeansOracleTest, FitsAcrossChunkBoundariesMatchSerial) {
    for (const auto rows : {4095u, 4096u, 4097u, 8193u, 70001u}) {
        SCOPED_TRACE(rows);
        TestVectors vectors(rows, 1);
        for (std::size_t row = 0; row < vectors.size(); ++row) {
            vectors.data[row * vectors.stride()] = static_cast<std::uint8_t>((row * 37) % 256);
        }
        KMeansOptions options;
        options.centroid_count = 4;
        options.batch_size = rows; // 70001 rows creates 18 chunks, allowing 16 workers.
        options.max_iterations = 2;
        options.seed = 7;
        check_against_serial(vectors, options);
    }
}

TEST(MiniBatchKMeansOracleTest, EpochsWithScaledWeightAndBlendMatchSerial) {
    TestVectors vectors(5000, 33);
    for (std::size_t row = 0; row < 5000; ++row) {
        for (std::size_t d = 0; d < 33; ++d) {
            vectors.data[row * vectors.stride() + d] =
                static_cast<std::uint8_t>((row * row + row * d * 31) % 251);
        }
    }
    KMeansOptions options;
    options.centroid_count = 16;
    options.batch_size = 2000;
    options.epochs = 4;
    options.capacity_weight = 20000.0;
    for (const auto blend : {0.25, 1.0}) {
        SCOPED_TRACE(blend);
        options.count_blend = blend;
        check_against_serial(vectors, options);
    }
}

TEST(MiniBatchKMeansOracleTest, IdenticalVectorsAndExcessCentroidsMatchSerial) {
    for (const auto rows : {1u, 3u, 11u}) {
        TestVectors vectors(rows, 33);
        for (std::size_t row = 0; row < rows; ++row) {
            auto values = std::span(vectors.data).subspan(row * vectors.stride(), 33);
            std::fill(values.begin(), values.end(), std::uint8_t{17});
        }
        KMeansOptions options;
        options.centroid_count = 5;
        options.batch_size = 2;
        options.max_iterations = 12;
        check_against_serial(vectors, options);
    }
}

} // namespace
} // namespace vdb::clustering
