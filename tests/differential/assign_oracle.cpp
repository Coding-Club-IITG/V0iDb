#include "assign.hpp"
#include "centroid_index.hpp"
#include "static_clustering_test_support.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vdb::clustering {
namespace {

using test_support::TestPool;
using test_support::TestVectors;

struct OracleOutput {
    AssignmentResult result;
    Counters counters;
};

struct AlignedBuffer {
    std::unique_ptr<std::byte[]> raw;
    std::span<std::byte> view;

    explicit AlignedBuffer(std::size_t bytes) {
        if (bytes == 0U) {
            return;
        }
        std::size_t space = bytes + block_alignment;
        raw = std::make_unique<std::byte[]>(space);
        void* ptr = raw.get();
        void* aligned = std::align(block_alignment, bytes, ptr, space);
        if (aligned == nullptr) {
            throw std::bad_alloc();
        }
        view = std::span<std::byte>(static_cast<std::byte*>(aligned), bytes);
    }
};

// Serial reference oracle that independently evaluates capacity penalties,
// geometric nearest ordering, top-8 retention, squared overlap threshold,
// boundary counters, exhaustion tracking, and CSR packing.
OracleOutput run_serial_oracle(const TestVectors& vectors, const KMeansResult& fitting,
                               const AssignOptions& options,
                               const CandidateSelector* custom_selector,
                               Counters initial_counters) {
    OracleOutput out;
    out.counters = initial_counters;

    std::optional<routing::CentroidIndex> built_index;
    const routing::CentroidIndex* index_ptr = nullptr;
    if (custom_selector == nullptr) {
        const CentroidBlock leaves{
            .data = fitting.centroids,
            .rows = fitting.cluster_counts.size(),
            .dimension = fitting.dimension,
            .stride = fitting.stride,
        };
        const routing::CentroidIndexOptions idx_opts{
            .branching_factor = options.branching_factor,
            .max_iterations = options.index_max_iterations,
            .seed = options.seed,
        };
        auto built = routing::CentroidIndex::build(leaves, idx_opts, out.counters);
        if (!built.ok()) {
            throw std::runtime_error(built.status().message());
        }
        built_index.emplace(std::move(built).value());
        index_ptr = &built_index.value();
    }

    const std::size_t row_count = vectors.size();
    const std::size_t k = fitting.cluster_counts.size();
    auto& r = out.result;
    r.row_count = row_count;
    r.posting_count = k;
    r.owners.resize(row_count);
    r.nearest.resize(row_count);
    r.d1.resize(row_count);
    r.d2.resize(row_count, std::numeric_limits<CentroidDistance>::infinity());
    r.retained_counts.resize(row_count);
    r.retained_candidates.resize(row_count * 8U);

    std::vector<std::vector<RowId>> owned_lists(k);
    std::vector<std::vector<std::pair<RowId, CentroidDistance>>> overlap_lists(k);

    const std::size_t max_cands = custom_selector != nullptr
                                      ? custom_selector->max_candidates()
                                      : index_ptr->max_probe_candidates(options.probes);
    const std::size_t scratch_size = custom_selector != nullptr
                                         ? custom_selector->scratch_bytes()
                                         : index_ptr->scratch_bytes(options.probes);
    std::vector<routing::Candidate> cand_buf(max_cands);
    AlignedBuffer scratch(scratch_size);

    for (std::size_t row = 0; row < row_count; ++row) {
        const VectorView q(vectors.data.data() + row * vectors.stride(), vectors.stride());
        auto n_or = custom_selector != nullptr
                        ? custom_selector->select(static_cast<RowId>(row), q, cand_buf,
                                                  scratch.view, out.counters)
                        : index_ptr->probe(q, options.probes, cand_buf, scratch.view, out.counters);
        if (!n_or.ok()) {
            throw std::runtime_error(n_or.status().message());
        }
        const std::size_t n = n_or.value();
        std::vector<routing::Candidate> cands(cand_buf.begin(),
                                              cand_buf.begin() + static_cast<std::ptrdiff_t>(n));
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
            return a.distance < b.distance || (a.distance == b.distance && a.posting < b.posting);
        });

        double best_score = std::numeric_limits<double>::infinity();
        PostingId owner = 0;
        for (const auto& c : cands) {
            // Baseline literals independent of production code path.
            const double penalty = static_cast<double>(options.capacity_weight) *
                                   ((fitting.cluster_counts[c.posting] -
                                     static_cast<double>(options.target_posting_size)) /
                                    static_cast<double>(options.target_posting_size));
            const double score = static_cast<double>(c.distance) + penalty;
            if (score < best_score || (score == best_score && c.posting < owner)) {
                best_score = score;
                owner = c.posting;
            }
        }

        const PostingId nearest_id = cands[0].posting;
        const CentroidDistance d1 = cands[0].distance;
        const CentroidDistance d2 =
            n >= 2U ? cands[1].distance : std::numeric_limits<CentroidDistance>::infinity();

        r.owners[row] = owner;
        r.nearest[row] = nearest_id;
        r.d1[row] = d1;
        r.d2[row] = d2;
        owned_lists[owner].push_back(static_cast<RowId>(row));

        const std::size_t keep = std::min<std::size_t>(n, 8U);
        r.retained_counts[row] = static_cast<std::uint8_t>(keep);
        for (std::size_t j = 0; j < keep; ++j) {
            r.retained_candidates[row * 8U + j] = cands[j];
        }

        if (n >= 2U) {
            ++out.counters.boundary_checks;
            if (owner != nearest_id) {
                ++out.counters.boundary_misses;
            }
        }

        const double scale = 1.0 + static_cast<double>(options.overlap_tolerance);
        const double threshold = (scale * scale) * static_cast<double>(d1);
        for (std::size_t j = 0; j < keep; ++j) {
            if (cands[j].posting != owner && static_cast<double>(cands[j].distance) <= threshold) {
                overlap_lists[cands[j].posting].emplace_back(static_cast<RowId>(row),
                                                             cands[j].distance);
            }
        }
        if (n > 8U && static_cast<double>(cands[7].distance) <= threshold) {
            ++out.counters.retained_candidates_exhausted;
        }
    }

    r.owned_offsets.assign(k + 1U, 0U);
    r.overlap_offsets.assign(k + 1U, 0U);
    for (std::size_t p = 0; p < k; ++p) {
        r.owned_offsets[p + 1U] = r.owned_offsets[p] + owned_lists[p].size();
        r.owned_entries.insert(r.owned_entries.end(), owned_lists[p].begin(), owned_lists[p].end());
        r.overlap_offsets[p + 1U] = r.overlap_offsets[p] + overlap_lists[p].size();
        for (const auto& [ov_row, ov_dist] : overlap_lists[p]) {
            r.overlap_rows.push_back(ov_row);
            r.overlap_distances.push_back(ov_dist);
        }
    }
    return out;
}

void expect_exact_match(const AssignmentResult& actual, const AssignmentResult& expected) {
    ASSERT_EQ(actual.row_count, expected.row_count);
    ASSERT_EQ(actual.posting_count, expected.posting_count);
    EXPECT_EQ(actual.owners, expected.owners);
    EXPECT_EQ(actual.nearest, expected.nearest);
    ASSERT_EQ(actual.d1.size(), expected.d1.size());
    ASSERT_EQ(actual.d2.size(), expected.d2.size());
    for (std::size_t i = 0; i < actual.d1.size(); ++i) {
        ASSERT_EQ(std::bit_cast<std::uint32_t>(actual.d1[i]),
                  std::bit_cast<std::uint32_t>(expected.d1[i]))
            << i;
        ASSERT_EQ(std::bit_cast<std::uint32_t>(actual.d2[i]),
                  std::bit_cast<std::uint32_t>(expected.d2[i]))
            << i;
    }
    EXPECT_EQ(actual.retained_counts, expected.retained_counts);
    ASSERT_EQ(actual.retained_candidates.size(), expected.retained_candidates.size());
    for (std::size_t i = 0; i < actual.retained_candidates.size(); ++i) {
        EXPECT_EQ(actual.retained_candidates[i].posting, expected.retained_candidates[i].posting);
        EXPECT_EQ(std::bit_cast<std::uint32_t>(actual.retained_candidates[i].distance),
                  std::bit_cast<std::uint32_t>(expected.retained_candidates[i].distance));
    }
    EXPECT_EQ(actual.owned_offsets, expected.owned_offsets);
    EXPECT_EQ(actual.owned_entries, expected.owned_entries);
    EXPECT_EQ(actual.overlap_offsets, expected.overlap_offsets);
    EXPECT_EQ(actual.overlap_rows, expected.overlap_rows);
    ASSERT_EQ(actual.overlap_distances.size(), expected.overlap_distances.size());
    for (std::size_t i = 0; i < actual.overlap_distances.size(); ++i) {
        EXPECT_EQ(std::bit_cast<std::uint32_t>(actual.overlap_distances[i]),
                  std::bit_cast<std::uint32_t>(expected.overlap_distances[i]));
    }
}

void check_against_serial(const TestVectors& vectors, const KMeansResult& fitting,
                          const AssignOptions& options, const CandidateSelector* selector) {
    Counters initial;
    initial.centroid_distances = 17;
    initial.boundary_checks = 3;
    initial.boundary_misses = 2;
    initial.retained_candidates_exhausted = 1;
    const auto expected = run_serial_oracle(vectors, fitting, options, selector, initial);

    for (const auto workers : {1u, 2u, 4u, 16u}) {
        for (const auto reverse : {false, true}) {
            SCOPED_TRACE(workers);
            SCOPED_TRACE(reverse);
            TestPool foreground(1), background(workers, reverse);
            ExecutionContext execution{foreground, background};
            Counters actual_counters = initial;
            auto actual = selector != nullptr ? assign_vectors(vectors, fitting, options, *selector,
                                                               execution, actual_counters)
                                              : assign_vectors(vectors, fitting, options, execution,
                                                               actual_counters);
            ASSERT_TRUE(actual.ok()) << actual.status().message();
            expect_exact_match(actual.value(), expected.result);
            EXPECT_EQ(actual_counters.centroid_distances, expected.counters.centroid_distances);
            EXPECT_EQ(actual_counters.boundary_checks, expected.counters.boundary_checks);
            EXPECT_EQ(actual_counters.boundary_misses, expected.counters.boundary_misses);
            EXPECT_EQ(actual_counters.retained_candidates_exhausted,
                      expected.counters.retained_candidates_exhausted);
            EXPECT_EQ(foreground.calls, 0U);
        }
    }
}

TEST(AssignOracleTest, MatchesSerialWithCentroidIndexAcrossDimensionsAndSeeds) {
    for (const std::uint32_t dim : {7u, 33u}) {
        TestVectors vectors(137, dim);
        for (std::size_t row = 0; row < vectors.size(); ++row) {
            for (std::uint32_t d = 0; d < dim; ++d) {
                vectors.data[row * vectors.stride() + d] = static_cast<std::uint8_t>(
                    (row * 37 + static_cast<std::size_t>(d) * 19 + row / 3) % 256);
            }
        }
        KMeansResult fitting;
        fitting.dimension = dim;
        fitting.stride = vectors.stride();
        const std::size_t k = 25;
        fitting.centroids.assign(k * fitting.stride, 0.0F);
        fitting.cluster_counts.resize(k);
        for (std::size_t c = 0; c < k; ++c) {
            fitting.cluster_counts[c] = 100.0 + static_cast<double>((c * 73) % 600);
            for (std::uint32_t d = 0; d < dim; ++d) {
                fitting.centroids[c * fitting.stride + d] =
                    static_cast<float>(((c * 29 + static_cast<std::size_t>(d) * 17) % 256));
            }
        }

        for (const std::uint64_t seed : {0ULL, 42ULL}) {
            AssignOptions options;
            options.branching_factor = 4;
            options.probes = 3;
            options.seed = seed;
            check_against_serial(vectors, fitting, options, nullptr);
        }
    }
}

TEST(AssignOracleTest, MatchesSerialAcrossChunkBoundaries) {
    for (const auto rows : {4095u, 4096u, 4097u, 8193u, 70001u}) {
        SCOPED_TRACE(rows);
        TestVectors vectors(rows, 1);
        for (std::size_t row = 0; row < vectors.size(); ++row) {
            vectors.data[row * vectors.stride()] = static_cast<std::uint8_t>((row * 37) % 256);
        }
        KMeansResult fitting;
        fitting.dimension = 1;
        fitting.stride = 32;
        const std::size_t k = 12;
        fitting.centroids.assign(k * 32U, 0.0F);
        fitting.cluster_counts.resize(k);
        for (std::size_t c = 0; c < k; ++c) {
            fitting.centroids[c * 32U] = static_cast<float>(c * 22);
            fitting.cluster_counts[c] = 150.0 + static_cast<double>(c * 40);
        }
        AssignOptions options;
        options.branching_factor = 3;
        options.probes = 4;
        options.seed = 7;
        check_against_serial(vectors, fitting, options, nullptr);
    }
}

class DeterministicMultiCandidateSelector final : public CandidateSelector {
  public:
    DeterministicMultiCandidateSelector(std::size_t k) : k_(k) {}
    [[nodiscard]] std::size_t max_candidates() const noexcept override { return k_; }
    [[nodiscard]] std::size_t scratch_bytes() const noexcept override { return 0U; }

    [[nodiscard]] StatusOr<std::size_t> select(RowId row, VectorView /*query*/,
                                               std::span<routing::Candidate> out,
                                               std::span<std::byte> /*scratch*/,
                                               Counters& counters) const override {
        // Deliberately emit unsorted candidates with ties and >8 qualifying distances.
        const std::size_t count = (row % k_) + 1U;
        for (std::size_t i = 0; i < count; ++i) {
            const PostingId p = static_cast<PostingId>((count - 1U - i + row) % k_);
            const float dist = static_cast<float>(10U + ((i + row) % 5U));
            out[i] = routing::Candidate{p, dist};
        }
        counters.centroid_distances += count;
        return count;
    }

  private:
    std::size_t k_;
};

TEST(AssignOracleTest, MatchesSerialWithCustomSelectorTiesAndExhaustion) {
    TestVectors vectors(8200, 4);
    KMeansResult fitting;
    fitting.dimension = 4;
    fitting.stride = 32;
    const std::size_t k = 11;
    fitting.centroids.assign(k * 32U, 0.0F);
    fitting.cluster_counts = {900, 50, 300, 1200, 10, 600, 300, 1500, 20, 450, 300};
    DeterministicMultiCandidateSelector selector(k);
    AssignOptions options;
    options.capacity_weight = 0.5F;
    check_against_serial(vectors, fitting, options, &selector);
}

TEST(AssignOracleTest, RandomizedFuzzMatchesSerialAndPreservesInvariants) {
    // Fixed seed keeps the randomized differential fuzz test reproducible.
    std::mt19937 rng(0xC0FFEE42U); // NOLINT(bugprone-random-generator-seed)
    std::uniform_int_distribution<std::size_t> rows_dist(1, 300);
    std::uniform_int_distribution<std::size_t> k_dist(1, 37);
    const std::vector<std::uint32_t> dims = {1, 8, 31, 32, 33, 64, 129};
    std::uniform_int_distribution<std::size_t> dim_idx_dist(0, dims.size() - 1);
    std::uniform_int_distribution<std::uint32_t> bf_dist(2, 8);
    std::uniform_int_distribution<std::uint32_t> probe_dist(1, 8);
    std::uniform_int_distribution<std::uint32_t> byte_dist(0, 255);
    std::uniform_real_distribution<double> count_dist(0.0, 1200.0);
    std::uniform_real_distribution<float> weight_dist(0.0F, 1.5F);
    std::uniform_real_distribution<float> tol_dist(0.0F, 1.0F);
    std::uniform_int_distribution<std::uint32_t> target_dist(1, 500);

    for (int trial = 0; trial < 20; ++trial) {
        SCOPED_TRACE(trial);
        const std::size_t rows = rows_dist(rng);
        const std::size_t k = k_dist(rng);
        const std::uint32_t dim = dims[dim_idx_dist(rng)];
        TestVectors vectors(rows, dim);
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::uint32_t d = 0; d < dim; ++d) {
                vectors.data[r * vectors.stride() + d] = static_cast<std::uint8_t>(byte_dist(rng));
            }
        }
        KMeansResult fitting;
        fitting.dimension = dim;
        fitting.stride = vectors.stride();
        fitting.centroids.assign(k * fitting.stride, 0.0F);
        fitting.cluster_counts.resize(k);
        for (std::size_t c = 0; c < k; ++c) {
            fitting.cluster_counts[c] = count_dist(rng);
            for (std::uint32_t d = 0; d < dim; ++d) {
                fitting.centroids[c * fitting.stride + d] = static_cast<float>(byte_dist(rng));
            }
        }
        AssignOptions options;
        options.branching_factor = bf_dist(rng);
        options.index_max_iterations = static_cast<std::uint32_t>(trial % 5);
        options.probes = probe_dist(rng);
        options.seed = static_cast<std::uint64_t>(trial) * 997ULL;
        options.target_posting_size = target_dist(rng);
        options.capacity_weight = weight_dist(rng);
        options.overlap_tolerance = tol_dist(rng);
        check_against_serial(vectors, fitting, options, nullptr);
    }
}

} // namespace
} // namespace vdb::clustering
