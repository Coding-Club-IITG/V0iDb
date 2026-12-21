#include "assign.hpp"
#include "internals/vector_store.h"
#include "minibatch_kmeans.hpp"
#include "segment_io.hpp"
#include "static_clustering_test_support.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace vdb::clustering {
namespace {

using test_support::TestPool;

struct AlignedBytes {
    std::unique_ptr<std::byte[]> raw;
    std::span<std::uint8_t> view;

    explicit AlignedBytes(std::size_t bytes) {
        std::size_t space = bytes + block_alignment;
        raw = std::make_unique<std::byte[]>(space);
        void* ptr = raw.get();
        void* aligned = std::align(block_alignment, bytes, ptr, space);
        if (aligned == nullptr) {
            throw std::bad_alloc();
        }
        view = std::span<std::uint8_t>(static_cast<std::uint8_t*>(aligned), bytes);
        std::fill(view.begin(), view.end(), std::uint8_t{0});
    }
};

std::vector<float> compute_radii(const VectorStore& vectors, const KMeansResult& fitting,
                                 const AssignmentResult& assigned) {
    const std::size_t k = assigned.posting_count;
    const std::uint32_t dim = fitting.dimension;
    const std::uint32_t stride = fitting.stride;
    std::vector<float> radii(k, 0.0F);
    for (std::size_t p = 0; p < k; ++p) {
        double max_sq = 0.0;
        const auto begin = static_cast<std::size_t>(assigned.owned_offsets[p]);
        const auto end = static_cast<std::size_t>(assigned.owned_offsets[p + 1U]);
        for (std::size_t i = begin; i < end; ++i) {
            const auto row_or = vectors.at(assigned.owned_entries[i]);
            if (!row_or.ok()) {
                return {};
            }
            const auto row = row_or.value();
            double sq = 0.0;
            for (std::uint32_t d = 0; d < dim; ++d) {
                const double diff = static_cast<double>(row[d]) -
                                    static_cast<double>(fitting.centroids[p * stride + d]);
                sq += diff * diff;
            }
            max_sq = std::max(max_sq, sq);
        }
        radii[p] = static_cast<float>(std::sqrt(max_sq));
    }
    return radii;
}

TEST(StaticPipelineTest, Part1AndPart2ProduceValidSegmentIOPostingsWithRealVectorStore) {
    // 4 well-separated clusters across 5,000 rows (spans two 4,096-row chunks) so every
    // posting is nonempty and segment_io::validate_postings() checks the full contract.
    for (const std::uint32_t dim : {7u, 33u, 128u}) {
        SCOPED_TRACE(dim);
        constexpr std::uint32_t kRows = 5000;
        constexpr std::uint32_t kCentroids = 4;
        const std::uint32_t stride = internals::pad_dimension(dim);
        AlignedBytes raw_vecs(static_cast<std::size_t>(kRows) * stride);
        std::vector<VecId> ext_ids(kRows);
        for (std::uint32_t r = 0; r < kRows; ++r) {
            ext_ids[r] = 100000ULL + r;
            const std::uint8_t cluster = static_cast<std::uint8_t>(r % kCentroids);
            for (std::uint32_t d = 0; d < dim; ++d) {
                const std::uint32_t base = static_cast<std::uint32_t>(cluster) * 60U;
                const std::uint32_t jitter = (r / kCentroids + d) % 7U;
                raw_vecs.view[static_cast<std::size_t>(r) * stride + d] =
                    static_cast<std::uint8_t>(base + jitter);
            }
        }

        auto store_or = internals::VectorStore::from_aligned_span(
            raw_vecs.view, internals::VecStoreShape{kRows, dim}, 64U, ext_ids);
        ASSERT_TRUE(store_or.ok()) << store_or.status().message();
        const auto& vectors = store_or.value();

        KMeansOptions fit_opts;
        fit_opts.centroid_count = kCentroids;
        fit_opts.batch_size = 1024;
        fit_opts.max_iterations = 6;
        fit_opts.seed = 42;

        AssignOptions assign_opts;
        assign_opts.branching_factor = 2;
        assign_opts.probes = 2;
        assign_opts.seed = 99;

        TestPool fg(1), bg_1(1), bg_8(8, /*reverse=*/true);
        ExecutionContext exec_1{fg, bg_1};
        ExecutionContext exec_8{fg, bg_8};

        BuildCounters c1, c8;
        auto fit_1 = fit_minibatch_kmeans(vectors, fit_opts, exec_1, c1.fit);
        ASSERT_TRUE(fit_1.ok()) << fit_1.status().message();
        auto fit_8 = fit_minibatch_kmeans(vectors, fit_opts, exec_8, c8.fit);
        ASSERT_TRUE(fit_8.ok()) << fit_8.status().message();

        ASSERT_EQ(fit_1.value().centroids.size(), fit_8.value().centroids.size());
        for (std::size_t i = 0; i < fit_1.value().centroids.size(); ++i) {
            EXPECT_EQ(std::bit_cast<std::uint32_t>(fit_1.value().centroids[i]),
                      std::bit_cast<std::uint32_t>(fit_8.value().centroids[i]));
        }
        EXPECT_EQ(fit_1.value().cluster_counts, fit_8.value().cluster_counts);

        auto assign_1 = assign_vectors(vectors, fit_1.value(), assign_opts, exec_1, c1.assign);
        ASSERT_TRUE(assign_1.ok()) << assign_1.status().message();
        auto assign_8 = assign_vectors(vectors, fit_8.value(), assign_opts, exec_8, c8.assign);
        ASSERT_TRUE(assign_8.ok()) << assign_8.status().message();

        EXPECT_EQ(assign_1.value().owners, assign_8.value().owners);
        EXPECT_EQ(assign_1.value().nearest, assign_8.value().nearest);
        EXPECT_EQ(assign_1.value().owned_offsets, assign_8.value().owned_offsets);
        EXPECT_EQ(assign_1.value().owned_entries, assign_8.value().owned_entries);
        EXPECT_EQ(assign_1.value().overlap_offsets, assign_8.value().overlap_offsets);
        EXPECT_EQ(assign_1.value().overlap_rows, assign_8.value().overlap_rows);
        EXPECT_EQ(c1.assign.centroid_distances, c8.assign.centroid_distances);
        EXPECT_EQ(c1.assign.boundary_checks, c8.assign.boundary_checks);
        EXPECT_EQ(c1.assign.boundary_misses, c8.assign.boundary_misses);
        EXPECT_EQ(c1.assign.retained_candidates_exhausted, c8.assign.retained_candidates_exhausted);
        EXPECT_EQ(fg.calls, 0U);

        // Build segment_io::PostingDataView and verify validate_postings() passes.
        auto radii = compute_radii(vectors, fit_8.value(), assign_8.value());
        ASSERT_EQ(radii.size(), kCentroids);
        const segment_io::PostingDataView view{
            .vectors = VectorBlock{raw_vecs.view, kRows, dim, stride},
            .ids = ext_ids,
            .owned = assign_8.value().owned_csr(),
            .overlap_rows = assign_8.value().overlap_rows_csr(),
            .overlap_distances = assign_8.value().overlap_distances,
            .centroids = CentroidBlock{fit_8.value().centroids, kCentroids, dim, stride},
            .radii = radii,
            .rows_clustered = false,
        };
        const Status valid = segment_io::validate_postings(view);
        EXPECT_TRUE(valid.ok()) << valid.message();
    }
}

} // namespace
} // namespace vdb::clustering
