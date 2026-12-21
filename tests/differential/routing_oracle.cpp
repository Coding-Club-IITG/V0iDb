#include "centroid_index.hpp"
#include "vdb/routing.hpp"
#include "vdb/types.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

namespace {

struct AlignedScratch {
    std::unique_ptr<std::byte[]> raw;
    std::span<std::byte> view;

    explicit AlignedScratch(std::size_t bytes) {
        std::size_t space = bytes + vdb::block_alignment;
        raw = std::make_unique<std::byte[]>(space);
        void* ptr = raw.get();
        void* aligned = std::align(vdb::block_alignment, bytes, ptr, space);
        view = std::span<std::byte>(static_cast<std::byte*>(aligned), bytes);
    }
};

float scalar_l2(vdb::VectorView q, const float* c, std::uint32_t dim) {
    float acc[8] = {};
    for (std::uint32_t i = 0; i < dim; ++i) {
        const float d = static_cast<float>(q[i]) - c[i];
        acc[i & 7U] += d * d;
    }
    return ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
}

TEST(RoutingOracleTest, DescentMatchesSerialReferenceAcrossThreadCounts) {
    constexpr std::uint32_t kDim = 16;
    constexpr std::uint32_t kStride = 32;
    constexpr std::size_t kLeaves = 64;
    constexpr std::size_t kParents = 8;
    constexpr std::size_t kBeam = 6;

    std::vector<float> c0(kLeaves * kStride, 0.0F);
    for (std::size_t i = 0; i < kLeaves; ++i) {
        for (std::uint32_t d = 0; d < kDim; ++d) {
            c0[i * kStride + d] =
                static_cast<float>((i * 7U + static_cast<std::size_t>(d) * 3U) % 50U);
        }
    }
    std::vector<float> c1(kParents * kStride, 0.0F);
    std::vector<std::uint64_t> owned_off(kParents + 1U, 0U);
    std::vector<vdb::NodeId> owned_ent;
    std::vector<std::uint64_t> overlap_off(kParents + 1U, 0U);
    std::vector<vdb::NodeId> overlap_ent;
    for (std::size_t p = 0; p < kParents; ++p) {
        for (std::size_t j = 0; j < 8; ++j) {
            const vdb::NodeId child = static_cast<vdb::NodeId>(p * 8U + j);
            owned_ent.push_back(child);
            for (std::uint32_t d = 0; d < kDim; ++d) {
                c1[p * kStride + d] += c0[child * kStride + d] / 8.0F;
            }
        }
        owned_off[p + 1U] = owned_ent.size();
        overlap_ent.push_back(static_cast<vdb::NodeId>((p * 8U + 9U) % kLeaves));
        overlap_off[p + 1U] = overlap_ent.size();
    }

    vdb::routing::HierarchyLevelView levels[2] = {
        {.centroids = {c0, kLeaves, kDim, kStride}, .owned_children = {}, .overlap_children = {}},
        {.centroids = {c1, kParents, kDim, kStride},
         .owned_children = {owned_off, owned_ent},
         .overlap_children = {overlap_off, overlap_ent}},
    };
    vdb::routing::HierarchyView h{levels};

    std::vector<std::uint8_t> query(kStride, 0);
    for (std::uint32_t d = 0; d < kDim; ++d) {
        query[d] = static_cast<std::uint8_t>((d * 11U + 5U) % 40U);
    }

    // Serial scalar reference
    std::vector<vdb::routing::Candidate> p_cands;
    p_cands.reserve(kParents);
    for (std::size_t p = 0; p < kParents; ++p) {
        p_cands.push_back(
            {static_cast<vdb::PostingId>(p), scalar_l2(query, &c1[p * kStride], kDim)});
    }
    auto cmp = [](const auto& a, const auto& b) {
        return a.distance < b.distance || (a.distance == b.distance && a.posting < b.posting);
    };
    std::sort(p_cands.begin(), p_cands.end(), cmp);
    p_cands.resize(std::min(kBeam, kParents));

    std::vector<vdb::NodeId> expanded;
    for (const auto& pc : p_cands) {
        for (auto pos = owned_off[pc.posting]; pos < owned_off[pc.posting + 1U]; ++pos) {
            expanded.push_back(owned_ent[pos]);
        }
        for (auto pos = overlap_off[pc.posting]; pos < overlap_off[pc.posting + 1U]; ++pos) {
            expanded.push_back(overlap_ent[pos]);
        }
    }
    std::sort(expanded.begin(), expanded.end());
    expanded.erase(std::unique(expanded.begin(), expanded.end()), expanded.end());

    std::vector<vdb::routing::Candidate> ref_out;
    ref_out.reserve(expanded.size());
    for (const auto leaf : expanded) {
        ref_out.push_back(
            {leaf, scalar_l2(query, &c0[static_cast<std::size_t>(leaf) * kStride], kDim)});
    }
    std::sort(ref_out.begin(), ref_out.end(), cmp);
    ref_out.resize(std::min(kBeam, ref_out.size()));

    const auto scratch_sz = vdb::routing::scratch_bytes(h, kBeam).value();
    for (const int threads : {1, 2, 4, 16}) {
        std::vector<std::vector<vdb::routing::Candidate>> results(
            static_cast<std::size_t>(threads), std::vector<vdb::routing::Candidate>(kBeam));
        std::vector<std::thread> workers;
        workers.reserve(static_cast<std::size_t>(threads));
        for (int t = 0; t < threads; ++t) {
            workers.emplace_back([&, t] {
                AlignedScratch scratch(scratch_sz);
                vdb::Counters counters{};
                auto n = vdb::routing::descend(
                    h, query, kBeam, results[static_cast<std::size_t>(t)], scratch.view, counters);
                ASSERT_TRUE(n.ok());
                ASSERT_EQ(n.value(), ref_out.size());
            });
        }
        for (auto& w : workers) {
            w.join();
        }
        for (int t = 0; t < threads; ++t) {
            for (std::size_t i = 0; i < ref_out.size(); ++i) {
                EXPECT_EQ(results[static_cast<std::size_t>(t)][i].posting, ref_out[i].posting);
                EXPECT_NEAR(results[static_cast<std::size_t>(t)][i].distance, ref_out[i].distance,
                            1e-4F);
            }
            if (t > 0) {
                for (std::size_t i = 0; i < ref_out.size(); ++i) {
                    EXPECT_EQ(results[static_cast<std::size_t>(t)][i].distance,
                              results[0][i].distance);
                }
            }
        }
    }
}

TEST(RoutingOracleTest, CentroidIndexIsBitIdenticalAcrossThreadCounts) {
    constexpr std::uint32_t kDim = 16;
    constexpr std::uint32_t kStride = 32;
    constexpr std::size_t kLeaves = 80;
    std::vector<float> leaves_data(kLeaves * kStride, 0.0F);
    for (std::size_t i = 0; i < kLeaves; ++i) {
        for (std::uint32_t d = 0; d < kDim; ++d) {
            leaves_data[i * kStride + d] =
                static_cast<float>((i * 5U + static_cast<std::size_t>(d) * 13U) % 70U);
        }
    }
    vdb::CentroidBlock leaves{leaves_data, kLeaves, kDim, kStride};
    vdb::Counters build_counters{};
    auto idx_or = vdb::routing::CentroidIndex::build(
        leaves, {.branching_factor = 16, .max_iterations = 8, .seed = 7}, build_counters);
    ASSERT_TRUE(idx_or.ok());
    const auto& idx = idx_or.value();

    std::vector<std::uint8_t> query(kStride, 0);
    for (std::uint32_t d = 0; d < kDim; ++d) {
        query[d] = static_cast<std::uint8_t>((d * 9U + 3U) % 50U);
    }

    const std::size_t max_out = idx.max_probe_candidates(3);
    const std::size_t scratch_sz = idx.scratch_bytes(3);
    std::vector<vdb::routing::Candidate> baseline;

    for (const int threads : {1, 2, 4, 16}) {
        std::vector<std::vector<vdb::routing::Candidate>> results(
            static_cast<std::size_t>(threads), std::vector<vdb::routing::Candidate>(max_out));
        std::vector<std::size_t> counts(static_cast<std::size_t>(threads), 0);
        std::vector<std::thread> workers;
        workers.reserve(static_cast<std::size_t>(threads));
        for (int t = 0; t < threads; ++t) {
            workers.emplace_back([&, t] {
                AlignedScratch scratch(scratch_sz);
                vdb::Counters counters{};
                auto n = idx.probe(query, 3, results[static_cast<std::size_t>(t)], scratch.view,
                                   counters);
                ASSERT_TRUE(n.ok());
                counts[static_cast<std::size_t>(t)] = n.value();
            });
        }
        for (auto& w : workers) {
            w.join();
        }
        if (threads == 1) {
            baseline = results[0];
            baseline.resize(counts[0]);
        } else {
            for (int t = 0; t < threads; ++t) {
                ASSERT_EQ(counts[static_cast<std::size_t>(t)], baseline.size());
                for (std::size_t i = 0; i < baseline.size(); ++i) {
                    EXPECT_EQ(results[static_cast<std::size_t>(t)][i].posting, baseline[i].posting);
                    EXPECT_EQ(results[static_cast<std::size_t>(t)][i].distance,
                              baseline[i].distance);
                }
            }
        }
    }
}

} // namespace
