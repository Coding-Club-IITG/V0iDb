#include "centroid_index.hpp"
#include "vdb/routing.hpp"
#include "vdb/types.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace {

struct AlignedScratch {
    std::unique_ptr<std::byte[]> raw;
    std::span<std::byte> view;

    explicit AlignedScratch(std::size_t bytes) {
        const std::size_t padded = bytes + vdb::block_alignment;
        raw = std::make_unique<std::byte[]>(padded);
        auto addr = reinterpret_cast<std::uintptr_t>(raw.get());
        auto aligned = (addr + vdb::block_alignment - 1U) & ~(vdb::block_alignment - 1U);
        view = std::span<std::byte>(reinterpret_cast<std::byte*>(aligned), bytes);
    }
};

std::vector<float> make_centroids(std::size_t rows, std::uint32_t dim, std::uint32_t stride,
                                  float base_val, float step) {
    std::vector<float> data(rows * stride, 0.0F);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::uint32_t d = 0; d < dim; ++d) {
            data[r * stride + d] =
                base_val + static_cast<float>(r) * step + 0.01F * static_cast<float>(d);
        }
    }
    return data;
}

TEST(RoutingDescentTest, EmptyHierarchyReturnsZero) {
    vdb::routing::HierarchyView empty{};
    auto bytes = vdb::routing::scratch_bytes(empty, 4);
    ASSERT_TRUE(bytes.ok());
    EXPECT_EQ(bytes.value(), 0U);

    std::vector<std::uint8_t> query(32, 0);
    std::vector<vdb::routing::Candidate> out(4);
    vdb::Counters counters{};
    auto n = vdb::routing::descend(empty, query, 4, out, {}, counters);
    ASSERT_TRUE(n.ok());
    EXPECT_EQ(n.value(), 0U);
    EXPECT_EQ(counters.centroid_distances, 0U);
}

TEST(RoutingDescentTest, RejectsInvalidArguments) {
    std::vector<float> c0 = make_centroids(4, 8, 32, 1.0F, 2.0F);
    vdb::routing::HierarchyLevelView lvl0{
        .centroids = {c0, 4, 8, 32},
        .owned_children = {},
        .overlap_children = {},
    };
    vdb::routing::HierarchyView h{std::span(&lvl0, 1)};

    EXPECT_FALSE(vdb::routing::scratch_bytes(h, 0).ok());

    auto bytes = vdb::routing::scratch_bytes(h, 2);
    ASSERT_TRUE(bytes.ok());
    AlignedScratch scratch(bytes.value());
    std::vector<std::uint8_t> query(32, 0);
    std::vector<vdb::routing::Candidate> out(2);
    vdb::Counters counters{};

    // Out smaller than beam
    EXPECT_FALSE(
        vdb::routing::descend(h, query, 2, std::span(out).first(1), scratch.view, counters).ok());
    // Unaligned scratch
    if (scratch.view.size() > 1) {
        EXPECT_FALSE(
            vdb::routing::descend(h, query, 2, out, scratch.view.subspan(1), counters).ok());
    }
    // Wrong query size
    std::vector<std::uint8_t> bad_query(16, 0);
    EXPECT_FALSE(vdb::routing::descend(h, bad_query, 2, out, scratch.view, counters).ok());
}

TEST(RoutingDescentTest, TieBreaksByLowestPostingId) {
    // 4 identical centroids -> distances are all equal, must return 0, 1
    std::vector<float> c0(4 * 32, 5.0F);
    for (std::size_t r = 0; r < 4; ++r) {
        for (std::size_t d = 8; d < 32; ++d) {
            c0[r * 32 + d] = 0.0F;
        }
    }
    vdb::routing::HierarchyLevelView lvl0{
        .centroids = {c0, 4, 8, 32},
        .owned_children = {},
        .overlap_children = {},
    };
    vdb::routing::HierarchyView h{std::span(&lvl0, 1)};
    auto bytes = vdb::routing::scratch_bytes(h, 2);
    ASSERT_TRUE(bytes.ok());
    AlignedScratch scratch(bytes.value());
    std::vector<std::uint8_t> query(32, 0);
    std::vector<vdb::routing::Candidate> out(2);
    vdb::Counters counters{};

    auto n = vdb::routing::descend(h, query, 2, out, scratch.view, counters);
    ASSERT_TRUE(n.ok());
    ASSERT_EQ(n.value(), 2U);
    EXPECT_EQ(out[0].posting, 0U);
    EXPECT_EQ(out[1].posting, 1U);
}

TEST(RoutingDescentTest, DeduplicatesOverlapChildrenAcrossParents) {
    // Level 0: 4 leaves at x = 0, 10, 20, 30
    std::vector<float> c0(4 * 32, 0.0F);
    c0[0 * 32] = 0.0F;
    c0[1 * 32] = 10.0F;
    c0[2 * 32] = 20.0F;
    c0[3 * 32] = 30.0F;

    // Level 1: 2 parents at x = 5, 25; both list leaf 1 in overlap/owned
    std::vector<float> c1(2 * 32, 0.0F);
    c1[0 * 32] = 5.0F;
    c1[1 * 32] = 25.0F;
    std::vector<std::uint64_t> owned_off = {0, 2, 4};
    std::vector<vdb::NodeId> owned_ent = {0, 1, 2, 3};
    std::vector<std::uint64_t> overlap_off = {0, 1, 2};
    std::vector<vdb::NodeId> overlap_ent = {2, 1};

    vdb::routing::HierarchyLevelView levels[2] = {
        {.centroids = {c0, 4, 8, 32}, .owned_children = {}, .overlap_children = {}},
        {.centroids = {c1, 2, 8, 32},
         .owned_children = {owned_off, owned_ent},
         .overlap_children = {overlap_off, overlap_ent}},
    };
    vdb::routing::HierarchyView h{levels};

    auto bytes = vdb::routing::scratch_bytes(h, 3);
    ASSERT_TRUE(bytes.ok());
    AlignedScratch scratch(bytes.value());
    std::vector<std::uint8_t> query(32, 0);
    query[0] = 11;
    std::vector<vdb::routing::Candidate> out(3);
    vdb::Counters counters{};

    auto n = vdb::routing::descend(h, query, 3, out, scratch.view, counters);
    ASSERT_TRUE(n.ok());
    ASSERT_EQ(n.value(), 3U);
    // Nearest to 11 are leaves 1 (dist 1), 2 (dist 81), 0 (dist 121)
    EXPECT_EQ(out[0].posting, 1U);
    EXPECT_EQ(out[1].posting, 2U);
    EXPECT_EQ(out[2].posting, 0U);
    EXPECT_EQ(counters.centroid_distances, 6U); // 2 parents + 4 unique leaves
}

TEST(CentroidIndexTest, BuildAndProbeTwoStage) {
    constexpr std::size_t kLeaves = 40;
    constexpr std::uint32_t kDim = 8;
    constexpr std::uint32_t kStride = 32;
    std::vector<float> leaves_data = make_centroids(kLeaves, kDim, kStride, 0.0F, 1.5F);
    vdb::CentroidBlock leaves{leaves_data, kLeaves, kDim, kStride};

    vdb::Counters build_counters{};
    auto idx_or = vdb::routing::CentroidIndex::build(
        leaves, {.branching_factor = 8, .max_iterations = 10, .seed = 42}, build_counters);
    ASSERT_TRUE(idx_or.ok());
    const auto& idx = idx_or.value();
    EXPECT_EQ(idx.leaf_count(), kLeaves);
    EXPECT_EQ(idx.parent_count(), 5U);
    EXPECT_GT(build_counters.centroid_distances, 0U);

    AlignedScratch scratch(idx.scratch_bytes(2));
    std::vector<std::uint8_t> query(kStride, 0);
    std::fill_n(query.data(), kDim, std::uint8_t{30});
    std::vector<vdb::routing::Candidate> out(idx.max_probe_candidates(2));
    vdb::Counters probe_counters{};

    auto n = idx.probe(query, 2, out, scratch.view, probe_counters);
    ASSERT_TRUE(n.ok());
    ASSERT_GT(n.value(), 0U);
    EXPECT_TRUE(std::is_sorted(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(n.value()),
                               [](const auto& a, const auto& b) {
                                   return a.distance < b.distance ||
                                          (a.distance == b.distance && a.posting < b.posting);
                               }));
    // Leaf 20 has x = 30.0F so distance in dim 0 is 0
    EXPECT_EQ(out[0].posting, 20U);
}

} // namespace
