#include "internals/scan.h"
#include "internals/segment_store.hpp"
#include "internals/vector_store.h"
#include "vdb/counters.hpp"
#include "vdb/topk.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

std::vector<char> read_all_bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    EXPECT_TRUE(in.is_open()) << "Failed to open " << path;
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

class OracleTopK final : public vdb::TopK {
  public:
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    vdb::Status reset(std::size_t k, std::size_t) override {
        k_ = k;
        items_.clear();
        return {};
    }
    vdb::Status push(vdb::Result candidate) override {
        items_.push_back(candidate);
        return {};
    }
    vdb::Status merge(std::span<const vdb::Result> candidates) override {
        items_.insert(items_.end(), candidates.begin(), candidates.end());
        return {};
    }
    vdb::StatusOr<std::size_t> sorted(std::span<vdb::Result> out) const override {
        const std::size_t count = std::min(k_, std::min(items_.size(), out.size()));
        std::copy_n(items_.begin(), count, out.begin());
        return count;
    }

    std::vector<vdb::Result> items_;
    std::size_t k_ = 0;
};

class VectorStoreOracleTest : public ::testing::Test {
  protected:
    void SetUp() override {
        static std::atomic<std::uint64_t> counter{0};
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        temp_dir_ = fs::temp_directory_path() / ("vdb_vec_oracle_" + std::string(info->name()) +
                                                 "_" + std::to_string(counter.fetch_add(1U)));
        fs::create_directories(temp_dir_);
    }

    void TearDown() override {
        std::error_code ec;
        fs::remove_all(temp_dir_, ec);
    }

    fs::path fixture_root_{VDB_VECTOR_STORE_FIXTURE_DIR};
    fs::path temp_dir_;
};

TEST_F(VectorStoreOracleTest, RoundTripsPythonBuiltSegmentByteForByte) {
    const fs::path python_segment_dir = fixture_root_ / "segment";

    auto seg_or = vdb::segment_io::open_segment(python_segment_dir);
    ASSERT_TRUE(seg_or.ok()) << seg_or.status().message();
    EXPECT_EQ(seg_or.value()->id(), 7U);

    auto read_or = seg_or.value()->read();
    ASSERT_TRUE(read_or.ok()) << read_or.status().message();
    const vdb::SegmentRead& guard = *read_or.value();
    const vdb::VectorStore& vectors = guard.vectors();

    constexpr std::uint32_t kNum = 6U;
    constexpr std::uint32_t kDim = 37U;
    constexpr std::uint32_t kStride = 64U;
    const std::array<vdb::VecId, kNum> expected_ids{0xFFFFFFFFFFFFFFFFULL,
                                                    0x0020000000000001ULL,
                                                    0x0020000000000000ULL,
                                                    1000003ULL,
                                                    42ULL,
                                                    7ULL};

    ASSERT_EQ(vectors.size(), kNum);
    ASSERT_EQ(vectors.dimension(), kDim);
    ASSERT_EQ(vectors.stride(), kStride);
    ASSERT_EQ(guard.posting_count(), 2U);

    auto blk_or = vectors.block(0U, kNum);
    ASSERT_TRUE(blk_or.ok()) << blk_or.status().message();
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(blk_or.value().data.data()) % vdb::block_alignment,
              0U);

    std::vector<vdb::VecId> observed_ids;
    observed_ids.reserve(kNum);
    for (std::uint32_t row = 0; row < kNum; ++row) {
        auto id_or = vectors.id(row);
        ASSERT_TRUE(id_or.ok()) << id_or.status().message();
        EXPECT_EQ(id_or.value(), expected_ids[row]);
        observed_ids.push_back(id_or.value());

        auto view_or = vectors.at(row);
        ASSERT_TRUE(view_or.ok()) << view_or.status().message();
        for (std::uint32_t p = kDim; p < kStride; ++p) {
            EXPECT_EQ(view_or.value()[p], 0U);
        }
    }

    // Exercise scan::posting against the real-disk segment VectorStore and verify page touches.
    auto posting0_or = guard.posting(0U);
    ASSERT_TRUE(posting0_or.ok()) << posting0_or.status().message();
    const std::array<std::uint8_t, kStride> query{};
    vdb::scan::SeenSet seen;
    seen.reset(kNum);
    vdb::Counters counters;
    OracleTopK topk;
    ASSERT_TRUE(topk.reset(kNum, kNum).ok());
    ASSERT_TRUE(vdb::scan::posting(query, vectors, posting0_or.value(), seen, counters, topk).ok());
    EXPECT_EQ(topk.items_.size(), 4U); // 3 owned + 1 overlap
#ifdef VDB_PAGE_COUNTING
    EXPECT_EQ(counters.pages_touched, 4U);
#endif

    // Reconstruct PostingDataView from the opened segment and write it back out to disk.
    auto posting1_or = guard.posting(1U);
    ASSERT_TRUE(posting1_or.ok()) << posting1_or.status().message();

    std::vector<std::uint64_t> owned_offsets{0U};
    std::vector<vdb::RowId> owned_rows;
    std::vector<std::uint64_t> overlap_offsets{0U};
    std::vector<vdb::RowId> overlap_rows;
    std::vector<float> overlap_dists;
    std::vector<float> radii;

    for (const vdb::PostingView& p : {posting0_or.value(), posting1_or.value()}) {
        owned_rows.insert(owned_rows.end(), p.owned.begin(), p.owned.end());
        owned_offsets.push_back(owned_rows.size());
        overlap_rows.insert(overlap_rows.end(), p.overlap_rows.begin(), p.overlap_rows.end());
        overlap_offsets.push_back(overlap_rows.size());
        overlap_dists.insert(overlap_dists.end(), p.overlap_distances.begin(),
                             p.overlap_distances.end());
        radii.push_back(p.radius);
    }

    const vdb::routing::HierarchyView hierarchy = guard.hierarchy();
    ASSERT_EQ(hierarchy.levels.size(), 2U);

    vdb::segment_io::SegmentWriteInput input{
        .postings =
            {
                .vectors = blk_or.value(),
                .ids = observed_ids,
                .owned = {owned_offsets, owned_rows},
                .overlap_rows = {overlap_offsets, overlap_rows},
                .overlap_distances = overlap_dists,
                .centroids = hierarchy.levels[0].centroids,
                .radii = radii,
                .rows_clustered = true,
            },
        .hierarchy = hierarchy,
        .metadata = {},
    };

    vdb::segment_io::SegmentWriteOptions options;
    options.id = 7U;
    options.level = 1U;
    options.config.dimension = kDim;
    options.config.seal_threshold = 1000U;
    options.config.seed = 20261221U;
    options.config.branching_factor = 4U;
    options.config.merge_factor = 2U;
    options.config.foreground_threads = 1U;
    options.config.background_threads = 1U;
    options.config.max_pending_merges = 2U;
    options.config.metadata_size_cap = 65536U;
    options.config.durability = vdb::Durability::explicit_flush;
    options.config.backpressure = vdb::Backpressure::block_inserts;

    const fs::path roundtrip_dir = temp_dir_ / "roundtrip";
    fs::create_directories(roundtrip_dir);
    ASSERT_TRUE(vdb::segment_io::write_segment(roundtrip_dir, input, options).ok());

    const std::array<const char*, 8> segment_files = {
        "base.vecs",        "base.ids",      "postings.offsets", "postings.owned",
        "postings.overlap", "centroids.bin", "hierarchy.bin",    "manifest.json",
    };
    for (const char* name : segment_files) {
        SCOPED_TRACE(name);
        EXPECT_EQ(read_all_bytes(roundtrip_dir / name), read_all_bytes(python_segment_dir / name));
    }

    // Verify internals::VectorStore with Python-built `.vdbvec` + `base.ids` matches byte for byte.
    auto vdbvec_or = vdb::internals::VectorStore::open_file(vdb::internals::VecStorePaths{
        fixture_root_ / "sample.vdbvec", python_segment_dir / "base.ids"});
    ASSERT_TRUE(vdbvec_or.ok()) << vdbvec_or.status().message();
    const vdb::internals::VectorStore& vdbvec_store = vdbvec_or.value();
    ASSERT_EQ(vdbvec_store.size(), kNum);
    ASSERT_EQ(vdbvec_store.dimension(), kDim);
    ASSERT_EQ(vdbvec_store.stride(), kStride);
    for (std::uint32_t row = 0; row < kNum; ++row) {
        EXPECT_EQ(vdbvec_store.id(row).value(), expected_ids[row]);
        const auto seg_row = vectors.at(row).value();
        const auto vdb_row = vdbvec_store.at(row).value();
        ASSERT_EQ(seg_row.size(), vdb_row.size());
        EXPECT_TRUE(std::equal(seg_row.begin(), seg_row.end(), vdb_row.begin()));
    }
}

} // namespace
