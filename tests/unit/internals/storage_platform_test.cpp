#include "internals/crc32c.h"
#include "internals/mapped_file.h"
#include "internals/page_counter.h"
#include "internals/platform/platform.h"
#include "internals/sift1m_io.h"
#include "internals/vector_store.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace vdb::internals {
namespace {

namespace fs = std::filesystem;

class InternalsStorageTest : public ::testing::Test {
  protected:
    void SetUp() override {
        static std::atomic<std::uint64_t> counter{0};
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        temp_dir_ = fs::temp_directory_path() / ("vdb_internals_test_" + std::string(info->name()) +
                                                 "_" + std::to_string(counter.fetch_add(1U)));
        fs::create_directories(temp_dir_);
    }

    void TearDown() override {
        std::error_code ec;
        fs::remove_all(temp_dir_, ec);
    }

    fs::path temp_dir_;
};
void write_bvecs(const fs::path& path, vdb::internals::VecStoreShape shape,
                 std::uint8_t seed_offset = 0U) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out.is_open());
    for (std::uint32_t i = 0; i < shape.num_vectors; ++i) {
        out.write(reinterpret_cast<const char*>(&shape.logical_dim), sizeof(shape.logical_dim));
        std::vector<std::uint8_t> row(shape.logical_dim);
        for (std::uint32_t d = 0; d < shape.logical_dim; ++d) {
            row[d] = static_cast<std::uint8_t>((i * 13U + d * 7U + seed_offset) & 0xFFU);
        }
        out.write(reinterpret_cast<const char*>(row.data()),
                  static_cast<std::streamsize>(shape.logical_dim));
    }
    ASSERT_TRUE(out.good());
}

void write_fvecs(const fs::path& path, vdb::internals::VecStoreShape shape) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out.is_open());
    for (std::uint32_t i = 0; i < shape.num_vectors; ++i) {
        out.write(reinterpret_cast<const char*>(&shape.logical_dim), sizeof(shape.logical_dim));
        std::vector<float> row(shape.logical_dim);
        for (std::uint32_t d = 0; d < shape.logical_dim; ++d) {
            row[d] = static_cast<float>((i * 5U + d * 3U) % 256U);
        }
        out.write(reinterpret_cast<const char*>(row.data()),
                  static_cast<std::streamsize>(shape.logical_dim * sizeof(float)));
    }
    ASSERT_TRUE(out.good());
}

TEST_F(InternalsStorageTest, ConvertBvecsAndFvecsZeroCopyRoundTrip) {
    constexpr std::uint32_t kNum = 100U;
    constexpr std::uint32_t kDim = 128U;

    const fs::path bvecs_path = temp_dir_ / "sample.bvecs";
    const fs::path vdb_from_bvecs = temp_dir_ / "from_bvecs.vdbvec";
    write_bvecs(bvecs_path, {kNum, kDim});

    auto conv_or = convert_bvecs_to_vdbvec(bvecs_path, vdb_from_bvecs, kDim);
    ASSERT_TRUE(conv_or.ok()) << conv_or.status().message();
    const ConvertResult& conv = conv_or.value();
    EXPECT_EQ(conv.num_vectors, kNum);
    EXPECT_EQ(conv.logical_dim, kDim);
    EXPECT_EQ(conv.padded_dim, 128U);
    EXPECT_EQ(conv.file_size, 64ULL + static_cast<std::uint64_t>(kNum) * 128ULL);

    auto mapped_or = MappedFile::open(vdb_from_bvecs);
    ASSERT_TRUE(mapped_or.ok());
    EXPECT_EQ(
        crc32c(std::span<const std::uint8_t>(mapped_or.value().data(), mapped_or.value().size())),
        conv.whole_file_crc32c);

    auto store_or = VectorStore::open_file(vdb_from_bvecs);
    ASSERT_TRUE(store_or.ok()) << store_or.status().message();
    const VectorStore& store = store_or.value();
    EXPECT_EQ(store.size(), kNum);
    EXPECT_EQ(store.dimension(), kDim);
    EXPECT_EQ(store.stride(), 128U);

    auto blk_or = store.block(0U, kNum);
    ASSERT_TRUE(blk_or.ok());
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(blk_or.value().data.data()) % 64U, 0U);

    for (std::uint32_t i = 0; i < kNum; ++i) {
        auto row_or = store.at(i);
        ASSERT_TRUE(row_or.ok());
        for (std::uint32_t d = 0; d < kDim; ++d) {
            EXPECT_EQ(row_or.value()[d], static_cast<std::uint8_t>((i * 13U + d * 7U) & 0xFFU));
        }
    }

    const fs::path fvecs_path = temp_dir_ / "sample.fvecs";
    const fs::path vdb_from_fvecs = temp_dir_ / "from_fvecs.vdbvec";
    write_fvecs(fvecs_path, {32U, kDim});
    auto fconv_or = convert_fvecs_to_vdbvec(fvecs_path, vdb_from_fvecs, kDim);
    ASSERT_TRUE(fconv_or.ok()) << fconv_or.status().message();

    auto fstore_or = VectorStore::open_file(vdb_from_fvecs);
    ASSERT_TRUE(fstore_or.ok());
    auto row0 = fstore_or.value().at(0U);
    ASSERT_TRUE(row0.ok());
    EXPECT_EQ(row0.value()[1], 3U);
}

TEST_F(InternalsStorageTest, PaddingAlignmentAndBoundsSafety) {
    const std::array<std::uint32_t, 6> dims = {1U, 31U, 33U, 96U, 100U, 127U};
    for (const std::uint32_t dim : dims) {
        const fs::path raw = temp_dir_ / ("d_" + std::to_string(dim) + ".bvecs");
        const fs::path out = temp_dir_ / ("d_" + std::to_string(dim) + ".vdbvec");
        write_bvecs(raw, {17U, dim});
        ASSERT_TRUE(convert_bvecs_to_vdbvec(raw, out, dim).ok());

        auto store_or = VectorStore::open_file(out);
        ASSERT_TRUE(store_or.ok());
        const VectorStore& store = store_or.value();
        EXPECT_EQ(store.stride() % 32U, 0U);

        auto blk_or = store.block(0U, store.size());
        ASSERT_TRUE(blk_or.ok());
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(blk_or.value().data.data()) % 64U, 0U);

        for (std::uint64_t i = 0; i < store.size(); ++i) {
            auto row_or = store.at(i);
            ASSERT_TRUE(row_or.ok());
            EXPECT_EQ(reinterpret_cast<std::uintptr_t>(row_or.value().data()) % 32U, 0U);
            for (std::uint32_t p = dim; p < store.stride(); ++p) {
                EXPECT_EQ(row_or.value()[p], 0U);
            }
        }

        EXPECT_FALSE(store.block(std::numeric_limits<RowId>::max() - 5U, 10U).ok());
    }

    alignas(64) std::array<std::uint8_t, 128> buf{};
    auto unaligned_or = VectorStore::from_aligned_span(
        std::span<const std::uint8_t>(buf.data() + 1U, 64U), {2U, 32U});
    EXPECT_FALSE(unaligned_or.ok());
    EXPECT_EQ(unaligned_or.status().code(), StatusCode::invalid_argument);
}

TEST_F(InternalsStorageTest, RejectsEmptyTruncatedAndCorruptedFiles) {
    const fs::path empty_path = temp_dir_ / "empty.vdbvec";
    {
        std::ofstream out(empty_path, std::ios::binary);
    }
    EXPECT_FALSE(MappedFile::open(empty_path).ok());
    EXPECT_FALSE(VectorStore::open_file(empty_path).ok());

    const fs::path raw = temp_dir_ / "valid.bvecs";
    const fs::path valid = temp_dir_ / "valid.vdbvec";
    write_bvecs(raw, {64U, 128U});
    ASSERT_TRUE(convert_bvecs_to_vdbvec(raw, valid, 128U).ok());

    const fs::path trunc1 = temp_dir_ / "trunc1.vdbvec";
    fs::copy_file(valid, trunc1);
    fs::resize_file(trunc1, fs::file_size(trunc1) - 1U);
    auto trunc1_or = VectorStore::open_file(trunc1);
    EXPECT_FALSE(trunc1_or.ok());
    EXPECT_EQ(trunc1_or.status().code(), StatusCode::corrupt_data);

    const fs::path trunc4k = temp_dir_ / "trunc4k.vdbvec";
    fs::copy_file(valid, trunc4k);
    fs::resize_file(trunc4k, fs::file_size(trunc4k) - 4096U);
    EXPECT_FALSE(VectorStore::open_file(trunc4k).ok());

    const fs::path bad_crc = temp_dir_ / "bad_crc.vdbvec";
    fs::copy_file(valid, bad_crc);
    {
        std::fstream f(bad_crc, std::ios::binary | std::ios::in | std::ios::out);
        f.seekp(16);
        char b = 0;
        f.read(&b, 1);
        b ^= 0x01;
        f.seekp(16);
        f.write(&b, 1);
    }
    auto crc_or = VectorStore::open_file(bad_crc);
    EXPECT_FALSE(crc_or.ok());
    EXPECT_EQ(crc_or.status().code(), StatusCode::corrupt_data);

    const fs::path bad_dtype = temp_dir_ / "bad_dtype.vdbvec";
    fs::copy_file(valid, bad_dtype);
    {
        const VecStoreHeader hdr = make_vec_store_header({64U, 128U}, VecDType::kFloat32);
        std::fstream f(bad_dtype, std::ios::binary | std::ios::in | std::ios::out);
        f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    }
    auto dtype_or = VectorStore::open_file(bad_dtype);
    EXPECT_FALSE(dtype_or.ok());
    EXPECT_EQ(dtype_or.status().code(), StatusCode::invalid_argument);
}

TEST_F(InternalsStorageTest, AtomicReplaceUnmapDeleteAndOrphanCleanup) {
    const fs::path target = temp_dir_ / "MANIFEST";

    auto write_file = [](const fs::path& p, std::string_view text) {
        auto wf_or = platform::WritableFile::create_exclusive(p);
        ASSERT_TRUE(wf_or.ok()) << wf_or.status().message();
        auto& wf = wf_or.value();
        ASSERT_TRUE(wf.append(std::span<const std::uint8_t>(
                                  reinterpret_cast<const std::uint8_t*>(text.data()), text.size()))
                        .ok());
        ASSERT_TRUE(wf.flush().ok());
        ASSERT_TRUE(wf.close().ok());
    };

    write_file(target, "v1");
    const fs::path staging = platform::staging_path_for(target);
    write_file(staging, "v2_updated");
    ASSERT_TRUE(platform::atomic_replace(staging, target).ok());
    ASSERT_TRUE(platform::sync_directory(temp_dir_).ok());

    {
        std::ifstream in(target, std::ios::binary);
        std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        EXPECT_EQ(content, "v2_updated");
    }

    {
        auto mapped_or = MappedFile::open(target);
        ASSERT_TRUE(mapped_or.ok());
        mapped_or.value().close();
    }
    std::error_code ec;
    EXPECT_TRUE(fs::remove(target, ec)) << ec.message();

    const fs::path live_file = temp_dir_ / "live.vdbvec";
    const fs::path orphan_tmp = platform::staging_path_for(live_file);
    write_file(live_file, "live");
    write_file(orphan_tmp, "orphan");

    ASSERT_TRUE(platform::cleanup_orphaned_tmp_files(temp_dir_).ok());
    EXPECT_TRUE(fs::exists(live_file));
    EXPECT_FALSE(fs::exists(orphan_tmp));
}

TEST_F(InternalsStorageTest, PageCounterStraddleAndMultiThreadedDeterminism) {
    const fs::path raw = temp_dir_ / "pages.bvecs";
    const fs::path vdb = temp_dir_ / "pages.vdbvec";
    constexpr std::uint32_t kNum = 256U;
    write_bvecs(raw, {kNum, 128U});
    ASSERT_TRUE(convert_bvecs_to_vdbvec(raw, vdb, 128U).ok());

    auto store_or = VectorStore::open_file(vdb);
    ASSERT_TRUE(store_or.ok());
    const VectorStore& store = store_or.value();

#ifdef VDB_PAGE_COUNTING
    (void)exchange_tls_pages_touched();

    ASSERT_TRUE(store.at(31U).ok());
    EXPECT_EQ(exchange_tls_pages_touched(), 2U);
    EXPECT_EQ(exchange_tls_pages_touched(), 0U);

    std::uint64_t baseline = 0U;
    for (const std::size_t num_threads :
         {std::size_t{1}, std::size_t{2}, std::size_t{4}, std::size_t{16}}) {
        std::atomic<std::uint64_t> total{0U};
        std::vector<std::thread> workers;
        const std::size_t chunk = kNum / num_threads;

        for (std::size_t t = 0; t < num_threads; ++t) {
            workers.emplace_back([&, t]() {
                (void)exchange_tls_pages_touched();
                const std::size_t begin = t * chunk;
                const std::size_t end = (t + 1U == num_threads) ? kNum : begin + chunk;
                for (std::size_t i = begin; i < end; ++i) {
                    (void)store.at(i);
                }
                total.fetch_add(exchange_tls_pages_touched(), std::memory_order_relaxed);
            });
        }
        for (auto& w : workers) {
            w.join();
        }

        if (num_threads == 1U) {
            baseline = total.load();
            EXPECT_GT(baseline, kNum);
        } else {
            EXPECT_EQ(total.load(), baseline) << "Mismatch at thread count " << num_threads;
        }
    }
#endif
}

} // namespace
} // namespace vdb::internals