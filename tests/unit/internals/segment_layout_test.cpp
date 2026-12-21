#include "binary_encoding.hpp"
#include "segment_layout.hpp"

#include <gtest/gtest.h>

#include <array>
#include <limits>
#include <vector>

namespace vdb::segment_io {
namespace {

class MemoryFile final : public WritableFile, public MappedFile {
  public:
    std::vector<std::byte> data;
    bool synced = false;
    bool closed = false;
    Status append(Blob bytes) override {
        data.insert(data.end(), bytes.begin(), bytes.end());
        return {};
    }
    Status sync() override {
        synced = true;
        return {};
    }
    Status close() override {
        closed = true;
        return {};
    }
    Blob bytes() const noexcept override { return data; }
    StatusOr<std::span<std::byte>> writable_bytes() override {
        return Status{StatusCode::failed_precondition, "read only"};
    }
    Status grow(std::size_t) override { return {StatusCode::unimplemented, "not used"}; }
    Status flush() override { return {}; }
};

class SegmentLayoutTest : public testing::Test {
  protected:
    std::vector<std::uint8_t> vectors = std::vector<std::uint8_t>(128, 0);
    std::array<VecId, 4> ids{0x0123456789ABCDEFULL, 2, 3, 4};
    std::array<std::uint64_t, 3> offsets{0, 2, 4};
    std::array<RowId, 4> owned{0, 1, 2, 3};
    std::array<std::uint64_t, 3> overlap_offsets{0, 1, 2};
    std::array<RowId, 2> overlap{2, 1};
    std::array<float, 2> distances{2.25F, 2.25F};
    std::vector<float> centroids = std::vector<float>(64, 0);
    std::array<float, 2> radii{0.5F, 0.5F};
    const CoreShape shape{4, 2, 1, 32};

    void SetUp() override {
        vectors[32] = 1;
        vectors[64] = 2;
        vectors[96] = 3;
        centroids[0] = 0.5F;
        centroids[32] = 2.5F;
    }
    PostingDataView view() const {
        return {{vectors, 4, 1, 32},
                ids,
                {offsets, owned},
                {overlap_offsets, overlap},
                distances,
                {centroids, 2, 1, 32},
                radii,
                true};
    }
};

TEST_F(SegmentLayoutTest, AllSixFilesRoundTripThroughWriterAndMappedReader) {
    for (const auto kind : {FileKind::vectors, FileKind::ids, FileKind::owned_offsets,
                            FileKind::owned_rows, FileKind::overlap, FileKind::centroids}) {
        SCOPED_TRACE(static_cast<unsigned>(kind));
        MemoryFile file;
        auto written = write_core_file(file, view(), kind);
        ASSERT_TRUE(written.ok()) << written.status().message();
        EXPECT_TRUE(file.synced);
        EXPECT_TRUE(file.closed);
        EXPECT_TRUE(verify_file_crc(file, written.value().crc32c).ok());
        auto envelope = read_binary_file(file, kind);
        ASSERT_TRUE(envelope.ok());
        auto sections = read_core_sections(envelope.value(), shape);
        ASSERT_TRUE(sections.ok()) << sections.status().message();
        EXPECT_EQ(sections.value().primary.data(), file.data.data() + 64);
    }
}

TEST_F(SegmentLayoutTest, IdsAndOwnedRowsHavePortableWidthsAndKnownBytes) {
    auto encoded = encode_core_file(view(), FileKind::ids);
    ASSERT_TRUE(encoded.ok());
    ASSERT_EQ(encoded.value().payload.size(), 32u);
    EXPECT_EQ(encoded.value().payload[0], std::byte{0xEF});
    EXPECT_EQ(encoded.value().payload[7], std::byte{0x01});
    auto rows = encode_core_file(view(), FileKind::owned_rows);
    ASSERT_TRUE(rows.ok());
    ASSERT_EQ(rows.value().payload.size(), 16u);
    EXPECT_EQ(rows.value().payload[4], std::byte{1});
    EXPECT_EQ(rows.value().payload[12], std::byte{3});
}

TEST_F(SegmentLayoutTest, OverlapUsesSeparateAlignedBlocksAndZeroPadding) {
    auto encoded = encode_core_file(view(), FileKind::overlap);
    ASSERT_TRUE(encoded.ok());
    auto& payload = encoded.value().payload;
    ASSERT_EQ(payload.size(), 136u);
    auto sections = read_core_sections({encoded.value().info, payload}, shape);
    ASSERT_TRUE(sections.ok());
    EXPECT_EQ(sections.value().secondary.data() - payload.data(), 64);
    EXPECT_EQ(sections.value().tertiary.data() - payload.data(), 128);
    EXPECT_EQ(binary::read_u32(sections.value().secondary).value(), 2u);
    EXPECT_EQ(binary::read_f32(sections.value().tertiary).value(), 2.25F);
    for (std::size_t i = 24; i < 64; ++i) {
        EXPECT_EQ(payload[i], std::byte{0});
    }
    for (std::size_t i = 72; i < 128; ++i) {
        EXPECT_EQ(payload[i], std::byte{0});
    }
}

TEST_F(SegmentLayoutTest, CentroidsHaveSeparateAlignedUnsquaredRadii) {
    auto encoded = encode_core_file(view(), FileKind::centroids);
    ASSERT_TRUE(encoded.ok());
    auto sections = read_core_sections({encoded.value().info, encoded.value().payload}, shape);
    ASSERT_TRUE(sections.ok());
    EXPECT_EQ(sections.value().primary.size(), 256u);
    EXPECT_EQ(sections.value().secondary.data() - encoded.value().payload.data(), 256);
    EXPECT_EQ(sections.value().secondary.size(), 8u);
    EXPECT_EQ(binary::read_f32(sections.value().secondary).value(), 0.5F);
}

TEST_F(SegmentLayoutTest, EmptyOverlapRemainsValid) {
    const std::array<std::uint64_t, 3> empty_offsets{0, 0, 0};
    auto input = view();
    input.overlap_rows = {empty_offsets, {}};
    input.overlap_distances = {};
    auto encoded = encode_core_file(input, FileKind::overlap);
    ASSERT_TRUE(encoded.ok());
    auto sections = read_core_sections({encoded.value().info, encoded.value().payload}, shape);
    ASSERT_TRUE(sections.ok());
    EXPECT_TRUE(sections.value().secondary.empty());
    EXPECT_TRUE(sections.value().tertiary.empty());
}

TEST_F(SegmentLayoutTest, RejectsBadOffsetsWithoutReadingRows) {
    for (const auto kind : {FileKind::owned_offsets, FileKind::overlap}) {
        auto encoded = encode_core_file(view(), kind);
        ASSERT_TRUE(encoded.ok());
        auto& payload = encoded.value().payload;
        ASSERT_TRUE(binary::write_u64(std::span(payload).subspan(8, 8),
                                      std::numeric_limits<std::uint64_t>::max())
                        .ok());
        auto read = read_core_sections({encoded.value().info, payload}, shape);
        ASSERT_FALSE(read.ok());
        EXPECT_EQ(read.status().code(), StatusCode::corrupt_data);
    }
}

TEST_F(SegmentLayoutTest, RejectsManifestCountAndPayloadSizeMismatches) {
    auto encoded = encode_core_file(view(), FileKind::centroids);
    ASSERT_TRUE(encoded.ok());
    auto info = encoded.value().info;
    ++info.count;
    EXPECT_FALSE(read_core_sections({info, encoded.value().payload}, shape).ok());
    auto payload = encoded.value().payload;
    payload.pop_back();
    EXPECT_FALSE(read_core_sections({encoded.value().info, payload}, shape).ok());
    payload = encoded.value().payload;
    payload.push_back(std::byte{0});
    EXPECT_FALSE(read_core_sections({encoded.value().info, payload}, shape).ok());
    auto bad_shape = shape;
    bad_shape.padded_dimension = 0;
    EXPECT_FALSE(
        read_core_sections({encoded.value().info, encoded.value().payload}, bad_shape).ok());
}

TEST_F(SegmentLayoutTest, RejectsInvalidWriterInputAndUnsupportedKinds) {
    auto input = view();
    input.overlap_distances = {};
    MemoryFile file;
    auto written = write_core_file(file, input, FileKind::overlap);
    ASSERT_FALSE(written.ok());
    EXPECT_TRUE(file.closed);
    EXPECT_TRUE(file.data.empty());
    auto unsupported = encode_core_file(view(), FileKind::hierarchy);
    ASSERT_FALSE(unsupported.ok());
    EXPECT_EQ(unsupported.status().code(), StatusCode::invalid_argument);
}

} // namespace
} // namespace vdb::segment_io
