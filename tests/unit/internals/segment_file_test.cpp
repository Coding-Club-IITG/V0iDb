#include "binary_encoding.hpp"
#include "segment_file.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace vdb::segment_io {
namespace {

// Test substitutes exercise the contract without implementing OS operations.
class MemoryWriter final : public WritableFile {
  public:
    std::vector<std::byte> bytes;
    std::vector<std::string> calls;
    int fail_append = -1;
    int append_count = 0;
    bool fail_sync = false;
    bool fail_close = false;

    Status append(Blob input) override {
        calls.push_back("append");
        if (append_count++ == fail_append) {
            return {StatusCode::io_error, "append failed"};
        }
        bytes.insert(bytes.end(), input.begin(), input.end());
        return {};
    }
    Status sync() override {
        calls.push_back("sync");
        return fail_sync ? Status{StatusCode::io_error, "sync failed"} : Status{};
    }
    Status close() override {
        calls.push_back("close");
        return fail_close ? Status{StatusCode::io_error, "close failed"} : Status{};
    }
};

class MemoryMapping final : public MappedFile {
  public:
    std::vector<std::byte> data;
    Blob bytes() const noexcept override { return data; }
    StatusOr<std::span<std::byte>> writable_bytes() override {
        return Status{StatusCode::failed_precondition, "read-only mapping"};
    }
    Status grow(std::size_t) override {
        return {StatusCode::failed_precondition, "read-only mapping"};
    }
    Status flush() override { return {}; }
};

class SegmentFileTest : public testing::Test {
  protected:
    MemoryWriter writer;
    MemoryMapping mapping;
    WrittenFileInfo written;

    void SetUp() override {
        const std::array first{std::byte{1}, std::byte{2}};
        const std::array second{std::byte{3}};
        const std::array<Blob, 3> chunks{first, Blob{}, second};
        auto result = write_binary_file(writer, {FileKind::vectors, 3, 32}, chunks);
        ASSERT_TRUE(result.ok());
        written = result.value();
        mapping.data = writer.bytes;
    }

    void repair_header_crc() {
        auto header = std::span(mapping.data).first(64);
        ASSERT_TRUE(binary::write_u32(header.subspan(56, 4), 0).ok());
        ASSERT_TRUE(binary::write_u32(header.subspan(56, 4), binary::crc32c(header)).ok());
    }
};

TEST_F(SegmentFileTest, RoundTripBorrowsPayloadAndPreservesCounts) {
    auto result = read_binary_file(mapping, FileKind::vectors);
    ASSERT_TRUE(result.ok());
    EXPECT_EQ(result.value().info.kind, FileKind::vectors);
    EXPECT_EQ(result.value().info.count, 3u);
    EXPECT_EQ(result.value().info.auxiliary_count, 32u);
    ASSERT_EQ(result.value().payload.size(), 3u);
    EXPECT_EQ(result.value().payload.data(), mapping.data.data() + 64);
    EXPECT_EQ(result.value().payload[0], std::byte{1});
    EXPECT_EQ(result.value().payload[2], std::byte{3});
    EXPECT_EQ(written.size, 67u);
    EXPECT_TRUE(verify_file_crc(mapping, written.crc32c).ok());
    const std::vector<std::string> expected{"append", "append", "append", "sync", "close"};
    EXPECT_EQ(writer.calls, expected);
}

TEST_F(SegmentFileTest, HeaderHasKnownMagicVersionAndZeroReservedBytes) {
    const std::array magic{std::byte{'V'}, std::byte{'0'}, std::byte{'I'}, std::byte{'D'},
                           std::byte{'B'}, std::byte{'S'}, std::byte{'E'}, std::byte{'G'}};
    for (std::size_t i = 0; i < magic.size(); ++i) {
        EXPECT_EQ(mapping.data[i], magic[i]);
    }
    EXPECT_EQ(mapping.data[8], std::byte{1});
    EXPECT_EQ(mapping.data[16], std::byte{64});
    for (std::size_t i = 48; i < 56; ++i) {
        EXPECT_EQ(mapping.data[i], std::byte{0});
    }
    for (std::size_t i = 60; i < 64; ++i) {
        EXPECT_EQ(mapping.data[i], std::byte{0});
    }
}

TEST_F(SegmentFileTest, RejectsEveryTruncatedHeader) {
    const auto original = mapping.data;
    for (std::size_t size = 0; size < 64; ++size) {
        SCOPED_TRACE(size);
        mapping.data = original;
        mapping.data.resize(size);
        auto result = read_binary_file(mapping, FileKind::vectors);
        ASSERT_FALSE(result.ok());
        EXPECT_EQ(result.status().code(), StatusCode::corrupt_data);
    }
}

TEST_F(SegmentFileTest, RejectsHeaderCorruptionAtEveryByte) {
    for (std::size_t i = 0; i < 64; ++i) {
        SCOPED_TRACE(i);
        mapping.data = writer.bytes;
        mapping.data[i] ^= std::byte{1};
        auto result = read_binary_file(mapping, FileKind::vectors);
        ASSERT_FALSE(result.ok());
        EXPECT_EQ(result.status().code(), StatusCode::corrupt_data);
    }
}

TEST_F(SegmentFileTest, RejectsTruncatedAndTrailingPayload) {
    mapping.data.pop_back();
    auto truncated = read_binary_file(mapping, FileKind::vectors);
    ASSERT_FALSE(truncated.ok());
    EXPECT_EQ(truncated.status().code(), StatusCode::corrupt_data);
    mapping.data = writer.bytes;
    mapping.data.push_back(std::byte{0});
    auto trailing = read_binary_file(mapping, FileKind::vectors);
    ASSERT_FALSE(trailing.ok());
    EXPECT_EQ(trailing.status().code(), StatusCode::corrupt_data);
}

TEST_F(SegmentFileTest, RejectsWrongKindAndUnsupportedVersion) {
    auto wrong_kind = read_binary_file(mapping, FileKind::ids);
    ASSERT_FALSE(wrong_kind.ok());
    EXPECT_EQ(wrong_kind.status().code(), StatusCode::corrupt_data);
    ASSERT_TRUE(binary::write_u32(std::span(mapping.data).subspan(8, 4), 2).ok());
    repair_header_crc();
    auto version = read_binary_file(mapping, FileKind::vectors);
    ASSERT_FALSE(version.ok());
    EXPECT_EQ(version.status().code(), StatusCode::failed_precondition);
}

TEST_F(SegmentFileTest, RejectsReservedFieldsAndHeaderSizeEvenWithValidCrc) {
    for (const auto offset : {16u, 48u, 60u}) {
        mapping.data = writer.bytes;
        mapping.data[offset] ^= std::byte{1};
        repair_header_crc();
        auto result = read_binary_file(mapping, FileKind::vectors);
        ASSERT_FALSE(result.ok());
        EXPECT_EQ(result.status().code(), StatusCode::corrupt_data);
    }
}

TEST_F(SegmentFileTest, LazyOpenDoesNotCheckFullPayloadCrc) {
    mapping.data.back() ^= std::byte{1};
    EXPECT_TRUE(read_binary_file(mapping, FileKind::vectors).ok());
    EXPECT_EQ(verify_file_crc(mapping, written.crc32c).code(), StatusCode::corrupt_data);
}

TEST(SegmentFileWriterTest, SupportsEmptyPayload) {
    MemoryWriter writer;
    auto written = write_binary_file(writer, {FileKind::metadata_bytes, 0, 0}, {});
    ASSERT_TRUE(written.ok());
    MemoryMapping mapping;
    mapping.data = writer.bytes;
    auto read = read_binary_file(mapping, FileKind::metadata_bytes);
    ASSERT_TRUE(read.ok());
    EXPECT_TRUE(read.value().payload.empty());
    EXPECT_EQ(written.value().size, 64u);
}

TEST(SegmentFileWriterTest, PropagatesAppendSyncAndCloseErrors) {
    const std::array payload{std::byte{42}};
    const std::array<Blob, 1> chunks{payload};
    for (int failure = 0; failure < 4; ++failure) {
        SCOPED_TRACE(failure);
        MemoryWriter writer;
        writer.fail_append = failure < 2 ? failure : -1;
        writer.fail_sync = failure == 2;
        writer.fail_close = failure == 3;
        auto result = write_binary_file(writer, {FileKind::vectors, 1, 32}, chunks);
        ASSERT_FALSE(result.ok());
        EXPECT_EQ(result.status().code(), StatusCode::io_error);
        ASSERT_FALSE(writer.calls.empty());
        EXPECT_EQ(writer.calls.back(), "close");
        const std::vector<std::string> header_failure{"append", "close"};
        const std::vector<std::string> payload_failure{"append", "append", "close"};
        const std::vector<std::string> sync_or_close_failure{"append", "append", "sync", "close"};
        EXPECT_EQ(writer.calls, failure == 0   ? header_failure
                                : failure == 1 ? payload_failure
                                               : sync_or_close_failure);
    }
}

TEST(SegmentFileWriterTest, PreservesOriginalErrorWhenCloseAlsoFails) {
    MemoryWriter writer;
    writer.fail_append = 0;
    writer.fail_close = true;
    auto result = write_binary_file(writer, {FileKind::vectors, 0, 0}, {});
    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().message(), "append failed");
}

TEST(SegmentFileWriterTest, RejectsUnknownKindBeforeAppending) {
    MemoryWriter writer;
    // Deliberately exercise rejection of an invalid file kind.
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    auto result = write_binary_file(writer, {static_cast<FileKind>(0), 0, 0}, {});
    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code(), StatusCode::invalid_argument);
    const std::vector<std::string> expected{"close"};
    EXPECT_EQ(writer.calls, expected);
    EXPECT_TRUE(writer.bytes.empty());
}

} // namespace
} // namespace vdb::segment_io
