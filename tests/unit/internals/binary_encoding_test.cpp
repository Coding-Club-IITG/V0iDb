#include "binary_encoding.hpp"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace vdb::binary {
namespace {

TEST(BinaryEncodingTest, U32MatchesKnownLittleEndianBytes) {
    const std::array expected{std::byte{0x78}, std::byte{0x56}, std::byte{0x34}, std::byte{0x12}};
    std::array<std::byte, 4> output{};
    ASSERT_TRUE(write_u32(output, 0x12345678U).ok());
    EXPECT_EQ(output, expected);
    auto decoded = read_u32(expected);
    ASSERT_TRUE(decoded.ok());
    EXPECT_EQ(decoded.value(), 0x12345678U);
}

TEST(BinaryEncodingTest, U64MatchesKnownLittleEndianBytes) {
    const std::array expected{std::byte{0xEF}, std::byte{0xCD}, std::byte{0xAB}, std::byte{0x89},
                              std::byte{0x67}, std::byte{0x45}, std::byte{0x23}, std::byte{0x01}};
    std::array<std::byte, 8> output{};
    ASSERT_TRUE(write_u64(output, 0x0123456789ABCDEFULL).ok());
    EXPECT_EQ(output, expected);
    auto decoded = read_u64(expected);
    ASSERT_TRUE(decoded.ok());
    EXPECT_EQ(decoded.value(), 0x0123456789ABCDEFULL);
}

TEST(BinaryEncodingTest, HandlesIntegerExtremes) {
    std::array<std::byte, 8> output{};
    for (const auto value : {std::uint64_t{0}, std::numeric_limits<std::uint64_t>::max()}) {
        ASSERT_TRUE(write_u64(output, value).ok());
        auto decoded = read_u64(output);
        ASSERT_TRUE(decoded.ok());
        EXPECT_EQ(decoded.value(), value);
        for (const auto byte : output) {
            EXPECT_EQ(byte, value == 0 ? std::byte{0} : std::byte{0xFF});
        }
    }
    for (const auto value : {std::uint32_t{0}, std::numeric_limits<std::uint32_t>::max()}) {
        ASSERT_TRUE(write_u32(output, value).ok());
        auto decoded = read_u32(output);
        ASSERT_TRUE(decoded.ok());
        EXPECT_EQ(decoded.value(), value);
    }
}

TEST(BinaryEncodingTest, FloatMatchesKnownBinary32Bytes) {
    const std::array expected{std::byte{0}, std::byte{0}, std::byte{0x80}, std::byte{0x3F}};
    std::array<std::byte, 4> output{};
    ASSERT_TRUE(write_f32(output, 1.0F).ok());
    EXPECT_EQ(output, expected);
    auto decoded = read_f32(expected);
    ASSERT_TRUE(decoded.ok());
    EXPECT_EQ(decoded.value(), 1.0F);
}

TEST(BinaryEncodingTest, PreservesFloatBitsIncludingNegativeZeroAndSpecialValues) {
    // This low-level codec preserves bits. Segment validation rejects NaN/Inf.
    const std::array<std::uint32_t, 7> patterns{0x00000000U, 0x80000000U, 0x00000001U, 0xBF800000U,
                                                0x7F7FFFFFU, 0x7F800000U, 0x7FC12345U};
    for (const auto bits : patterns) {
        SCOPED_TRACE(bits);
        std::array<std::byte, 4> output{};
        ASSERT_TRUE(write_f32(output, std::bit_cast<float>(bits)).ok());
        auto decoded = read_f32(output);
        ASSERT_TRUE(decoded.ok());
        EXPECT_EQ(std::bit_cast<std::uint32_t>(decoded.value()), bits);
    }
}

TEST(BinaryEncodingTest, ShortWritesFailWithoutChangingAnyBytes) {
    std::array<std::byte, 8> output;
    output.fill(std::byte{0xAA});
    const auto original = output;
    for (std::size_t length = 0; length < 8; ++length) {
        auto short_output = std::span(output).first(length);
        EXPECT_EQ(write_u64(short_output, 42).code(), StatusCode::invalid_argument);
        EXPECT_EQ(output, original);
        if (length < 4) {
            EXPECT_EQ(write_u32(short_output, 42).code(), StatusCode::invalid_argument);
            EXPECT_EQ(write_f32(short_output, 1).code(), StatusCode::invalid_argument);
            EXPECT_EQ(output, original);
        }
    }
}

TEST(BinaryEncodingTest, ShortReadsReturnCorruptData) {
    const std::array<std::byte, 8> input{};
    for (std::size_t length = 0; length < 8; ++length) {
        const auto short_input = Blob(input).first(length);
        auto u64 = read_u64(short_input);
        ASSERT_FALSE(u64.ok());
        EXPECT_EQ(u64.status().code(), StatusCode::corrupt_data);
        if (length < 4) {
            auto u32 = read_u32(short_input);
            auto f32 = read_f32(short_input);
            ASSERT_FALSE(u32.ok());
            ASSERT_FALSE(f32.ok());
            EXPECT_EQ(u32.status().code(), StatusCode::corrupt_data);
            EXPECT_EQ(f32.status().code(), StatusCode::corrupt_data);
        }
    }
}

TEST(BinaryEncodingTest, SupportsUnalignedSlicesAndPreservesSurroundingBytes) {
    std::array<std::byte, 10> output;
    output.fill(std::byte{0xAA});
    auto slice = std::span(output).subspan(1);
    ASSERT_TRUE(write_u64(slice, 0x0123456789ABCDEFULL).ok());
    EXPECT_EQ(output.front(), std::byte{0xAA});
    EXPECT_EQ(output.back(), std::byte{0xAA});
    auto decoded = read_u64(slice);
    ASSERT_TRUE(decoded.ok());
    EXPECT_EQ(decoded.value(), 0x0123456789ABCDEFULL);
}

TEST(BinaryEncodingTest, Crc32cMatchesKnownCheckValues) {
    // Standard CRC-32C check string: ASCII "123456789".
    const std::array<std::byte, 9> digits{std::byte{0x31}, std::byte{0x32}, std::byte{0x33},
                                          std::byte{0x34}, std::byte{0x35}, std::byte{0x36},
                                          std::byte{0x37}, std::byte{0x38}, std::byte{0x39}};
    EXPECT_EQ(crc32c({}), 0U);
    EXPECT_EQ(crc32c(digits), 0xE3069283U);
    // Binary check vectors also exercise bytes above ASCII's range.
    std::array<std::byte, 32> bytes{};
    EXPECT_EQ(crc32c(bytes), 0x8A9136AAU);
    bytes.fill(std::byte{0xFF});
    EXPECT_EQ(crc32c(bytes), 0x62A8AB43U);
}

TEST(BinaryEncodingTest, ChunkedCrcMatchesWholeInputAtEverySplit) {
    const std::array<std::byte, 9> input{std::byte{0x31}, std::byte{0x32}, std::byte{0x33},
                                         std::byte{0x34}, std::byte{0x35}, std::byte{0x36},
                                         std::byte{0x37}, std::byte{0x38}, std::byte{0x39}};
    const Blob bytes(input);
    for (std::size_t split = 0; split <= bytes.size(); ++split) {
        SCOPED_TRACE(split);
        const auto first_crc = crc32c(bytes.first(split));
        EXPECT_EQ(crc32c(bytes.subspan(split), first_crc), 0xE3069283U);
        EXPECT_EQ(crc32c({}, first_crc), first_crc);
    }
}

} // namespace
} // namespace vdb::binary
