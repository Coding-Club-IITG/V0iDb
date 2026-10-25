#include "vdb/config.hpp"
#include "vdb/types.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
// Fixture integers are little-endian, independent of host layout.
std::uint64_t read_uint(std::istream& input, unsigned bytes) {
    std::uint64_t value = 0;
    for (unsigned i = 0; i < bytes; ++i) {
        const auto byte = input.get();
        if (byte == std::char_traits<char>::eof()) {
            throw std::runtime_error("truncated fixture");
        }
        value |= static_cast<std::uint64_t>(static_cast<unsigned char>(byte)) << (8 * i);
    }
    return value;
}

vdb::Result read_result(std::istream& input) {
    const auto id = read_uint(input, 8);
    const auto distance = read_uint(input, 4);
    if (distance > static_cast<std::uint64_t>(std::numeric_limits<vdb::ScanDistance>::max())) {
        throw std::runtime_error("invalid scan distance");
    }
    return {id, static_cast<vdb::ScanDistance>(distance)};
}

struct DimensionCase {
    std::uint32_t dimension;
    std::uint32_t expected;
};

class FoundationOracleTest : public testing::Test {
  protected:
    void SetUp() override {
        std::ifstream input(VDB_FOUNDATION_FIXTURE, std::ios::binary);
        ASSERT_TRUE(input.is_open()) << "Cannot open " << VDB_FOUNDATION_FIXTURE;
        char tag[8]{};
        input.read(tag, 8);
        ASSERT_EQ(std::string(tag, 8), "VDBIFC01");
        ASSERT_EQ(read_uint(input, 8), 20261025U);
        const auto dimension_count = read_uint(input, 4);
        const auto result_count = read_uint(input, 4);
        ASSERT_GT(dimension_count, 0U);
        ASSERT_LE(dimension_count, 10000U);
        ASSERT_GT(result_count, 0U);
        ASSERT_LE(result_count, 10000U);
        for (std::uint64_t i = 0; i < dimension_count; ++i) {
            const auto dimension = static_cast<std::uint32_t>(read_uint(input, 4));
            const auto padded = static_cast<std::uint32_t>(read_uint(input, 4));
            dimensions.push_back({dimension, padded});
        }
        for (std::uint64_t i = 0; i < result_count; ++i) {
            results.push_back(read_result(input));
        }
        for (std::uint64_t i = 0; i < result_count; ++i) {
            expected.push_back(read_result(input));
        }
        ASSERT_EQ(input.peek(), std::char_traits<char>::eof());
    }

    std::vector<DimensionCase> dimensions;
    std::vector<vdb::Result> results;
    std::vector<vdb::Result> expected;
};

TEST_F(FoundationOracleTest, PaddingMatchesPython) {
    for (const auto& sample : dimensions) {
        SCOPED_TRACE(sample.dimension);
        const auto actual = vdb::padded_dimension(sample.dimension);
        if (sample.expected == 0) {
            ASSERT_FALSE(actual.ok());
            EXPECT_EQ(actual.status().code(), vdb::StatusCode::invalid_argument);
        } else {
            ASSERT_TRUE(actual.ok()) << actual.status().message();
            EXPECT_EQ(actual.value(), sample.expected);
        }
    }
}

TEST_F(FoundationOracleTest, ResultOrderingMatchesPython) {
    std::sort(results.begin(), results.end(), vdb::ResultLess{});
    ASSERT_EQ(results.size(), expected.size());
    for (std::size_t i = 0; i < results.size(); ++i) {
        SCOPED_TRACE(i);
        EXPECT_EQ(results[i].id, expected[i].id);
        EXPECT_EQ(results[i].distance, expected[i].distance);
    }
}

} // namespace
