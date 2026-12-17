#include "meta_store.hpp"
#include "vdb/config.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace vdb {
namespace {

TEST(MetaStoreTest, NoMetadataReturnsEmptyForValidRows) {
    auto result = MetaStore::create(3, {}, 0);
    ASSERT_TRUE(result.ok());
    EXPECT_EQ(result.value().encoding(), MetadataEncoding::none);
    for (RowId row = 0; row < 3; ++row) {
        auto blob = result.value().at(row);
        ASSERT_TRUE(blob.ok());
        EXPECT_TRUE(blob.value().empty());
    }

    const std::array<Blob, 3> absent{};
    auto explicit_empty = MetaStore::create(3, absent, 0);
    ASSERT_TRUE(explicit_empty.ok());
    EXPECT_EQ(explicit_empty.value().encoding(), MetadataEncoding::none);
}

TEST(MetaStoreTest, ZeroRowsHaveNoValidLookup) {
    auto result = MetaStore::create(0, {}, 0);
    ASSERT_TRUE(result.ok());
    EXPECT_EQ(result.value().encoding(), MetadataEncoding::none);
    auto blob = result.value().at(0);
    ASSERT_FALSE(blob.ok());
    EXPECT_EQ(blob.status().code(), StatusCode::not_found);
}

TEST(MetaStoreTest, SparseLookupHandlesPresentAndMissingRows) {
    const std::array first{std::byte{0x12}, std::byte{0x34}};
    const std::array last{std::byte{0x56}};
    const std::array<Blob, 5> metadata{Blob{}, first, Blob{}, last, Blob{}};
    auto result = MetaStore::create(5, metadata, 2);
    ASSERT_TRUE(result.ok());
    EXPECT_EQ(result.value().encoding(), MetadataEncoding::sparse);

    for (RowId row = 0; row < metadata.size(); ++row) {
        SCOPED_TRACE(row);
        auto blob = result.value().at(row);
        ASSERT_TRUE(blob.ok());
        EXPECT_EQ(std::vector<std::byte>(blob.value().begin(), blob.value().end()),
                  std::vector<std::byte>(metadata[row].begin(), metadata[row].end()));
    }
}

TEST(MetaStoreTest, ExactlyHalfPopulatedUsesDense) {
    const std::array data{std::byte{0x11}};
    const std::array<Blob, 4> metadata{Blob{}, data, data, Blob{}};
    auto result = MetaStore::create(4, metadata, 1);
    ASSERT_TRUE(result.ok());
    EXPECT_EQ(result.value().encoding(), MetadataEncoding::dense);
    for (RowId row = 0; row < metadata.size(); ++row) {
        auto blob = result.value().at(row);
        ASSERT_TRUE(blob.ok());
        EXPECT_EQ(blob.value().size(), metadata[row].size());
        if (!blob.value().empty()) {
            EXPECT_EQ(blob.value()[0], data[0]);
        }
    }
}

TEST(MetaStoreTest, DensePreservesVariableLengthAndZeroFilledValues) {
    const std::array zeroes{std::byte{0}, std::byte{0}};
    const std::array data{std::byte{0xAB}};
    const std::array<Blob, 3> metadata{zeroes, Blob{}, data};
    auto result = MetaStore::create(3, metadata, 2);
    ASSERT_TRUE(result.ok());
    EXPECT_EQ(result.value().encoding(), MetadataEncoding::dense);
    for (RowId row = 0; row < metadata.size(); ++row) {
        auto blob = result.value().at(row);
        ASSERT_TRUE(blob.ok());
        EXPECT_EQ(std::vector<std::byte>(blob.value().begin(), blob.value().end()),
                  std::vector<std::byte>(metadata[row].begin(), metadata[row].end()));
    }
}

TEST(MetaStoreTest, EnforcesConfiguredSizeCapIncludingZero) {
    const Config config;
    std::vector<std::byte> data(config.metadata_size_cap, std::byte{0});
    const std::array<Blob, 1> at_cap{data};
    auto accepted = MetaStore::create(1, at_cap, config.metadata_size_cap);
    ASSERT_TRUE(accepted.ok());
    auto blob = accepted.value().at(0);
    ASSERT_TRUE(blob.ok());
    EXPECT_EQ(blob.value().size(), data.size());

    // Rebuild the span after growing its source vector.
    data.push_back(std::byte{0});
    const std::array<Blob, 1> over_cap{data};
    auto rejected = MetaStore::create(1, over_cap, config.metadata_size_cap);
    ASSERT_FALSE(rejected.ok());
    EXPECT_EQ(rejected.status().code(), StatusCode::invalid_argument);

    const std::array one_byte{std::byte{1}};
    const std::array<Blob, 1> nonempty{one_byte};
    auto disabled = MetaStore::create(1, nonempty, 0);
    ASSERT_FALSE(disabled.ok());
    EXPECT_EQ(disabled.status().code(), StatusCode::invalid_argument);
}

TEST(MetaStoreTest, RejectsMismatchedBlobCounts) {
    const std::array<Blob, 2> metadata{};
    for (const auto count : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}}) {
        auto result = MetaStore::create(count, metadata, 0);
        ASSERT_FALSE(result.ok());
        EXPECT_EQ(result.status().code(), StatusCode::invalid_argument);
    }
}

TEST(MetaStoreTest, EnforcesSegmentRowLimitWithoutAllocatingRows) {
    constexpr auto maximum = std::numeric_limits<std::uint32_t>::max();
    auto accepted = MetaStore::create(maximum, {}, 0);
    ASSERT_TRUE(accepted.ok());
    auto last = accepted.value().at(static_cast<RowId>(maximum) - 1);
    ASSERT_TRUE(last.ok());
    EXPECT_TRUE(last.value().empty());

    auto rejected = MetaStore::create(static_cast<std::uint64_t>(maximum) + 1, {}, 0);
    ASSERT_FALSE(rejected.ok());
    EXPECT_EQ(rejected.status().code(), StatusCode::invalid_argument);
}

TEST(MetaStoreTest, InvalidRowsReturnNotFoundInEveryMode) {
    const std::array data{std::byte{1}};
    const std::array<Blob, 3> sparse{Blob{}, data, Blob{}};
    const std::array<Blob, 3> dense{data, Blob{}, data};
    const std::array<std::span<const Blob>, 3> inputs{std::span<const Blob>{}, sparse, dense};
    for (const auto metadata : inputs) {
        auto result = MetaStore::create(3, metadata, 1);
        ASSERT_TRUE(result.ok());
        for (const auto row : {RowId{3}, std::numeric_limits<RowId>::max()}) {
            auto blob = result.value().at(row);
            ASSERT_FALSE(blob.ok());
            EXPECT_EQ(blob.status().code(), StatusCode::not_found);
        }
    }
}

TEST(MetaStoreTest, OwnsBytesAndLookupBorrowsStoredMemory) {
    auto result = [] {
        std::array data{std::byte{0x12}, std::byte{0x34}};
        const std::array<Blob, 1> metadata{data};
        auto store = MetaStore::create(1, metadata, 2);
        data.fill(std::byte{0});
        return store;
    }(); // Input arrays are now destroyed.
    ASSERT_TRUE(result.ok());
    const MetadataStore& store = result.value();
    auto first = store.at(0);
    auto second = store.at(0);
    ASSERT_TRUE(first.ok());
    ASSERT_TRUE(second.ok());
    ASSERT_EQ(first.value().size(), 2u);
    EXPECT_EQ(first.value()[0], std::byte{0x12});
    EXPECT_EQ(first.value()[1], std::byte{0x34});
    EXPECT_EQ(first.value().data(), second.value().data());
}

} // namespace
} // namespace vdb
