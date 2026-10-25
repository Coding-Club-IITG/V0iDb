#include "vdb/api.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace {

TEST(StatusTest, DefaultsToSuccess) {
    EXPECT_TRUE(vdb::Status{}.ok());
}

TEST(StatusTest, RejectsErrorMessageOnSuccess) {
    EXPECT_THROW((void)(vdb::Status{vdb::StatusCode::ok, "contradictory error"}),
                 std::invalid_argument);
}

TEST(StatusOrTest, PreservesFailureDetails) {
    vdb::StatusOr<int> result{vdb::Status{vdb::StatusCode::not_found, "missing vector"}};
    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code(), vdb::StatusCode::not_found);
    EXPECT_EQ(result.status().message(), "missing vector");
    EXPECT_THROW((void)result.value(), std::logic_error);
}

TEST(StatusOrTest, RejectsSuccessWithoutValue) {
    EXPECT_THROW((void)(vdb::StatusOr<int>{vdb::Status{}}), std::invalid_argument);
}

TEST(StatusOrTest, TransfersMoveOnlyValue) {
    vdb::StatusOr<std::unique_ptr<int>> original{std::make_unique<int>(42)};
    auto result = std::move(original);
    ASSERT_TRUE(result.ok());
    EXPECT_TRUE(result.status().ok());
    auto pointer = std::move(result).value();
    ASSERT_NE(pointer, nullptr);
    EXPECT_EQ(*pointer, 42);
}

TEST(StatusOrTest, AllowsConstAccess) {
    const vdb::StatusOr<int> result{9};
    EXPECT_EQ(result.value(), 9);
}

class ConfigTest : public testing::Test {
  protected:
    void SetUp() override {
        config.dimension = 128;
        config.seal_threshold = 10000;
        config.durability = vdb::Durability::sync_on_write;
        config.backpressure = vdb::Backpressure::block_inserts;
    }
    vdb::Config config;
};

TEST_F(ConfigTest, AcceptsValidConfiguration) {
    EXPECT_TRUE(vdb::validate(config).ok());
}

TEST_F(ConfigTest, RejectsUnsetConfiguration) {
    EXPECT_EQ(vdb::validate(vdb::Config{}).code(), vdb::StatusCode::invalid_argument);
}

TEST_F(ConfigTest, RequiresDurabilityChoice) {
    config.durability = vdb::Durability::unspecified;
    EXPECT_EQ(vdb::validate(config).code(), vdb::StatusCode::invalid_argument);
}

TEST_F(ConfigTest, RejectsUnknownBackpressure) {
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange): invalid input under test.
    config.backpressure = static_cast<vdb::Backpressure>(999);
    EXPECT_EQ(vdb::validate(config).code(), vdb::StatusCode::invalid_argument);
}

TEST_F(ConfigTest, RequiresPositiveSealThreshold) {
    config.seal_threshold = 0;
    EXPECT_EQ(vdb::validate(config).code(), vdb::StatusCode::invalid_argument);
}

TEST_F(ConfigTest, RejectsNonProgressingFactors) {
    config.merge_factor = 1;
    EXPECT_EQ(vdb::validate(config).code(), vdb::StatusCode::invalid_argument);
    config.merge_factor = 2;
    config.branching_factor = 1;
    EXPECT_EQ(vdb::validate(config).code(), vdb::StatusCode::invalid_argument);
}

TEST_F(ConfigTest, RequiresWorkersInBothPools) {
    config.background_threads = 0;
    EXPECT_EQ(vdb::validate(config).code(), vdb::StatusCode::invalid_argument);
    config.background_threads = 1;
    config.foreground_threads = 0;
    EXPECT_EQ(vdb::validate(config).code(), vdb::StatusCode::invalid_argument);
}

TEST_F(ConfigTest, RequiresPositiveMergeQueueCapacity) {
    config.max_pending_merges = 0;
    EXPECT_EQ(vdb::validate(config).code(), vdb::StatusCode::invalid_argument);
}

TEST_F(ConfigTest, AcceptsExplicitFlushAndDisabledMetadata) {
    config.durability = vdb::Durability::explicit_flush;
    config.backpressure = vdb::Backpressure::reject_inserts;
    config.metadata_size_cap = 0;
    EXPECT_TRUE(vdb::validate(config).ok());
}

TEST(SearchParamsTest, AcceptsPositiveBudgetAndK) {
    EXPECT_TRUE(vdb::validate(vdb::SearchParams{8}, 10).ok());
}

TEST(SearchParamsTest, RejectsNonPositiveK) {
    EXPECT_EQ(vdb::validate(vdb::SearchParams{8}, 0).code(), vdb::StatusCode::invalid_argument);
    EXPECT_EQ(vdb::validate(vdb::SearchParams{8}, -1).code(), vdb::StatusCode::invalid_argument);
}

TEST(SearchParamsTest, RequiresPostingBudget) {
    EXPECT_EQ(vdb::validate(vdb::SearchParams{}, 10).code(), vdb::StatusCode::invalid_argument);
}

static_assert(!std::is_copy_constructible_v<vdb::Index>);
static_assert(std::is_nothrow_move_constructible_v<vdb::Index>);
static_assert(sizeof(vdb::VecId) == 8 && sizeof(vdb::ScanDistance) == 4);
static_assert(std::is_same_v<decltype(&vdb::Index::insert),
                             vdb::Status (vdb::Index::*)(vdb::VectorView, vdb::VecId, vdb::Blob)>);
static_assert(std::is_same_v<decltype(&vdb::Index::search),
                             vdb::StatusOr<std::vector<vdb::Result>> (vdb::Index::*)(
                                 vdb::VectorView, int, const vdb::SearchParams&) const>);
static_assert(std::is_same_v<decltype(&vdb::Index::metadata),
                             vdb::StatusOr<vdb::Blob> (vdb::Index::*)(vdb::VecId) const>);
static_assert(static_cast<std::uint64_t>(vdb::max_dimension) * 255 * 255 <=
              static_cast<std::uint64_t>(std::numeric_limits<vdb::ScanDistance>::max()));

} // namespace
