#include "mutable_segment.hpp"

#include "finalize.hpp"
#include "support/inplace_support.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <future>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>

namespace vdb::inplace {
namespace {

using namespace std::chrono_literals;
namespace fs = std::filesystem;

static_assert(!std::is_copy_constructible_v<SegmentData>);
static_assert(!std::is_move_constructible_v<SegmentData>);

TEST(ActiveStateStorage, AlignedAfterReserveGrowthAndCopy) {
    ActiveState state(Params{.dimension = 3});
    const std::array<std::uint8_t, 3> vector{3, 4, 5};
    state.reserve_rows(3);
    EXPECT_EQ(state.row_count(), 0u);
    EXPECT_GE(state.rows.capacity(), 3u);
    EXPECT_GE(state.scratch_role.capacity(), 3u);
    EXPECT_GE(state.scratch_stamp.capacity(), 3u);
    state.append_vector(vector, 9);
    const auto* first = state.row(0);
    state.append_vector(vector, 10);
    state.append_vector(vector, 11);
    EXPECT_EQ(first, state.row(0));
    EXPECT_EQ(state.row(1), first + 32);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(first) % block_alignment, 0u);
    state.reserve_rows(128);
    const auto copy = state;
    for (const auto* storage : {std::as_const(state).row(0), copy.row(0)}) {
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(storage) % block_alignment, 0u);
        EXPECT_TRUE(std::ranges::equal(VectorView(storage, 3), vector));
        EXPECT_TRUE(
            std::ranges::all_of(VectorView(storage + 3, 29), [](auto b) { return b == 0; }));
    }
    EXPECT_EQ(copy.external_id(2), 11u);
    EXPECT_THROW(state.reserve_rows(std::numeric_limits<std::size_t>::max()), std::length_error);
    EXPECT_EQ(state.row_count(), 3u);
}

class MutableSegmentTest : public testing::Test {
  protected:
    static constexpr SegmentId segment_id = 0x100000001ULL;
    test::TestPool foreground{2};
    test::TestPool background{1};
    ExecutionContext execution{foreground, background};
    Config config{.dimension = 3,
                  .seal_threshold = 100,
                  .durability = Durability::explicit_flush,
                  .backpressure = Backpressure::block_inserts};
    Counters counters;
    std::array<std::uint8_t, 3> first{1, 2, 3};
    std::array<std::uint8_t, 3> second{1, 5, 7};
    std::array<std::byte, 2> bytes{std::byte{0}, std::byte{42}};

    std::shared_ptr<MutableSegment> create() {
        return create_mutable_segment(segment_id, config, execution).value();
    }
};

TEST_F(MutableSegmentTest, FactoryRejectsInvalidConfigurationAndBoundsInitialAllocation) {
    config.branching_factor = 1;
    EXPECT_EQ(create_mutable_segment(segment_id, config, execution).status().code(),
              StatusCode::invalid_argument);
    config.branching_factor = 2;
    config.seal_threshold = 1ULL << 32;
    EXPECT_EQ(create_mutable_segment(segment_id, config, execution).status().code(),
              StatusCode::invalid_argument);
    config.seal_threshold = std::numeric_limits<RowId>::max();
    config.dimension = max_dimension;
    auto segment = create();
    config.dimension = 1;
    EXPECT_EQ(segment->id(), segment_id);
    const auto guard = segment->read().value();
    EXPECT_EQ(guard->vectors().dimension(), max_dimension);
    EXPECT_EQ(guard->vectors().stride(), max_dimension);
    EXPECT_EQ(guard->vectors().size(), 0u);
}

TEST_F(MutableSegmentTest, EmptyReadBoundsAndRejectedSealLeaveSegmentWritable) {
    auto segment = create();
    {
        const auto guard = segment->read().value();
        EXPECT_EQ(guard->posting_count(), 0u);
        EXPECT_TRUE(guard->hierarchy().levels.empty());
        EXPECT_EQ(guard->posting(0).status().code(), StatusCode::not_found);
        EXPECT_EQ(guard->metadata().encoding(), MetadataEncoding::none);
        EXPECT_EQ(guard->metadata().at(0).status().code(), StatusCode::not_found);
        const auto& vectors = guard->vectors();
        EXPECT_EQ(vectors.at(0).status().code(), StatusCode::invalid_argument);
        EXPECT_EQ(vectors.id(0).status().code(), StatusCode::not_found);
        EXPECT_TRUE(vectors.block(0, 0).value().data.empty());
        EXPECT_EQ(vectors.block(1, 0).status().code(), StatusCode::invalid_argument);
        EXPECT_EQ(vectors.block(0, 1).status().code(), StatusCode::invalid_argument);
    }
    EXPECT_EQ(segment->finalize().status().code(), StatusCode::failed_precondition);
    EXPECT_TRUE(segment->insert_batch({}, {}, {}, counters).ok());
    EXPECT_TRUE(segment->insert(first, 9, {}, counters).ok());
    EXPECT_TRUE(segment->finalize().ok());
}

TEST_F(MutableSegmentTest, CopiesInputAndPreservesInsertionOrderPaddingAndGeometry) {
    auto segment = create();
    constexpr VecId high = 0xffffffffffffffffULL;
    auto vector = first;
    auto blob = bytes;
    ASSERT_TRUE(segment->insert(vector, high, blob, counters).ok());
    vector.fill(0);
    blob.fill(std::byte{8});
    ASSERT_TRUE(segment->insert(second, 0, {}, counters).ok());

    const auto guard = segment->read().value();
    const auto& vectors = guard->vectors();
    ASSERT_EQ(vectors.size(), 2u);
    EXPECT_EQ(vectors.id(0).value(), high);
    EXPECT_EQ(vectors.id(1).value(), 0u);
    EXPECT_EQ(vectors.id(2).status().code(), StatusCode::not_found);
    const auto block = vectors.block(0, 2).value();
    EXPECT_EQ(block.rows, 2u);
    EXPECT_EQ(block.dimension, 3u);
    EXPECT_EQ(block.stride, 32u);
    ASSERT_EQ(block.data.size(), 64u);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(block.data.data()) % block_alignment, 0u);
    EXPECT_TRUE(std::ranges::equal(block.data.first(3), first));
    EXPECT_TRUE(std::ranges::equal(block.data.subspan(32, 3), second));
    EXPECT_EQ(vectors.at(1).value().data(), block.data.data() + 32);
    EXPECT_EQ(vectors.block(1, 1).value().data.data(), block.data.data() + 32);
    EXPECT_TRUE(vectors.block(2, 0).value().data.empty());
    EXPECT_EQ(vectors.at(2).status().code(), StatusCode::invalid_argument);
    EXPECT_EQ(vectors.block(1, std::numeric_limits<std::size_t>::max()).status().code(),
              StatusCode::invalid_argument);
    EXPECT_TRUE(std::ranges::equal(guard->metadata().at(0).value(), bytes));
    EXPECT_TRUE(guard->metadata().at(1).value().empty());
    EXPECT_EQ(guard->metadata().at(2).status().code(), StatusCode::not_found);

    ASSERT_EQ(guard->posting_count(), 1u);
    const auto post = guard->posting(0).value();
    EXPECT_EQ(post.id, 0u);
    EXPECT_TRUE(std::ranges::equal(post.owned, std::array<RowId, 2>{0, 1}));
    EXPECT_TRUE(post.overlap_rows.empty());
    EXPECT_TRUE(post.overlap_distances.empty());
    EXPECT_FLOAT_EQ(post.radius, 5.0F);
    ASSERT_EQ(post.centroid.size(), 32u);
    EXPECT_TRUE(std::ranges::equal(post.centroid.first(3), first));
    const auto hierarchy = guard->hierarchy();
    ASSERT_FALSE(hierarchy.levels.empty());
    EXPECT_TRUE(std::ranges::equal(hierarchy.levels.front().centroids.data, post.centroid));
    EXPECT_EQ(guard->posting(1).status().code(), StatusCode::not_found);
    EXPECT_EQ(counters.centroid_distances, 1u);
}

TEST_F(MutableSegmentTest, MetadataBackfillsPriorRowsAndPreservesGapsAcrossBatches) {
    auto segment = create();
    ASSERT_TRUE(segment->insert(first, 1, {}, counters).ok());
    {
        const auto guard = segment->read().value();
        EXPECT_EQ(guard->metadata().encoding(), MetadataEncoding::none);
        EXPECT_TRUE(guard->metadata().at(0).value().empty());
    }
    std::array<std::uint8_t, 12> vectors{};
    std::array<VecId, 4> ids{8, 3, 5, 2};
    std::array<Blob, 4> blobs{Blob{}, bytes, Blob{}, Blob(bytes).last(1)};
    ASSERT_TRUE(segment->insert_batch(vectors, ids, blobs, counters).ok());
    ASSERT_TRUE(segment->insert(second, 6, {}, counters).ok());
    const auto guard = segment->read().value();
    EXPECT_EQ(guard->metadata().encoding(), MetadataEncoding::dense);
    EXPECT_TRUE(guard->metadata().at(0).value().empty());
    for (RowId row = 1; row <= 4; ++row) {
        EXPECT_EQ(guard->vectors().id(row).value(), ids[row - 1]);
        EXPECT_TRUE(std::ranges::equal(guard->metadata().at(row).value(), blobs[row - 1]));
    }
    EXPECT_TRUE(guard->metadata().at(5).value().empty());
}

TEST_F(MutableSegmentTest, RejectsEntireInvalidBatchWithoutConsumingIds) {
    config.metadata_size_cap = 1;
    auto segment = create();
    ASSERT_TRUE(segment->insert(first, 10, {}, counters).ok());
    const std::array<std::uint8_t, 9> vectors{};
    std::array<VecId, 3> ids{4, 3, 2};
    std::array<Blob, 3> blobs{Blob{}, Blob{}, bytes};
    EXPECT_EQ(segment->insert({}, 2, {}, counters).code(), StatusCode::invalid_argument);
    EXPECT_EQ(segment->insert_batch(first, ids, {}, counters).code(), StatusCode::invalid_argument);
    EXPECT_EQ(segment->insert_batch(vectors, ids, std::span(blobs).first(2), counters).code(),
              StatusCode::invalid_argument);
    EXPECT_EQ(segment->insert_batch(vectors, ids, blobs, counters).code(),
              StatusCode::invalid_argument);
    ids[2] = 4;
    EXPECT_EQ(segment->insert_batch(vectors, ids, {}, counters).code(), StatusCode::already_exists);
    ids[2] = 10;
    EXPECT_EQ(segment->insert_batch(vectors, ids, {}, counters).code(), StatusCode::already_exists);
    EXPECT_EQ(segment->insert(second, 10, {}, counters).code(), StatusCode::already_exists);
    EXPECT_EQ(segment->read().value()->vectors().size(), 1u);
    EXPECT_EQ(counters.centroid_distances, 0u);
    ids[2] = 2;
    blobs[2] = Blob(bytes).first(1);
    EXPECT_TRUE(segment->insert_batch(vectors, ids, blobs, counters).ok());
    EXPECT_EQ(segment->read().value()->vectors().size(), 4u);
}

TEST_F(MutableSegmentTest, EnforcesMetadataAndSegmentLimitsBeforeMutation) {
    config.seal_threshold = 2;
    config.metadata_size_cap = 0;
    auto segment = create();
    EXPECT_EQ(segment->insert(first, 3, bytes, counters).code(), StatusCode::invalid_argument);
    ASSERT_TRUE(segment->insert(first, 3, {}, counters).ok());
    const std::array<std::uint8_t, 6> vectors{};
    const std::array<VecId, 2> ids{4, 5};
    EXPECT_EQ(segment->insert_batch(vectors, ids, {}, counters).code(),
              StatusCode::resource_exhausted);
    EXPECT_EQ(segment->read().value()->vectors().size(), 1u);
    EXPECT_TRUE(segment->insert(second, 4, {}, counters).ok());
    EXPECT_EQ(segment->insert(second, 5, {}, counters).code(), StatusCode::resource_exhausted);
    EXPECT_TRUE(segment->insert_batch({}, {}, {}, counters).ok());
    EXPECT_TRUE(segment->finalize().ok());
}

TEST_F(MutableSegmentTest, CrossingThresholdReroutesEveryPendingRow) {
    config.seal_threshold = 3000;
    auto segment = create();
    auto serial = create();
    Counters reference;
    constexpr std::size_t n = 2060;
    const auto data = test::make_data(test::DataKind::uniform, {n, config.dimension}, 77);
    std::vector<VecId> ids(n);
    std::vector<Blob> metadata(n);
    for (std::size_t i = 0; i < n; ++i) {
        ids[i] = 10000 - i;
        if (i % 13 == 0) {
            metadata[i] = bytes;
        }
        const auto input = VectorView(data).subspan(i * config.dimension, config.dimension);
        ASSERT_TRUE(serial->insert(input, ids[i], metadata[i], reference).ok());
    }
    ASSERT_TRUE(segment->insert_batch(data, ids, metadata, counters).ok());
    EXPECT_GT(counters.splits, 1u);
    EXPECT_EQ(counters.splits, reference.splits);
    EXPECT_EQ(counters.displaced_vectors, reference.displaced_vectors);
    auto a = segment->read().value();
    auto b = serial->read().value();
    ASSERT_EQ(a->posting_count(), b->posting_count());
    ASSERT_EQ(a->vectors().size(), n);
    for (RowId r = 0; r < n; ++r) {
        EXPECT_EQ(a->vectors().id(r).value(), ids[r]);
        EXPECT_TRUE(std::ranges::equal(a->metadata().at(r).value(), metadata[r]));
    }
    for (PostingId p = 0; p < a->posting_count(); ++p) {
        const auto x = a->posting(p).value();
        const auto y = b->posting(p).value();
        EXPECT_TRUE(std::ranges::equal(x.owned, y.owned));
        EXPECT_TRUE(std::ranges::equal(x.centroid, y.centroid));
        EXPECT_TRUE(std::ranges::equal(x.overlap_rows, y.overlap_rows));
        EXPECT_TRUE(std::ranges::equal(x.overlap_distances, y.overlap_distances));
        EXPECT_EQ(x.radius, y.radius);
    }
}

TEST_F(MutableSegmentTest, LateDuplicateAndSoftCapAreIndependentOfSealLimit) {
    config.seal_threshold = 1100;
    auto segment = create();
    std::vector<VecId> ids(1025);
    std::vector<std::uint8_t> vectors(ids.size() * config.dimension, 42);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i] = i;
    }
    ids.back() = ids.front();
    EXPECT_EQ(segment->insert_batch(vectors, ids, {}, counters).code(), StatusCode::already_exists);
    EXPECT_EQ(segment->read().value()->vectors().size(), 0u);
    ids.back() = ids.size() - 1;
    ASSERT_TRUE(segment->insert_batch(vectors, ids, {}, counters).ok());
    EXPECT_EQ(counters.splits, 0u);
    const auto guard = segment->read().value();
    EXPECT_EQ(guard->posting_count(), 1u);
    EXPECT_EQ(guard->posting(0).value().owned.size(), ids.size());
}

TEST_F(MutableSegmentTest, HeldReadGuardBlocksMutationUntilReleased) {
    auto segment = create();
    ASSERT_TRUE(segment->insert(first, 1, bytes, counters).ok());
    auto guard = segment->read().value();
    std::promise<void> started;
    auto writer = std::async(std::launch::async, [&] {
        started.set_value();
        return segment->insert(second, 2, bytes, counters);
    });
    started.get_future().wait();
    EXPECT_EQ(writer.wait_for(50ms), std::future_status::timeout);
    EXPECT_EQ(guard->vectors().size(), 1u);
    EXPECT_EQ(guard->posting(0).value().owned.size(), 1u);
    guard.reset();
    EXPECT_TRUE(writer.get().ok());
    EXPECT_EQ(segment->read().value()->vectors().size(), 2u);
}

TEST_F(MutableSegmentTest, SealWhileReadingPreservesAllViews) {
    auto segment = create();
    ASSERT_TRUE(segment->insert(first, 1, bytes, counters).ok());
    auto guard = segment->read().value();
    const auto vector = guard->vectors().at(0).value();
    const auto blob = guard->metadata().at(0).value();
    const auto post = guard->posting(0).value();
    const auto hierarchy = guard->hierarchy();
    const auto before = counters.centroid_distances;

    auto sealing = std::async(std::launch::async, [&] { return segment->finalize(); });
    if (sealing.wait_for(5s) != std::future_status::ready) {
        guard.reset(); // Let a regressed implementation finish before reporting failure.
        FAIL() << "sealing waited for an active read guard";
    }
    auto sealed = sealing.get().value();
    EXPECT_EQ(sealed->id(), segment_id);
    EXPECT_NE(sealed.get(), segment.get());
    EXPECT_EQ(counters.centroid_distances, before);
    auto immutable = sealed->read().value();
    EXPECT_EQ(immutable->vectors().at(0).value().data(), vector.data());
    EXPECT_EQ(immutable->metadata().at(0).value().data(), blob.data());
    EXPECT_EQ(immutable->posting(0).value().owned.data(), post.owned.data());
    EXPECT_EQ(immutable->hierarchy().levels.data(), hierarchy.levels.data());

    segment.reset();
    sealed.reset();
    EXPECT_TRUE(std::ranges::equal(vector.first(3), first));
    EXPECT_TRUE(std::ranges::equal(blob, bytes));
    EXPECT_EQ(post.owned.front(), 0u);
    EXPECT_EQ(hierarchy.levels.front().centroids.rows, 1u);
    guard.reset();
    EXPECT_EQ(immutable->vectors().id(0).value(), 1u);
    EXPECT_TRUE(std::ranges::equal(immutable->metadata().at(0).value(), bytes));
}

TEST_F(MutableSegmentTest, RejectsRepeatSealAndEveryLaterWrite) {
    auto segment = create();
    ASSERT_TRUE(segment->insert(first, 1, bytes, counters).ok());
    const auto sealed = segment->finalize().value();
    const auto guard = sealed->read().value();
    EXPECT_EQ(segment->finalize().status().code(), StatusCode::failed_precondition);
    EXPECT_EQ(segment->insert(second, 2, {}, counters).code(), StatusCode::failed_precondition);
    EXPECT_EQ(segment->insert_batch({}, {}, {}, counters).code(), StatusCode::failed_precondition);
    const std::array<VecId, 1> ids{2};
    EXPECT_EQ(segment->insert_batch(second, ids, {}, counters).code(),
              StatusCode::failed_precondition);
    EXPECT_EQ(segment->read().value()->vectors().size(), 1u);
    EXPECT_EQ(guard->vectors().size(), 1u);
    EXPECT_EQ(guard->vectors().id(0).value(), 1u);
}

TEST_F(MutableSegmentTest, ActiveGuardCanBeTheLastOwnerOfItsMutex) {
    auto segment = create();
    ASSERT_TRUE(segment->insert(first, 123, bytes, counters).ok());
    auto guard = segment->read().value();
    segment.reset();
    EXPECT_EQ(guard->vectors().id(0).value(), 123u);
    EXPECT_TRUE(std::ranges::equal(guard->metadata().at(0).value(), bytes));
    guard.reset();
}

TEST_F(MutableSegmentTest, ConcurrentDuplicateWritersCommitOnlyOnce) {
    auto segment = create();
    auto write = [&] {
        Counters local;
        return segment->insert(first, 123, bytes, local);
    };
    auto a = std::async(std::launch::async, write);
    auto b = std::async(std::launch::async, write);
    const auto status_a = a.get();
    const auto status_b = b.get();
    EXPECT_NE(status_a.ok(), status_b.ok());
    EXPECT_EQ((status_a.ok() ? status_b : status_a).code(), StatusCode::already_exists);
    EXPECT_EQ(segment->read().value()->vectors().size(), 1u);
}

TEST_F(MutableSegmentTest, ReopenAfterSplitPreservesIdsAndMemberships) {
    config.seal_threshold = 1000;
    auto segment = create();
    for (VecId id = 0; id < 451; ++id) {
        ASSERT_TRUE(segment
                        ->insert(id % 2 ? second : first, 900 - id,
                                 id == 450 ? Blob{bytes} : Blob{}, counters)
                        .ok());
    }
    auto sealed = segment->finalize().value();
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = fs::temp_directory_path() / ("vdb_split_" + std::to_string(stamp));
    ASSERT_TRUE(fs::create_directory(dir));
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code error;
            fs::remove_all(dir, error);
        }
    } cleanup{dir};
    auto reopened = persist_segment(*sealed, FinalizeOptions{segment_id, 0, config, dir});
    ASSERT_TRUE(reopened.ok()) << reopened.status().message();
    const auto original = sealed->read().value();
    const auto stored = reopened.value()->read().value();
    ASSERT_EQ(stored->posting_count(), 2u);
    EXPECT_EQ(stored->vectors().size(), 451u);
    EXPECT_EQ(stored->vectors().id(450).value(), 450u);
    EXPECT_TRUE(std::ranges::equal(stored->metadata().at(450).value(), bytes));
    for (PostingId p = 0; p < 2; ++p) {
        const auto before = original->posting(p).value();
        const auto after = stored->posting(p).value();
        EXPECT_TRUE(std::ranges::equal(before.owned, after.owned));
        EXPECT_TRUE(std::ranges::equal(before.centroid, after.centroid));
    }
}

TEST_F(MutableSegmentTest, SealedHandlePersistsRepeatedlyAfterMutableWrapperDestruction) {
    auto segment = create();
    ASSERT_TRUE(segment->insert(first, 123, {}, counters).ok());
    ASSERT_TRUE(segment->insert(second, 456, bytes, counters).ok());
    auto sealed = segment->finalize().value();
    segment.reset();
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = fs::temp_directory_path() / ("vdb_mutable_" + std::to_string(stamp));
    ASSERT_TRUE(fs::create_directory(dir));
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code error;
            fs::remove_all(dir, error);
        }
    } cleanup{dir};

    for (int i = 0; i < 2; ++i) {
        FinalizeOptions options{segment_id, 0, config, dir / std::to_string(i)};
        ASSERT_TRUE(fs::create_directory(options.staging_directory));
        const auto reopened = persist_segment(*sealed, options);
        ASSERT_TRUE(reopened.ok()) << reopened.status().message();
        EXPECT_EQ(reopened.value()->id(), segment_id);
        const auto guard = reopened.value()->read().value();
        EXPECT_EQ(guard->vectors().size(), 2u);
        EXPECT_EQ(guard->vectors().id(1).value(), 456u);
        EXPECT_TRUE(std::ranges::equal(guard->vectors().at(1).value().first(3), second));
        EXPECT_TRUE(guard->metadata().at(0).value().empty());
        EXPECT_TRUE(std::ranges::equal(guard->metadata().at(1).value(), bytes));
        EXPECT_FLOAT_EQ(guard->posting(0).value().radius, 5.0F);
    }
}

} // namespace
} // namespace vdb::inplace
