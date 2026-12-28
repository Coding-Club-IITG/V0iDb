#include "tombstones.hpp"

#include "internals/binary_encoding.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <set>
#include <thread>
#include <type_traits>
#include <vector>

namespace vdb::lsm {
namespace {

std::vector<VecId> ids_of(const TombstoneSnapshot& snapshot) {
    std::vector<VecId> ids;
    snapshot.for_each([&](VecId id) { ids.push_back(id); });
    return ids;
}

std::vector<std::byte> bytes_from_hex(const char* hex) {
    std::vector<std::byte> result;
    for (std::size_t i = 0; hex[i] != '\0'; i += 2) {
        const auto digit = [](char c) -> unsigned {
            if (c >= '0' && c <= '9')
                return static_cast<unsigned>(c - '0');
            if (c >= 'A' && c <= 'F')
                return static_cast<unsigned>(c - 'A' + 10);
            return static_cast<unsigned>(c - 'a' + 10);
        };
        result.push_back(static_cast<std::byte>(digit(hex[i]) * 16U + digit(hex[i + 1])));
    }
    return result;
}

TEST(TombstoneSetTest, BasicMutationsAreIdempotentAndSupportBoundaries) {
    TombstoneSet set;
    EXPECT_FALSE(set.snapshot().value()->contains(0));
    ASSERT_TRUE(set.add(0).ok());
    ASSERT_TRUE(set.add(0).ok());
    ASSERT_TRUE(set.add(std::numeric_limits<VecId>::max()).ok());
    EXPECT_EQ(set.size(), 2U);
    auto old = set.snapshot();
    ASSERT_TRUE(old.ok());
    ASSERT_TRUE(set.retire(0).ok());
    ASSERT_TRUE(set.retire(0).ok());
    EXPECT_TRUE(old.value()->contains(0));
    EXPECT_FALSE(set.snapshot().value()->contains(0));
}

TEST(TombstoneSetTest, BatchChangesPublishOneCompleteOrderedGeneration) {
    TombstoneSet set;
    const std::vector<VecId> incoming{8, 3, 5, 3};
    ASSERT_TRUE(set.add_batch(incoming).ok());
    auto snap = set.snapshot();
    ASSERT_TRUE(snap.ok());
    EXPECT_EQ(ids_of(*snap.value()), (std::vector<VecId>{3, 5, 8}));
    const std::vector<VecId> remove{8, 3, 99, 3};
    ASSERT_TRUE(set.retire_batch(remove).ok());
    EXPECT_EQ(ids_of(*set.snapshot().value()), (std::vector<VecId>{5}));
    EXPECT_EQ(ids_of(*snap.value()), (std::vector<VecId>{3, 5, 8}));
}

TEST(TombstoneSnapshotTest, RetainedSnapshotOutlivesMutationAndOwner) {
    std::shared_ptr<const TombstoneSnapshot> snap;
    {
        TombstoneSet set;
        ASSERT_TRUE(set.add_batch(std::vector<VecId>{2, 4, 6}).ok());
        snap = set.snapshot().value();
        ASSERT_TRUE(set.retire(4).ok());
        ASSERT_TRUE(set.add(8).ok());
    }
    EXPECT_TRUE(snap->contains(4));
    EXPECT_FALSE(snap->contains(8));
    EXPECT_EQ(ids_of(*snap), (std::vector<VecId>{2, 4, 6}));
}

TEST(TombstoneSnapshotTest, WithoutCreatesIndependentDerivedSnapshot) {
    TombstoneSet set;
    ASSERT_TRUE(set.add_batch(std::vector<VecId>{1, 2, 3, 4}).ok());
    const auto original = set.snapshot().value();
    const std::vector<VecId> removed{3, 2, 3, 99};
    auto derived = original->without(removed);
    ASSERT_TRUE(derived.ok());
    EXPECT_EQ(ids_of(*derived.value()), (std::vector<VecId>{1, 4}));
    EXPECT_EQ(ids_of(*original), (std::vector<VecId>{1, 2, 3, 4}));
}

TEST(TombstoneSnapshotTest, ConcurrentReadersCanQueryFrozenSnapshot) {
    TombstoneSet set;
    std::vector<VecId> input;
    input.reserve(1000);
    for (VecId id = 0; id < 1000; ++id)
        input.push_back(id * 2);
    ASSERT_TRUE(set.add_batch(input).ok());
    const auto snap = set.snapshot().value();
    std::atomic<bool> good{true};
    std::vector<std::thread> readers;
    readers.reserve(8);
    for (int thread = 0; thread < 8; ++thread) {
        readers.emplace_back([snap, &good] {
            for (int i = 0; i < 10000; ++i) {
                if (!snap->contains(static_cast<VecId>((i % 1000) * 2)) ||
                    snap->contains(static_cast<VecId>((i % 1000) * 2 + 1))) {
                    good.store(false, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& reader : readers)
        reader.join();
    EXPECT_TRUE(good.load());
}

TEST(TombstoneSnapshotTest, SnapshotsDuringBatchSeeOnlyOldOrNewGeneration) {
    TombstoneSet set;
    const auto old = set.snapshot().value();
    std::vector<VecId> batch(50000);
    for (std::size_t i = 0; i < batch.size(); ++i)
        batch[i] = static_cast<VecId>(i);
    std::atomic<bool> done{false};
    std::atomic<bool> good{true};
    std::thread writer([&] {
        if (!set.add_batch(batch).ok())
            good.store(false);
        done.store(true, std::memory_order_release);
    });
    while (!done.load(std::memory_order_acquire)) {
        auto current = set.snapshot();
        if (!current.ok() ||
            (current.value()->size() != 0 && current.value()->size() != batch.size())) {
            good.store(false);
            break;
        }
    }
    writer.join();
    EXPECT_TRUE(good.load());
    EXPECT_TRUE(old->empty());
}

TEST(TombstoneSetTest, ConcurrentWritersPreserveBothBatches) {
    TombstoneSet set;
    std::vector<VecId> left(4000);
    std::vector<VecId> right(4000);
    for (std::size_t i = 0; i < left.size(); ++i) {
        left[i] = static_cast<VecId>(i) * 2;
        right[i] = static_cast<VecId>(i) * 2 + 1;
    }
    std::atomic<bool> good{true};
    std::thread left_writer([&] {
        if (!set.add_batch(left).ok())
            good.store(false, std::memory_order_relaxed);
    });
    std::thread right_writer([&] {
        if (!set.add_batch(right).ok())
            good.store(false, std::memory_order_relaxed);
    });
    left_writer.join();
    right_writer.join();
    EXPECT_TRUE(good.load());
    const auto snapshot = set.snapshot();
    ASSERT_TRUE(snapshot.ok());
    EXPECT_EQ(snapshot.value()->size(), left.size() + right.size());
    EXPECT_TRUE(snapshot.value()->contains(0));
    EXPECT_TRUE(snapshot.value()->contains(7999));
}

TEST(TombstoneSnapshotTest, ConvertsToPublicBaseAndEnumeratesAscending) {
    static_assert(std::is_base_of_v<Tombstones, TombstoneSnapshot>);
    static_assert(noexcept(std::declval<const TombstoneSnapshot&>().contains(0)));
    static_assert(!std::is_copy_constructible_v<TombstoneSet>);
    static_assert(!std::is_move_constructible_v<TombstoneSet>);
    static_assert(std::is_convertible_v<std::shared_ptr<const TombstoneSnapshot>,
                                        std::shared_ptr<const Tombstones>>);
    TombstoneSet set;
    ASSERT_TRUE(set.add_batch(std::vector<VecId>{9, 1, 4}).ok());
    const auto snap = set.snapshot().value();
    EXPECT_EQ(ids_of(*snap), (std::vector<VecId>{1, 4, 9}));
    EXPECT_EQ(snap->to_vector().value(), ids_of(*snap));
}

TEST(TombstoneSerializationTest, EmptyAndKnownSetsMatchGoldenBytes) {
    TombstoneSet empty;
    auto empty_bytes = TombstoneSet::serialize(*empty.snapshot().value());
    ASSERT_TRUE(empty_bytes.ok());
    EXPECT_EQ(empty_bytes.value(),
              bytes_from_hex("5630494442544D4201000000180000000000000000000000F6EE6828"));

    TombstoneSet populated;
    ASSERT_TRUE(
        populated.add_batch(std::vector<VecId>{5, std::numeric_limits<VecId>::max(), 1}).ok());
    auto bytes = TombstoneSet::serialize(*populated.snapshot().value());
    ASSERT_TRUE(bytes.ok());
    EXPECT_EQ(bytes.value(), bytes_from_hex("5630494442544D4201000000180000000300000000000000010000"
                                            "00000000000500000000000000FFFFFFFFFFFFFFFF70EF8058"));
}

TEST(TombstoneSerializationTest, RoundTripsBoundariesAndIsOrderIndependent) {
    TombstoneSet first;
    TombstoneSet second;
    const std::vector<VecId> values{std::numeric_limits<VecId>::max(), 0, 1, 5};
    for (auto it = values.rbegin(); it != values.rend(); ++it)
        ASSERT_TRUE(first.add(*it).ok());
    ASSERT_TRUE(second.add_batch(values).ok());
    const auto first_bytes = TombstoneSet::serialize(*first.snapshot().value()).value();
    EXPECT_EQ(first_bytes, TombstoneSet::serialize(*second.snapshot().value()).value());
    auto decoded = TombstoneSet::deserialize(Blob(first_bytes));
    ASSERT_TRUE(decoded.ok());
    EXPECT_EQ(ids_of(*decoded.value()->snapshot().value()),
              (std::vector<VecId>{0, 1, 5, std::numeric_limits<VecId>::max()}));
    ASSERT_TRUE(decoded.value()->retire(1).ok());
    EXPECT_TRUE(first.snapshot().value()->contains(1));
}

TEST(TombstoneSerializationTest, SerializedSnapshotDoesNotChangeAfterMutation) {
    TombstoneSet set;
    ASSERT_TRUE(set.add_batch(std::vector<VecId>{4, 8}).ok());
    const auto snapshot = set.snapshot().value();
    const auto bytes = TombstoneSet::serialize(*snapshot).value();
    ASSERT_TRUE(set.add(12).ok());
    EXPECT_EQ(TombstoneSet::serialize(*snapshot).value(), bytes);
}

TEST(TombstoneSerializationTest, RejectsMalformedRecords) {
    TombstoneSet set;
    ASSERT_TRUE(set.add_batch(std::vector<VecId>{1, 5}).ok());
    const auto valid = TombstoneSet::serialize(*set.snapshot().value()).value();
    EXPECT_EQ(TombstoneSet::deserialize({}).status().code(), StatusCode::corrupt_data);
    for (std::size_t length = 0; length < valid.size(); ++length) {
        EXPECT_EQ(TombstoneSet::deserialize(Blob(valid.data(), length)).status().code(),
                  StatusCode::corrupt_data)
            << "length=" << length;
    }
    auto bad_crc = valid;
    bad_crc[25] ^= std::byte{1};
    EXPECT_EQ(TombstoneSet::deserialize(Blob(bad_crc)).status().code(), StatusCode::corrupt_data);
    auto bad_version = valid;
    bad_version[8] = std::byte{2};
    EXPECT_EQ(TombstoneSet::deserialize(Blob(bad_version)).status().code(),
              StatusCode::failed_precondition);
    auto trailing = valid;
    trailing.push_back(std::byte{0});
    EXPECT_EQ(TombstoneSet::deserialize(Blob(trailing)).status().code(), StatusCode::corrupt_data);
    auto bad_header = valid;
    bad_header[12] = std::byte{23};
    EXPECT_EQ(TombstoneSet::deserialize(Blob(bad_header)).status().code(),
              StatusCode::corrupt_data);
    auto bad_count = valid;
    bad_count[16] = std::byte{3};
    EXPECT_EQ(TombstoneSet::deserialize(Blob(bad_count)).status().code(), StatusCode::corrupt_data);
}

TEST(TombstoneSerializationTest, RejectsDuplicateAndUnsortedIdsWithValidChecksum) {
    TombstoneSet set;
    ASSERT_TRUE(set.add_batch(std::vector<VecId>{1, 5}).ok());
    auto bytes = TombstoneSet::serialize(*set.snapshot().value()).value();
    ASSERT_TRUE(binary::write_u64(std::span<std::byte>(bytes).subspan(32, 8), 1).ok());
    ASSERT_TRUE(binary::write_u32(std::span<std::byte>(bytes).last(4),
                                  binary::crc32c(Blob(bytes.data(), bytes.size() - 4)))
                    .ok());
    EXPECT_EQ(TombstoneSet::deserialize(Blob(bytes)).status().code(), StatusCode::corrupt_data);

    bytes = TombstoneSet::serialize(*set.snapshot().value()).value();
    ASSERT_TRUE(binary::write_u64(std::span<std::byte>(bytes).subspan(32, 8), 0).ok());
    ASSERT_TRUE(binary::write_u32(std::span<std::byte>(bytes).last(4),
                                  binary::crc32c(Blob(bytes.data(), bytes.size() - 4)))
                    .ok());
    EXPECT_EQ(TombstoneSet::deserialize(Blob(bytes)).status().code(), StatusCode::corrupt_data);
}

TEST(TombstoneSerializationTest, LargeRoundTripAndRandomBytesDoNotCrash) {
    TombstoneSet set;
    std::vector<VecId> values;
    values.reserve(200000);
    for (VecId i = 0; i < 200000; ++i)
        values.push_back(i * 3);
    ASSERT_TRUE(set.add_batch(values).ok());
    auto encoded = TombstoneSet::serialize(*set.snapshot().value());
    ASSERT_TRUE(encoded.ok());
    auto decoded = TombstoneSet::deserialize(Blob(encoded.value()));
    ASSERT_TRUE(decoded.ok());
    EXPECT_EQ(decoded.value()->size(), values.size());

    constexpr std::uint32_t seed = 0x5EED1234;
    std::uint32_t rng = seed;
    const auto next_random = [&rng]() {
        rng = rng * 1664525U + 1013904223U;
        return rng;
    };
    for (int trial = 0; trial < 1000; ++trial) {
        std::vector<std::byte> random_bytes(static_cast<std::size_t>(next_random() % 96));
        for (auto& byte : random_bytes)
            byte = static_cast<std::byte>(next_random() & 0xFFU);
        auto result = TombstoneSet::deserialize(Blob(random_bytes));
        if (result.ok()) {
            auto roundtrip = TombstoneSet::serialize(*result.value()->snapshot().value());
            ASSERT_TRUE(roundtrip.ok()) << "seed=" << seed;
        }
    }
}

TEST(DeletionStatsTest, CountsCollectionEntriesAndHandlesThresholdBoundaries) {
    TombstoneSet set;
    ASSERT_TRUE(set.add_batch(std::vector<VecId>{2, 3, 9}).ok());
    auto stats =
        deletion_stats(*set.snapshot().value(), std::vector<VecId>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
    ASSERT_TRUE(stats.ok());
    EXPECT_EQ(stats.value().matched, 3U);
    EXPECT_EQ(stats.value().total, 10U);
    EXPECT_EQ(stats.value().live(), 7U);
    EXPECT_DOUBLE_EQ(stats.value().fraction(), 0.3);
    EXPECT_TRUE(deletion_threshold_reached(stats.value(), 0.3).value());
    EXPECT_FALSE(deletion_threshold_reached(stats.value(), 1.0).value());
}

TEST(DeletionStatsTest, EmptyAndDuplicateCollectionsHaveDefinedBehavior) {
    TombstoneSet set;
    ASSERT_TRUE(set.add(7).ok());
    const auto snap = set.snapshot().value();
    const auto empty = deletion_stats(*snap, std::vector<VecId>{}).value();
    EXPECT_EQ(empty.fraction(), 0.0);
    EXPECT_FALSE(deletion_threshold_reached(empty, 0.0).value());
    const auto repeated = deletion_stats(*snap, std::vector<VecId>{7, 7, 8}).value();
    EXPECT_EQ(repeated.matched, 2U);
    EXPECT_EQ(repeated.total, 3U);
}

TEST(DeletionStatsTest, NoDeletionsAndCompleteDeletionHaveExpectedFractions) {
    TombstoneSet set;
    auto collection = std::vector<VecId>{10, 11, 12};
    auto none = deletion_stats(*set.snapshot().value(), collection);
    ASSERT_TRUE(none.ok());
    EXPECT_EQ(none.value().matched, 0U);
    EXPECT_DOUBLE_EQ(none.value().fraction(), 0.0);
    EXPECT_FALSE(deletion_threshold_reached(none.value(), 0.0).value());

    ASSERT_TRUE(set.add_batch(collection).ok());
    auto all = deletion_stats(*set.snapshot().value(), collection);
    ASSERT_TRUE(all.ok());
    EXPECT_EQ(all.value().matched, 3U);
    EXPECT_EQ(all.value().live(), 0U);
    EXPECT_DOUBLE_EQ(all.value().fraction(), 1.0);
    EXPECT_TRUE(deletion_threshold_reached(all.value(), 1.0).value());
}

TEST(DeletionStatsTest, RejectsInvalidThresholdAndCounts) {
    for (double threshold : {-0.1, 1.1, std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::quiet_NaN()}) {
        EXPECT_EQ(deletion_threshold_reached({1, 2}, threshold).status().code(),
                  StatusCode::invalid_argument);
    }
    EXPECT_EQ(deletion_threshold_reached({3, 2}, 0.5).status().code(),
              StatusCode::invalid_argument);
}

TEST(TombstoneDifferentialTest, RandomOperationsMatchOrderedSetOracle) {
    constexpr std::uint32_t seed = 0x1D5EA5E;
    std::uint64_t rng = seed;
    const auto next_random = [&rng]() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return rng;
    };
    TombstoneSet actual;
    std::set<VecId> expected;
    for (int operation = 0; operation < 20000; ++operation) {
        const VecId id = static_cast<VecId>(next_random() % 2000);
        if ((next_random() & 1U) == 0) {
            ASSERT_TRUE(actual.add(id).ok()) << "seed=" << seed << " operation=" << operation;
            expected.insert(id);
        } else {
            ASSERT_TRUE(actual.retire(id).ok()) << "seed=" << seed << " operation=" << operation;
            expected.erase(id);
        }
        if (operation % 97 == 0) {
            const auto snapshot = actual.snapshot();
            ASSERT_TRUE(snapshot.ok()) << "seed=" << seed << " operation=" << operation;
            EXPECT_EQ(ids_of(*snapshot.value()),
                      std::vector<VecId>(expected.begin(), expected.end()))
                << "seed=" << seed << " operation=" << operation;
        }
    }
    const auto final_snapshot = actual.snapshot().value();
    EXPECT_EQ(ids_of(*final_snapshot), std::vector<VecId>(expected.begin(), expected.end()));
    const auto encoded = TombstoneSet::serialize(*final_snapshot);
    ASSERT_TRUE(encoded.ok()) << "seed=" << seed;
    auto roundtrip = TombstoneSet::deserialize(Blob(encoded.value()));
    ASSERT_TRUE(roundtrip.ok()) << "seed=" << seed;
    EXPECT_EQ(ids_of(*roundtrip.value()->snapshot().value()),
              std::vector<VecId>(expected.begin(), expected.end()));
}

} // namespace
} // namespace vdb::lsm
