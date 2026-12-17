#include "fixed_arena.hpp"

#include <cstdint>
#include <gtest/gtest.h>

#include <limits>

using namespace vdb;

// Test 1: Basic allocation
TEST(FixedArenaTest, BasicAllocation) {
    FixedArena arena(256);

    auto result = arena.allocate(64);

    ASSERT_TRUE(result.ok());
    EXPECT_EQ(result.value().size(), 64u);
}

// Test 2: Alignment
TEST(FixedArenaTest, Alignment) {
    FixedArena arena(256);

    auto result = arena.allocate(32, 64);

    ASSERT_TRUE(result.ok());

    auto address = reinterpret_cast<std::uintptr_t>(result.value().data());

    EXPECT_EQ(address % 64, 0u);
}

// Test 3: Capacity exhaustion
TEST(FixedArenaTest, Exhaustion) {
    FixedArena arena(256);

    auto result = arena.allocate(257, 1);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code(), StatusCode::resource_exhausted);
}

// Test 4: Reset
TEST(FixedArenaTest, Reset) {
    FixedArena arena(256);

    auto first = arena.allocate(128, 1);
    ASSERT_TRUE(first.ok());

    arena.reset();

    auto second = arena.allocate(128, 1);
    ASSERT_TRUE(second.ok());

    EXPECT_EQ(first.value().data(), second.value().data());
}

// Test 5: Invalid alignment
TEST(FixedArenaTest, InvalidAlignment) {
    FixedArena arena(256);

    auto result = arena.allocate(32, 3);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code(), StatusCode::invalid_argument);
}

// Test 6: Zero-byte allocation
TEST(FixedArenaTest, ZeroByteAllocation) {
    FixedArena arena(256);

    auto result = arena.allocate(0);

    ASSERT_TRUE(result.ok());
    EXPECT_EQ(result.value().size(), 0u);
}

// Test 7: Multiple allocations must not overlap
TEST(FixedArenaTest, NoOverlap) {
    FixedArena arena(256);

    auto a = arena.allocate(32, 1);
    auto b = arena.allocate(32, 1);

    ASSERT_TRUE(a.ok());
    ASSERT_TRUE(b.ok());

    EXPECT_EQ(a.value().data() + 32, b.value().data());
}

// Test 8: Zero alignment must be rejected
TEST(FixedArenaTest, ZeroAlignment) {
    FixedArena arena(256);

    auto result = arena.allocate(32, 0);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code(), StatusCode::invalid_argument);
}

// Test 9: Failed allocation must not consume memory
TEST(FixedArenaTest, FailedAllocationPreservesCapacity) {
    FixedArena arena(128);

    auto failed = arena.allocate(129, 1);
    ASSERT_FALSE(failed.ok());

    auto valid = arena.allocate(128, 1);

    ASSERT_TRUE(valid.ok());
    EXPECT_EQ(valid.value().size(), 128u);
}

// Test 10: Huge allocation must fail safely
TEST(FixedArenaTest, HugeAllocation) {
    FixedArena arena(128);

    auto result = arena.allocate(std::numeric_limits<std::size_t>::max(), 64);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code(), StatusCode::resource_exhausted);
}

// Test 11: zero-capacity allocation failure
TEST(FixedArenaTest, ZeroCapacity) {
    FixedArena arena(0);

    auto result = arena.allocate(1);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code(), StatusCode::resource_exhausted);
}

// Test 12: zero-byte allocation in an empty Arena
TEST(FixedArenaTest, ZeroCapacityZeroBytes) {
    FixedArena arena(0);

    auto result = arena.allocate(0);

    ASSERT_TRUE(result.ok());
    EXPECT_TRUE(result.value().empty());
}

// Test 13: allocations with different alignments
TEST(FixedArenaTest, MixedAlignments) {
    FixedArena arena(1024);

    auto a = arena.allocate(13, 8);
    auto b = arena.allocate(25, 64);
    auto c = arena.allocate(37, 128);

    ASSERT_TRUE(a.ok());
    ASSERT_TRUE(b.ok());
    ASSERT_TRUE(c.ok());

    auto addr_a = reinterpret_cast<std::uintptr_t>(a.value().data());
    auto addr_b = reinterpret_cast<std::uintptr_t>(b.value().data());
    auto addr_c = reinterpret_cast<std::uintptr_t>(c.value().data());

    EXPECT_EQ(addr_a % 8, 0u);
    EXPECT_EQ(addr_b % 64, 0u);
    EXPECT_EQ(addr_c % 128, 0u);

    EXPECT_GE(addr_b, addr_a + 13);
    EXPECT_GE(addr_c, addr_b + 25);
}