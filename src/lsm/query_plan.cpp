#include "vdb/lsm.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

namespace vdb {
namespace {

// Portable unsigned 128-bit integer arithmetic so live-vector sums and
// remaining * live_vectors products never overflow on any compiler (GCC/Clang/MSVC).
struct Uint128 {
    std::uint64_t hi = 0;
    std::uint64_t lo = 0;
};

constexpr bool gt_u128(Uint128 a, Uint128 b) noexcept {
    return a.hi > b.hi || (a.hi == b.hi && a.lo > b.lo);
}

constexpr bool ge_u128(Uint128 a, Uint128 b) noexcept {
    return a.hi > b.hi || (a.hi == b.hi && a.lo >= b.lo);
}

constexpr Uint128 sub_u128(Uint128 a, Uint128 b) noexcept {
    const std::uint64_t borrow = a.lo < b.lo ? 1ULL : 0ULL;
    return {a.hi - b.hi - borrow, a.lo - b.lo};
}

bool add_u64_checked(Uint128& acc, std::uint64_t value) noexcept {
    const std::uint64_t next_lo = acc.lo + value;
    const std::uint64_t carry = next_lo < acc.lo ? 1ULL : 0ULL;
    if (carry != 0ULL && acc.hi == std::numeric_limits<std::uint64_t>::max()) {
        return false;
    }
    acc.hi += carry;
    acc.lo = next_lo;
    return true;
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
Uint128 mul_u64(std::uint64_t a, std::uint64_t b) noexcept {
    constexpr std::uint64_t mask32 = 0xFFFFFFFFULL;
    const std::uint64_t a_lo = a & mask32;
    const std::uint64_t a_hi = a >> 32U;
    const std::uint64_t b_lo = b & mask32;
    const std::uint64_t b_hi = b >> 32U;

    const std::uint64_t p0 = a_lo * b_lo;
    const std::uint64_t p1 = a_lo * b_hi;
    const std::uint64_t p2 = a_hi * b_lo;
    const std::uint64_t p3 = a_hi * b_hi;

    const std::uint64_t mid = (p0 >> 32U) + (p1 & mask32) + (p2 & mask32);
    const std::uint64_t lo = (p0 & mask32) | (mid << 32U);
    const std::uint64_t hi = p3 + (p1 >> 32U) + (p2 >> 32U) + (mid >> 32U);
    return {hi, lo};
}

struct DivMod128 {
    Uint128 quotient;
    Uint128 remainder;
};

DivMod128 divmod_u128(Uint128 num, Uint128 den) noexcept {
    if (num.hi == 0ULL && den.hi == 0ULL) {
        return {{0ULL, num.lo / den.lo}, {0ULL, num.lo % den.lo}};
    }

    Uint128 quotient{};
    Uint128 remainder{};
    for (int bit = 127; bit >= 0; --bit) {
        const bool carry = (remainder.hi >> 63U) != 0ULL;
        remainder.hi = (remainder.hi << 1U) | (remainder.lo >> 63U);
        remainder.lo <<= 1U;
        const std::uint64_t next_bit = bit >= 64
                                           ? ((num.hi >> static_cast<unsigned>(bit - 64)) & 1ULL)
                                           : ((num.lo >> static_cast<unsigned>(bit)) & 1ULL);
        remainder.lo |= next_bit;

        if (carry || ge_u128(remainder, den)) {
            remainder = sub_u128(remainder, den);
            if (bit >= 64) {
                quotient.hi |= (1ULL << static_cast<unsigned>(bit - 64));
            } else {
                quotient.lo |= (1ULL << static_cast<unsigned>(bit));
            }
        }
    }
    return {quotient, remainder};
}

StatusOr<std::size_t> compute_beam_width(std::size_t postings) {
    // ceil(5 * postings / 4) == postings + ceil(postings / 4), avoiding 5 * postings overflow.
    const std::size_t extra = (postings / 4U) + ((postings % 4U) != 0U ? 1U : 0U);
    if (postings > std::numeric_limits<std::size_t>::max() - extra) {
        return Status{StatusCode::resource_exhausted, "query beam width overflow"};
    }
    return postings + extra;
}

struct NonemptyEntry {
    std::size_t unit_index = 0;
    SegmentId segment_id = 0;
    std::uint64_t live_vectors = 0;
    std::size_t postings = 1;
    Uint128 remainder{};
};

} // namespace

StatusOr<std::vector<QueryAllocation>> QueryPlan::allocate(std::span<const LiveUnit> units,
                                                           const SearchParams& params) {
    if (params.posting_budget == 0U) {
        return Status{StatusCode::invalid_argument, "posting_budget must be positive"};
    }

    try {
        std::vector<NonemptyEntry> entries;
        entries.reserve(units.size());
        Uint128 total_live{};

        for (std::size_t i = 0; i < units.size(); ++i) {
            const LiveUnit& unit = units[i];
            if (unit.live_vectors == 0U) {
                continue;
            }
            if (!unit.segment) {
                return Status{StatusCode::invalid_argument, "nonempty live unit has null segment"};
            }
            if (!add_u64_checked(total_live, unit.live_vectors)) {
                return Status{StatusCode::resource_exhausted, "total live vector count overflow"};
            }
            entries.push_back(NonemptyEntry{
                .unit_index = i,
                .segment_id = unit.segment->id(),
                .live_vectors = unit.live_vectors,
                .postings = 1U,
                .remainder = {},
            });
        }

        if (entries.empty()) {
            return std::vector<QueryAllocation>{};
        }

        const std::size_t nonempty_count = entries.size();
        const std::size_t requested_budget = static_cast<std::size_t>(params.posting_budget);
        const std::size_t effective_budget = std::max(requested_budget, nonempty_count);
        const std::size_t remaining = effective_budget - nonempty_count;

        if (remaining > 0U) {
            std::size_t distributed = 0;
            for (auto& entry : entries) {
                const Uint128 numerator =
                    mul_u64(static_cast<std::uint64_t>(remaining), entry.live_vectors);
                const DivMod128 dm = divmod_u128(numerator, total_live);
                const auto floor_share = static_cast<std::size_t>(dm.quotient.lo);
                entry.postings += floor_share;
                entry.remainder = dm.remainder;
                distributed += floor_share;
            }

            const std::size_t leftover = remaining - distributed;
            if (leftover > 0U) {
                std::vector<std::size_t> order(nonempty_count);
                for (std::size_t i = 0; i < nonempty_count; ++i) {
                    order[i] = i;
                }
                const auto rank_before = [&entries](std::size_t lhs_idx,
                                                    std::size_t rhs_idx) noexcept {
                    const NonemptyEntry& lhs = entries[lhs_idx];
                    const NonemptyEntry& rhs = entries[rhs_idx];
                    if (gt_u128(lhs.remainder, rhs.remainder)) {
                        return true;
                    }
                    if (gt_u128(rhs.remainder, lhs.remainder)) {
                        return false;
                    }
                    if (lhs.segment_id != rhs.segment_id) {
                        return lhs.segment_id < rhs.segment_id;
                    }
                    return lhs.unit_index < rhs.unit_index;
                };
                if (leftover < nonempty_count) {
                    std::nth_element(order.begin(),
                                     order.begin() + static_cast<std::ptrdiff_t>(leftover),
                                     order.end(), rank_before);
                }
                for (std::size_t i = 0; i < leftover; ++i) {
                    ++entries[order[i]].postings;
                }
            }
        }

        std::vector<QueryAllocation> allocations;
        allocations.reserve(nonempty_count);
        for (const auto& entry : entries) {
            auto beam_or = compute_beam_width(entry.postings);
            if (!beam_or.ok()) {
                return beam_or.status();
            }
            allocations.push_back(QueryAllocation{
                .unit_index = entry.unit_index,
                .postings = entry.postings,
                .beam = beam_or.value(),
            });
        }
        return allocations;
    } catch (const std::bad_alloc&) {
        return Status{StatusCode::resource_exhausted, "unable to allocate query plan"};
    }
}

} // namespace vdb
