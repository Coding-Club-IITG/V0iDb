#pragma once

// Float squared-L2 used by every in-place distance: insert, split, repair and the shadow.
//
// Stand-in for vdb::distance::l2_one_to_many(VectorView, CentroidBlock, ...) while the
// module remains standalone. Repair equivalence needs one property from whatever replaces this:
//   d(x, c) must be a pure function of (x, c). The same pair must give the same bits
//   whether it is computed alone, inside a one-to-many call, or inside a many-to-many
//   call, at any thread count.
// Eight partial accumulators combined in a fixed order (team plan, determinism rule 3).
// Requires -ffp-contract=off, which vdb_build_options sets.

#include <cstddef>
#include <cstdint>

namespace vdb::inplace {

inline constexpr std::size_t kAccumulators = 8;

// stride must be a multiple of 8 (it is a multiple of 32 in this codebase); padding is zero.
inline float l2sq_u8_f32(const std::uint8_t* x, const float* c, std::size_t stride) noexcept {
    float acc[kAccumulators] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (std::size_t i = 0; i < stride; i += kAccumulators) {
        for (std::size_t j = 0; j < kAccumulators; ++j) {
            const float d = static_cast<float>(x[i + j]) - c[i + j];
            acc[j] += d * d;
        }
    }
    return ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
}

inline float l2sq_f32_f32(const float* a, const float* b, std::size_t stride) noexcept {
    float acc[kAccumulators] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (std::size_t i = 0; i < stride; i += kAccumulators) {
        for (std::size_t j = 0; j < kAccumulators; ++j) {
            const float d = a[i + j] - b[i + j];
            acc[j] += d * d;
        }
    }
    return ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
}

// Exact integer squared L2 between two stored vectors (two-means seeding only).
inline std::int64_t l2sq_u8_u8(const std::uint8_t* a, const std::uint8_t* b,
                               std::size_t stride) noexcept {
    std::int64_t acc = 0;
    for (std::size_t i = 0; i < stride; ++i) {
        const std::int64_t d = static_cast<std::int64_t>(a[i]) - static_cast<std::int64_t>(b[i]);
        acc += d * d;
    }
    return acc;
}

} // namespace vdb::inplace
