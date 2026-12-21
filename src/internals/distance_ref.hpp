#pragma once

#include "vdb/types.hpp"

#include <cstdint>
#include <span>

namespace vdb::distance_ref {

// Exact unvectorised squared L2 over uint8 vectors (int32 accumulation).
[[nodiscard]] ScanDistance l2_sq_u8(std::span<const std::uint8_t> a,
                                    std::span<const std::uint8_t> b,
                                    std::uint32_t dimension) noexcept;

// Direct unvectorised squared L2 between a uint8 vector and a float centroid.
[[nodiscard]] CentroidDistance l2_sq_u8_f32(std::span<const std::uint8_t> a,
                                            std::span<const float> b,
                                            std::uint32_t dimension) noexcept;

// Direct unvectorised squared L2 between two float vectors.
[[nodiscard]] CentroidDistance l2_sq_f32(std::span<const float> a,
                                         std::span<const float> b,
                                         std::uint32_t dimension) noexcept;

} // namespace vdb::distance_ref