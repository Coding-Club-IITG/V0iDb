#include "internals/distance_ref.hpp"

#include <cstdint>

namespace vdb::distance_ref {

ScanDistance l2_sq_u8(std::span<const std::uint8_t> a, std::span<const std::uint8_t> b,
                      std::uint32_t dimension) noexcept {
    ScanDistance sum = 0;
    for (std::uint32_t i = 0; i < dimension; ++i) {
        const ScanDistance diff =
            static_cast<ScanDistance>(a[i]) - static_cast<ScanDistance>(b[i]);
        sum += diff * diff;
    }
    return sum;
}

CentroidDistance l2_sq_u8_f32(std::span<const std::uint8_t> a, std::span<const float> b,
                              std::uint32_t dimension) noexcept {
    double sum = 0.0;
    for (std::uint32_t i = 0; i < dimension; ++i) {
        const double diff = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum += diff * diff;
    }
    return static_cast<CentroidDistance>(sum);
}

CentroidDistance l2_sq_f32(std::span<const float> a, std::span<const float> b,
                           std::uint32_t dimension) noexcept {
    double sum = 0.0;
    for (std::uint32_t i = 0; i < dimension; ++i) {
        const double diff = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum += diff * diff;
    }
    return static_cast<CentroidDistance>(sum);
}

} // namespace vdb::distance_ref