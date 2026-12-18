#include "vdb/distance.hpp"

// Test-only implementation of the distance contract. This executable verifies
// clustering behavior; it does not establish production kernel integration.
namespace vdb::distance {
Status l2_one_to_many(VectorView query, CentroidBlock base, std::span<CentroidDistance> out,
                      Counters& counters) {
    if (query.size() != base.stride || out.size() != base.rows) {
        return Status(StatusCode::invalid_argument, "invalid test distance shape");
    }
    for (std::size_t c = 0; c < base.rows; ++c) {
        float sum = 0.0F;
        for (std::uint32_t d = 0; d < base.stride; ++d) {
            const auto diff = static_cast<float>(query[d]) - base.data[c * base.stride + d];
            sum += diff * diff;
        }
        out[c] = sum;
    }
    counters.centroid_distances += base.rows;
    return {};
}
} // namespace vdb::distance
