#pragma once

#include "vdb/counters.hpp"
#include "vdb/status.hpp"
#include "vdb/types.hpp"

#include <span>

namespace vdb::distance {

// Squared L2 on equally padded inputs. Invalid shapes leave output unchanged.
// Requires query.size() == base.stride and out.size() == base.rows.
Status l2_one_to_many(VectorView query, VectorBlock base, std::span<ScanDistance> out,
                      Counters& counters);

Status l2_one_to_many(VectorView query, CentroidBlock centroids, std::span<CentroidDistance> out,
                      Counters& counters);

// Inputs must have matching dimensions and strides.
// Output is row-major with vectors.rows * centroids.rows elements.
Status l2_many_to_many(VectorBlock vectors, CentroidBlock centroids,
                       std::span<CentroidDistance> out, Counters& counters);

Status l2_many_to_many(CentroidBlock vectors, CentroidBlock centroids,
                       std::span<CentroidDistance> out, Counters& counters);

} // namespace vdb::distance
