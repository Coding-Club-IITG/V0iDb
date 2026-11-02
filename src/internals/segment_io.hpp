#pragma once

#include "vdb/routing.hpp"
#include "vdb/status.hpp"
#include "vdb/types.hpp"

#include <span>

namespace vdb::segment_io {

// Borrowed build output. The caller keeps all backing arrays alive while used.
// File encoding, metadata, and hierarchy validation are separate steps.
struct PostingDataView {
    VectorBlock vectors;
    std::span<const VecId> ids;
    CsrView<RowId> owned;
    CsrView<RowId> overlap_rows;
    std::span<const CentroidDistance> overlap_distances;
    CentroidBlock centroids;
    std::span<const float> radii;
    bool rows_clustered = false;
};

// Writer-side validation only: does not recompute means, radii, or distances.
// Expected input errors return invalid_argument; allocation may throw bad_alloc.
[[nodiscard]] Status validate_postings(const PostingDataView& input);

} // namespace vdb::segment_io
