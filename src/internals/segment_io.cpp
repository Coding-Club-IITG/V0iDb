#include "segment_io.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace vdb::segment_io {
namespace {

Status invalid(const char* message) {
    return {StatusCode::invalid_argument, message};
}

template <typename T> bool valid_matrix(MatrixView<T> matrix) {
    if (matrix.dimension == 0 || matrix.dimension > max_dimension) {
        return false;
    }
    const auto padded =
        (matrix.dimension + dimension_multiple - 1) / dimension_multiple * dimension_multiple;
    // Divide before multiplying to avoid overflowing rows * stride.
    return matrix.stride == padded && matrix.data.size() % matrix.stride == 0 &&
           matrix.data.size() / matrix.stride == matrix.rows;
}

bool valid_offsets(CsrView<RowId> csr, std::size_t lists) {
    if (csr.offsets.size() != lists + 1 || csr.offsets.front() != 0 ||
        csr.offsets.back() != csr.entries.size()) {
        return false;
    }
    for (std::size_t i = 1; i < csr.offsets.size(); ++i) {
        if (csr.offsets[i] < csr.offsets[i - 1]) {
            return false;
        }
    }
    return true;
}

} // namespace

Status validate_postings(const PostingDataView& input) {
    const auto n = input.vectors.rows;
    const auto k = input.centroids.rows;
    if (n == 0 || n > std::numeric_limits<RowId>::max() || k == 0 || k > n) {
        return invalid("segment and owned postings must be nonempty and fit row limits");
    }
    if (!valid_matrix(input.vectors) || !valid_matrix(input.centroids) ||
        input.centroids.dimension != input.vectors.dimension ||
        input.centroids.stride != input.vectors.stride || input.ids.size() != n ||
        input.radii.size() != k) {
        return invalid("invalid vector, centroid, ID, or radius shape");
    }
    if (!valid_offsets(input.owned, k) || !valid_offsets(input.overlap_rows, k) ||
        input.overlap_distances.size() != input.overlap_rows.entries.size()) {
        return invalid("invalid posting CSR or overlap distance count");
    }

    const auto stride = input.vectors.stride;
    const auto dimension = input.vectors.dimension;
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t d = dimension; d < stride; ++d) {
            if (input.vectors.data[row * stride + d] != 0) {
                return invalid("vector padding must be zero");
            }
        }
    }
    for (std::size_t posting = 0; posting < k; ++posting) {
        if (!std::isfinite(input.radii[posting]) || input.radii[posting] < 0) {
            return invalid("posting radii must be finite and nonnegative");
        }
        for (std::size_t d = 0; d < stride; ++d) {
            const auto value = input.centroids.data[posting * stride + d];
            if (!std::isfinite(value) ||
                (d >= dimension && std::bit_cast<std::uint32_t>(value) != 0)) {
                return invalid("centroids must be finite with zero padding");
            }
        }
    }

    // One byte per row establishes unique ownership without quadratic searches.
    std::vector<std::uint8_t> seen(n, 0);
    for (std::size_t posting = 0; posting < k; ++posting) {
        const auto first = static_cast<std::size_t>(input.owned.offsets[posting]);
        const auto last = static_cast<std::size_t>(input.owned.offsets[posting + 1]);
        if (first == last) {
            return invalid("empty owned postings cannot be written");
        }
        for (auto i = first; i < last; ++i) {
            const auto row = input.owned.entries[i];
            if (row >= n || seen[row] != 0 || (i != first && row <= input.owned.entries[i - 1])) {
                return invalid("owned rows must be in range, sorted, and uniquely owned");
            }
            if (input.rows_clustered && row != i) {
                return invalid("clustered owned postings must follow packed row order");
            }
            seen[row] = 1;
        }

        const auto overlap_first = static_cast<std::size_t>(input.overlap_rows.offsets[posting]);
        const auto overlap_last = static_cast<std::size_t>(input.overlap_rows.offsets[posting + 1]);
        // Merge-style membership checking uses the sorted owned rows.
        auto owned_index = first;
        for (auto i = overlap_first; i < overlap_last; ++i) {
            const auto row = input.overlap_rows.entries[i];
            const auto distance = input.overlap_distances[i];
            if (row >= n || (i != overlap_first && row <= input.overlap_rows.entries[i - 1]) ||
                !std::isfinite(distance) || distance < 0) {
                return invalid("invalid overlap row order, row index, or distance");
            }
            while (owned_index < last && input.owned.entries[owned_index] < row) {
                ++owned_index;
            }
            if (owned_index < last && input.owned.entries[owned_index] == row) {
                return invalid("overlap cannot contain a posting's own rows");
            }
        }
    }
    for (const auto present : seen) {
        if (present == 0) {
            return invalid("every vector must have an owner");
        }
    }
    return {};
}

} // namespace vdb::segment_io
