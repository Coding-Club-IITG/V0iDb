#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace vdb {

using VecId = std::uint64_t; // External ID.
using RowId = std::uint32_t; // Segment-local row; segments contain fewer than 2^32 rows.
using SegmentId = std::uint64_t;
using PostingId = std::uint32_t;
using NodeId = std::uint32_t;
using Lsn = std::uint64_t;
using ScanDistance = std::int32_t; // Exact squared L2 for uint8 vectors.
using CentroidDistance = float;    // Squared L2 for centroid comparisons.
using Blob = std::span<const std::byte>;
using VectorView = std::span<const std::uint8_t>;

inline constexpr std::uint32_t dimension_multiple = 32;
inline constexpr std::size_t block_alignment = 64;
// A uint8 component contributes at most 255^2 (65025) to squared L2.
inline constexpr std::uint32_t max_dimension =
    (std::numeric_limits<ScanDistance>::max() / 65025 / dimension_multiple) * dimension_multiple;
inline constexpr PostingId invalid_posting = std::numeric_limits<PostingId>::max();

struct Result {
    VecId id = 0;
    ScanDistance distance = 0;
    bool operator==(const Result&) const = default;
};

struct ResultLess {
    constexpr bool operator()(const Result& a, const Result& b) const noexcept {
        return a.distance < b.distance || (a.distance == b.distance && a.id < b.id);
    }
};

// Borrowed, row-major data: rows * stride elements, with zero padding after dimension.
template <typename T> struct MatrixView {
    std::span<const T> data;
    std::size_t rows = 0;
    std::uint32_t dimension = 0;
    std::uint32_t stride = 0;
};

using VectorBlock = MatrixView<std::uint8_t>;
using CentroidBlock = MatrixView<float>;

// row_count + 1 nondecreasing offsets, from zero to entries.size().
template <typename T> struct CsrView {
    std::span<const std::uint64_t> offsets;
    std::span<const T> entries;
};

struct OverlapEntry {
    RowId row = 0;
    CentroidDistance distance = 0; // Squared distance to this posting's centroid.
};

enum class MetadataEncoding { none, sparse, dense };

} // namespace vdb
