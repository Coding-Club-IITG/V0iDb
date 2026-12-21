#include "vdb/distance.hpp"

#include "vdb/types.hpp"

#include <cassert>
#include <cstdint>
#include <vector>
#if defined(_MSC_VER)
#define VDB_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define VDB_RESTRICT __restrict__
#else
#define VDB_RESTRICT
#endif

// Loops preceded by `// VDB_HOT_LOOP [compiler...]` must be vectorised; CI fails when the
// compiler's vectorisation report (VDB_VECTORISATION_REPORT=ON) says otherwise. With no compiler
// list the loop is checked on every compiler; otherwise only on the listed ones (gcc, clang,
// msvc). See python/check_vectorisation.py.
namespace vdb::distance {
namespace {
constexpr std::uint32_t kAccumulators = 8U;
constexpr std::size_t kVectorTile = 256U;

template <typename T> [[nodiscard]] T combine(const T (&a)[kAccumulators]) noexcept {
    return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
}

[[nodiscard]] ScanDistance l2_single_u8(const std::uint8_t* a, const std::uint8_t* b,
                                        std::uint32_t stride) noexcept {
    std::int32_t accumulator = 0;
    // VDB_HOT_LOOP
    for (std::uint32_t i = 0; i < stride; ++i) {
        const std::int32_t difference =
            static_cast<std::int32_t>(a[i]) - static_cast<std::int32_t>(b[i]);
        accumulator += difference * difference;
    }
    return accumulator;
}

// [[nodiscard]] CentroidDistance l2_single_f32(const std::uint8_t* q, const float* c,
//                                              std::uint32_t stride) noexcept {
//     float accumulator[kAccumulators] = {};
//     for (std::uint32_t i = 0; i < stride; i += kAccumulators) {
//         for (std::uint32_t j = 0; j < kAccumulators; ++j) {
//             const float difference = static_cast<float>(q[i + j]) - c[i + j];
//             accumulator[j] += difference * difference;
//         }
//     }
//     return combine(accumulator);
// }

// [[nodiscard]] double inner_product(const float* x, const float* y, std::uint32_t stride) noexcept
// {
//     double accumulator[kAccumulators] = {};
//     for (std::uint32_t i = 0; i < stride; i += kAccumulators) {
//         for (std::uint32_t j = 0; j < kAccumulators; ++j) {
//             accumulator[j] += static_cast<double>(x[i + j]) * static_cast<double>(y[i + j]);
//         }
//     }
//     return combine(accumulator);
// }
[[nodiscard]] CentroidDistance l2_single_f32(const std::uint8_t* VDB_RESTRICT q,
                                             const float* VDB_RESTRICT c,
                                             std::uint32_t stride) noexcept {
    alignas(32) float accumulator[kAccumulators] = {};
    const std::uint32_t count = stride & ~(kAccumulators - 1U);
    // VDB_HOT_LOOP gcc
    for (std::uint32_t i = 0; i < count; i += kAccumulators) {
        alignas(32) float qf[kAccumulators];
        for (std::uint32_t j = 0; j < kAccumulators; ++j) {
            qf[j] = static_cast<float>(q[i + j]);
        }
        for (std::uint32_t j = 0; j < kAccumulators; ++j) {
            const float difference = qf[j] - c[i + j];
            accumulator[j] += difference * difference;
        }
    }
    return combine(accumulator);
}

[[nodiscard]] double inner_product(const float* VDB_RESTRICT x, const float* VDB_RESTRICT y,
                                   std::uint32_t stride) noexcept {
    alignas(32) double accumulator[kAccumulators] = {};
    const std::uint32_t count = stride & ~(kAccumulators - 1U);
    // VDB_HOT_LOOP gcc
    for (std::uint32_t i = 0; i < count; i += kAccumulators) {
        for (std::uint32_t j = 0; j < kAccumulators; ++j) {
            accumulator[j] += static_cast<double>(x[i + j]) * static_cast<double>(y[i + j]);
        }
    }
    return combine(accumulator);
}

[[nodiscard]] double squared_norm(const float* row, std::uint32_t stride) noexcept {
    return inner_product(row, row, stride);
}

[[nodiscard]] std::int32_t squared_norm_u8(const std::uint8_t* row, std::uint32_t stride) noexcept {
    std::int32_t accumulator = 0;
    // VDB_HOT_LOOP
    for (std::uint32_t i = 0; i < stride; ++i) {
        const auto value = static_cast<std::int32_t>(row[i]);
        accumulator += value * value;
    }
    return accumulator;
}

template <typename T> void assert_padding_is_zero([[maybe_unused]] const MatrixView<T>& block) {
#ifndef NDEBUG
    for (std::size_t row = 0; row < block.rows; ++row) {
        const std::size_t start = row * block.stride;
        for (std::uint32_t lane = block.dimension; lane < block.stride; ++lane) {
            assert(block.data[start + lane] == static_cast<T>(0) &&
                   "padding lane is not zero; distances would be wrong");
        }
    }
#endif
}

template <typename T> [[nodiscard]] Status validate_block(const MatrixView<T>& block) {
    if (block.stride == 0U || block.dimension == 0U || block.dimension > block.stride) {
        return Status(StatusCode::invalid_argument, "Block dimension must be in [1, stride]");
    }
    if (block.stride % dimension_multiple != 0U) {
        return Status(StatusCode::invalid_argument, "Block stride must be a multiple of 32");
    }
    if (block.stride > max_dimension) {
        return Status(StatusCode::invalid_argument, "Block stride exceeds max_dimension");
    }
    if (block.data.size() != block.rows * static_cast<std::size_t>(block.stride)) {
        return Status(StatusCode::invalid_argument, "Block data length must equal rows * stride");
    }
    return {};
}

template <typename T>
[[nodiscard]] Status validate_one_to_many(VectorView query, const MatrixView<T>& base,
                                          std::size_t out_size) {
    if (Status status = validate_block(base); !status.ok()) {
        return status;
    }
    if (query.size() != base.stride) {
        return Status(StatusCode::invalid_argument, "Query length must equal base stride");
    }
    if (out_size != base.rows) {
        return Status(StatusCode::invalid_argument, "Output length must equal base rows");
    }
    return {};
}

template <typename T>
[[nodiscard]] Status validate_many_to_many(const MatrixView<T>& vectors,
                                           const CentroidBlock& centroids, std::size_t out_size) {
    if (Status status = validate_block(vectors); !status.ok()) {
        return status;
    }
    if (Status status = validate_block(centroids); !status.ok()) {
        return status;
    }
    if (vectors.dimension != centroids.dimension || vectors.stride != centroids.stride) {
        return Status(StatusCode::invalid_argument,
                      "Vectors and centroids must share dimension and stride");
    }
    if (out_size != vectors.rows * centroids.rows) {
        return Status(StatusCode::invalid_argument,
                      "Output length must equal vectors.rows * centroids.rows");
    }
    return {};
}

[[nodiscard]] std::vector<double> squared_norms_of(const CentroidBlock& block) {
    std::vector<double> norms(block.rows, 0.0);
    const float* data = block.data.data();
    for (std::size_t row = 0; row < block.rows; ++row) {
        norms[row] = squared_norm(data + (row * block.stride), block.stride);
    }
    return norms;
}

void many_to_many_f32(const float* vectors, std::size_t vector_rows, const double* vector_norms,
                      const CentroidBlock& centroids, const double* centroid_norms,
                      std::size_t out_row_offset, std::span<CentroidDistance> out) {
    const float* centroid_data = centroids.data.data();
    for (std::size_t row = 0; row < vector_rows; ++row) {
        const float* x = vectors + (row * centroids.stride);
        const std::size_t out_base = (out_row_offset + row) * centroids.rows;
        for (std::size_t centroid = 0; centroid < centroids.rows; ++centroid) {
            const float* c = centroid_data + (centroid * centroids.stride);
            const double squared = vector_norms[row] -
                                   (2.0 * inner_product(x, c, centroids.stride)) +
                                   centroid_norms[centroid];
            out[out_base + centroid] = static_cast<CentroidDistance>(squared > 0.0 ? squared : 0.0);
        }
    }
}

} // namespace

Status l2_one_to_many(VectorView query, VectorBlock base, std::span<ScanDistance> out,
                      Counters& counters) {
    if (Status status = validate_one_to_many(query, base, out.size()); !status.ok()) {
        return status;
    }
    assert_padding_is_zero(base);

    const std::uint8_t* data = base.data.data();
    for (std::size_t row = 0; row < base.rows; ++row) {
        out[row] = l2_single_u8(query.data(), data + (row * base.stride), base.stride);
    }

    counters.scan_distances += base.rows;
    counters.vectors_scanned += base.rows;
    return {};
}

Status l2_one_to_many(VectorView query, CentroidBlock centroids, std::span<CentroidDistance> out,
                      Counters& counters) {
    if (Status status = validate_one_to_many(query, centroids, out.size()); !status.ok()) {
        return status;
    }
    assert_padding_is_zero(centroids);

    const float* data = centroids.data.data();
    for (std::size_t row = 0; row < centroids.rows; ++row) {
        out[row] = l2_single_f32(query.data(), data + (row * centroids.stride), centroids.stride);
    }

    counters.centroid_distances += centroids.rows;
    return {};
}

Status l2_many_to_many(VectorBlock vectors, CentroidBlock centroids,
                       std::span<CentroidDistance> out, Counters& counters) {
    if (Status status = validate_many_to_many(vectors, centroids, out.size()); !status.ok()) {
        return status;
    }
    assert_padding_is_zero(vectors);
    assert_padding_is_zero(centroids);
    if (vectors.rows == 0U || centroids.rows == 0U) {
        return {};
    }

    const std::vector<double> centroid_norms = squared_norms_of(centroids);
    const std::size_t tile_rows = vectors.rows < kVectorTile ? vectors.rows : kVectorTile;
    std::vector<float> staged(tile_rows * static_cast<std::size_t>(vectors.stride));
    std::vector<double> vector_norms(tile_rows, 0.0);

    const std::uint8_t* data = vectors.data.data();
    for (std::size_t base = 0; base < vectors.rows; base += kVectorTile) {
        const std::size_t end =
            base + kVectorTile < vectors.rows ? base + kVectorTile : vectors.rows;
        const std::size_t count = end - base;

        for (std::size_t row = 0; row < count; ++row) {
            const std::uint8_t* source = data + ((base + row) * vectors.stride);
            float* target = staged.data() + (row * vectors.stride);
            // VDB_HOT_LOOP
            for (std::uint32_t lane = 0; lane < vectors.stride; ++lane) {
                target[lane] = static_cast<float>(source[lane]);
            }
            vector_norms[row] = static_cast<double>(squared_norm_u8(source, vectors.stride));
        }

        many_to_many_f32(staged.data(), count, vector_norms.data(), centroids,
                         centroid_norms.data(), base, out);
    }

    counters.centroid_distances += vectors.rows * centroids.rows;
    counters.vectors_scanned += vectors.rows;
    return {};
}

Status l2_many_to_many(CentroidBlock vectors, CentroidBlock centroids,
                       std::span<CentroidDistance> out, Counters& counters) {
    if (Status status = validate_many_to_many(vectors, centroids, out.size()); !status.ok()) {
        return status;
    }
    assert_padding_is_zero(vectors);
    assert_padding_is_zero(centroids);
    if (vectors.rows == 0U || centroids.rows == 0U) {
        return {};
    }

    const std::vector<double> centroid_norms = squared_norms_of(centroids);
    const std::vector<double> vector_norms = squared_norms_of(vectors);
    many_to_many_f32(vectors.data.data(), vectors.rows, vector_norms.data(), centroids,
                     centroid_norms.data(), 0U, out);

    counters.centroid_distances += vectors.rows * centroids.rows;
    return {};
}

} // namespace vdb::distance
