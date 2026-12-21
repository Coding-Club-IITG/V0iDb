
#include "internals/distance_ref.hpp"
#include "internals/scan.h"
#include "vdb/counters.hpp"
#include "vdb/distance.hpp"
#include "vdb/status.hpp"
#include "vdb/storage.hpp"
#include "vdb/topk.hpp"
#include "vdb/types.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <thread>
#include <vector>

namespace vdb {
namespace {
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters) -- test helper; call sites are explicit
std::vector<std::uint8_t> padded_query(std::uint32_t dimension, std::uint32_t stride,
                                       std::mt19937& random) {
    std::vector<std::uint8_t> query(stride, std::uint8_t{0});
    std::uniform_int_distribution<int> byte(0, 255);
    for (std::uint32_t lane = 0; lane < dimension; ++lane) {
        query[lane] = static_cast<std::uint8_t>(byte(random));
    }
    return query;
}

class VectorStoreDouble final : public VectorStore {
  public:
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters) -- test helper; call sites are explicit
    VectorStoreDouble(std::uint32_t dimension, std::uint32_t stride)
        : dimension_(dimension), stride_(stride) {}

    RowId add_row(std::span<const std::uint8_t> values, VecId id) {
        const auto row = static_cast<RowId>(ids_.size());
        data_.insert(data_.end(), values.begin(), values.end());
        data_.insert(data_.end(), stride_ - values.size(), std::uint8_t{0});
        ids_.push_back(id);
        return row;
    }

    void poison_padding(RowId row, std::uint8_t value) {
        for (std::uint32_t lane = dimension_; lane < stride_; ++lane) {
            data_[(static_cast<std::size_t>(row) * stride_) + lane] = value;
        }
    }

    std::uint64_t size() const noexcept override { return ids_.size(); }
    std::uint32_t dimension() const noexcept override { return dimension_; }
    std::uint32_t stride() const noexcept override { return stride_; }

    StatusOr<VectorView> at(RowId row) const override {
        if (row >= ids_.size()) {
            return Status(StatusCode::not_found, "VectorStoreDouble::at row out of range");
        }
        return VectorView(data_).subspan(static_cast<std::size_t>(row) * stride_, stride_);
    }

    StatusOr<VectorBlock> block(RowId first, std::size_t count) const override {
        if (first > ids_.size() || count > ids_.size() - first) {
            return Status(StatusCode::not_found, "VectorStoreDouble::block range out of bounds");
        }
        return VectorBlock{
            VectorView(data_).subspan(static_cast<std::size_t>(first) * stride_, count * stride_),
            count, dimension_, stride_};
    }

    StatusOr<VecId> id(RowId row) const override {
        if (row >= ids_.size()) {
            return Status(StatusCode::not_found, "VectorStoreDouble::id row out of range");
        }
        return ids_[static_cast<std::size_t>(row)];
    }

  private:
    std::vector<std::uint8_t> data_;
    std::vector<VecId> ids_;
    std::uint32_t dimension_;
    std::uint32_t stride_;
};

class TopKDouble final : public TopK {
  public:
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters) -- test helper; call sites are explicit
    Status reset(std::size_t k, std::size_t max_candidates) override {
        if (k == 0U) {
            return Status(StatusCode::invalid_argument, "TopK requires k > 0");
        }
        k_ = k;
        max_candidates_ = max_candidates;
        candidates_.clear();
        return {};
    }

    Status push(Result candidate) override {
        if (k_ == 0U) {
            return Status(StatusCode::failed_precondition, "TopK used before reset");
        }
        const auto existing =
            std::find_if(candidates_.begin(), candidates_.end(),
                         [candidate](const Result& held) { return held.id == candidate.id; });
        if (existing != candidates_.end()) {
            existing->distance = std::min(existing->distance, candidate.distance);
            return {};
        }
        if (max_candidates_ != 0U && candidates_.size() >= max_candidates_) {
            return Status(StatusCode::resource_exhausted, "TopK candidate capacity exceeded");
        }
        candidates_.push_back(candidate);
        return {};
    }

    Status merge(std::span<const Result> candidates) override {
        for (const Result& candidate : candidates) {
            if (Status status = push(candidate); !status.ok()) {
                return status;
            }
        }
        return {};
    }

    StatusOr<std::size_t> sorted(std::span<Result> out) const override {
        if (out.size() < k_) {
            return Status(StatusCode::invalid_argument, "TopK output span smaller than k");
        }
        std::vector<Result> ordered = candidates_;
        std::sort(ordered.begin(), ordered.end(), ResultLess{});
        const std::size_t written = std::min(k_, ordered.size());
        std::copy_n(ordered.begin(), written, out.begin());
        return written;
    }

    [[nodiscard]] std::size_t candidate_count() const noexcept { return candidates_.size(); }

  private:
    std::vector<Result> candidates_;
    std::size_t k_ = 0U;
    std::size_t max_candidates_ = 0U;
};

constexpr float kRefKernelRelativeTolerance = 1.0e-6F;
constexpr float kExpandedDirectRelativeTolerance = 1.0e-5F;

[[nodiscard]] ScanDistance l2_ref(VectorView a, VectorView b) {
    return distance_ref::l2_sq_u8(a, b, static_cast<std::uint32_t>(a.size()));
}

[[nodiscard]] CentroidDistance l2_ref(VectorView q, std::span<const float> centroid,
                                      std::uint32_t dim) {
    return distance_ref::l2_sq_u8_f32(q, centroid, dim);
}

template <typename T>
[[nodiscard]] CentroidDistance expanded_ref(std::span<const T> x, std::span<const float> centroid,
                                            std::uint32_t dim) {
    double x_norm = 0.0;
    double c_norm = 0.0;
    double inner = 0.0;
    for (std::uint32_t i = 0; i < dim; ++i) {
        const auto xi = static_cast<double>(x[i]);
        const auto ci = static_cast<double>(centroid[i]);
        x_norm += xi * xi;
        c_norm += ci * ci;
        inner += xi * ci;
    }
    return static_cast<CentroidDistance>(x_norm - (2.0 * inner) + c_norm);
}

[[nodiscard]] CentroidDistance l2_ref_expanded(VectorView x, std::span<const float> centroid,
                                               std::uint32_t dim) {
    return expanded_ref<std::uint8_t>(x, centroid, dim);
}

[[nodiscard]] CentroidDistance l2_ref_expanded(std::span<const float> x,
                                               std::span<const float> centroid, std::uint32_t dim) {
    return expanded_ref<float>(x, centroid, dim);
}

constexpr std::uint32_t pad_to_multiple(std::uint32_t dimension) {
    return ((dimension + dimension_multiple - 1U) / dimension_multiple) * dimension_multiple;
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters) -- test helper; call sites are explicit
void expect_close(float actual, float expected, float relative_tolerance, const char* context) {
    const float magnitude = std::fabs(expected);
    const float allowed = std::max(relative_tolerance * magnitude, 1.0e-4F);
    EXPECT_NEAR(actual, expected, allowed) << context << " (expected " << expected << ')';
}

class PaddedRows {
  public:
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters) -- test helper; call sites are explicit
    PaddedRows(std::size_t rows, std::uint32_t dimension, std::uint32_t stride)
        : rows_(rows), dimension_(dimension), stride_(stride),
          storage_(rows * static_cast<std::size_t>(stride), std::uint8_t{0}) {}

    void set(std::size_t row, std::uint32_t lane, std::uint8_t value) {
        storage_[(row * static_cast<std::size_t>(stride_)) + lane] = value;
    }

    void fill_random(std::mt19937& random) {
        for (std::size_t row = 0; row < rows_; ++row) {
            const std::vector<std::uint8_t> values = padded_query(dimension_, dimension_, random);
            for (std::uint32_t lane = 0; lane < dimension_; ++lane) {
                set(row, lane, values[lane]);
            }
        }
    }

    [[nodiscard]] VectorBlock view() const {
        return VectorBlock{storage_, rows_, dimension_, stride_};
    }

    [[nodiscard]] VectorView row(std::size_t index) const {
        return VectorView(storage_).subspan(index * static_cast<std::size_t>(stride_), stride_);
    }

  private:
    std::size_t rows_;
    std::uint32_t dimension_;
    std::uint32_t stride_;
    std::vector<std::uint8_t> storage_;
};

class PaddedFloatRows {
  public:
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters) -- test helper; call sites are explicit
    PaddedFloatRows(std::size_t rows, std::uint32_t dimension, std::uint32_t stride)
        : rows_(rows), dimension_(dimension), stride_(stride),
          storage_(rows * static_cast<std::size_t>(stride), 0.0F) {}

    void set(std::size_t row, std::uint32_t lane, float value) {
        storage_[(row * static_cast<std::size_t>(stride_)) + lane] = value;
    }

    void fill_random(std::mt19937& random) {
        std::uniform_real_distribution<float> value(0.0F, 255.0F);
        for (std::size_t row = 0; row < rows_; ++row) {
            for (std::uint32_t lane = 0; lane < dimension_; ++lane) {
                set(row, lane, value(random));
            }
        }
    }

    [[nodiscard]] CentroidBlock view() const {
        return CentroidBlock{storage_, rows_, dimension_, stride_};
    }

    [[nodiscard]] std::span<const float> row(std::size_t index) const {
        return std::span<const float>(storage_).subspan(index * static_cast<std::size_t>(stride_),
                                                        stride_);
    }

  private:
    std::size_t rows_;
    std::uint32_t dimension_;
    std::uint32_t stride_;
    std::vector<float> storage_;
};

TEST(DistanceIntegerKernel, MatchesReferenceExactlyOnRandomInputs) {
    std::mt19937 random(20261217U);
    for (const std::uint32_t dimension : {1U, 31U, 32U, 33U, 64U, 96U, 127U, 128U, 129U, 256U}) {
        const std::uint32_t stride = pad_to_multiple(dimension);
        constexpr std::size_t kRows = 37U;

        PaddedRows base(kRows, dimension, stride);
        base.fill_random(random);
        const std::vector<std::uint8_t> query = padded_query(dimension, stride, random);

        std::vector<ScanDistance> out(kRows, -1);
        Counters counters;
        const Status status = distance::l2_one_to_many(query, base.view(), out, counters);
        ASSERT_TRUE(status.ok()) << status.message();

        for (std::size_t row = 0; row < kRows; ++row) {
            EXPECT_EQ(out[row], l2_ref(query, base.row(row)))
                << "dimension=" << dimension << " row=" << row;
        }
    }
}

TEST(DistanceIntegerKernel, MatchesReferenceOnAdversarialInputs) {
    constexpr std::uint32_t kDim = 128U;
    constexpr std::size_t kAllZero = 0U;
    constexpr std::size_t kAllMax = 1U;
    constexpr std::size_t kOneDiffers = 2U;
    constexpr std::size_t kRows = 3U;

    PaddedRows base(kRows, kDim, kDim);
    for (std::uint32_t lane = 0; lane < kDim; ++lane) {
        base.set(kAllMax, lane, 255U);
        base.set(kOneDiffers, lane, 7U);
    }
    base.set(kOneDiffers, 63U, 8U);

    const std::vector<std::uint8_t> query(kDim, std::uint8_t{7});
    std::vector<ScanDistance> out(kRows, -1);
    Counters counters;
    ASSERT_TRUE(distance::l2_one_to_many(query, base.view(), out, counters).ok());

    EXPECT_EQ(out[kAllZero], l2_ref(query, base.row(kAllZero)));
    EXPECT_EQ(out[kAllMax], l2_ref(query, base.row(kAllMax)));
    EXPECT_EQ(out[kOneDiffers], l2_ref(query, base.row(kOneDiffers)));

    EXPECT_EQ(out[kAllZero], 128 * 7 * 7);
    EXPECT_EQ(out[kAllMax], 128 * 248 * 248);
    EXPECT_EQ(out[kOneDiffers], 1);
}

TEST(DistanceIntegerKernel, MaximumDistanceAtMaximumDimensionDoesNotOverflow) {
    constexpr std::uint32_t kStride = max_dimension;
    static_assert(kStride % dimension_multiple == 0U);

    PaddedRows base(1U, kStride, kStride);
    const std::vector<std::uint8_t> query(kStride, std::uint8_t{255});

    std::vector<ScanDistance> out(1U, -1);
    Counters counters;
    ASSERT_TRUE(distance::l2_one_to_many(query, base.view(), out, counters).ok());

    constexpr std::int64_t kExpected = std::int64_t{kStride} * 255 * 255;
    static_assert(kExpected <= std::numeric_limits<ScanDistance>::max());
    EXPECT_EQ(out[0], static_cast<ScanDistance>(kExpected));
    EXPECT_EQ(out[0], l2_ref(query, base.row(0U)));
}

TEST(DistanceIntegerKernel, ZeroPaddingDoesNotAffectTheLogicalDistance) {
    constexpr std::uint32_t kDim = 96U;
    constexpr std::uint32_t kStride = 128U;

    PaddedRows base(1U, kDim, kStride);
    for (std::uint32_t lane = 0; lane < kDim; ++lane) {
        base.set(0U, lane, static_cast<std::uint8_t>(lane));
    }

    std::vector<std::uint8_t> query(kStride, std::uint8_t{0});
    for (std::uint32_t lane = 0; lane < kDim; ++lane) {
        query[lane] = 10U;
    }

    std::vector<ScanDistance> out(1U, -1);
    Counters counters;
    ASSERT_TRUE(distance::l2_one_to_many(query, base.view(), out, counters).ok());

    std::int64_t expected = 0;
    for (std::uint32_t lane = 0; lane < kDim; ++lane) {
        const std::int64_t difference = 10 - static_cast<std::int64_t>(lane);
        expected += difference * difference;
    }
    EXPECT_EQ(out[0], static_cast<ScanDistance>(expected));
}

TEST(DistanceIntegerKernel, EmptyBaseSucceedsAndLeavesCountersAlone) {
    PaddedRows base(0U, 128U, 128U);
    const std::vector<std::uint8_t> query(128U, std::uint8_t{3});
    std::vector<ScanDistance> out;
    Counters counters;

    ASSERT_TRUE(distance::l2_one_to_many(query, base.view(), out, counters).ok());
    EXPECT_EQ(counters.scan_distances, 0U);
    EXPECT_EQ(counters.vectors_scanned, 0U);
}

TEST(DistanceIntegerKernel, CountersAccumulateAcrossCalls) {
    constexpr std::size_t kRows = 11U;
    PaddedRows base(kRows, 64U, 64U);
    const std::vector<std::uint8_t> query(64U, std::uint8_t{1});
    std::vector<ScanDistance> out(kRows, -1);
    Counters counters;

    ASSERT_TRUE(distance::l2_one_to_many(query, base.view(), out, counters).ok());
    ASSERT_TRUE(distance::l2_one_to_many(query, base.view(), out, counters).ok());

    EXPECT_EQ(counters.scan_distances, 2U * kRows);
    EXPECT_EQ(counters.vectors_scanned, 2U * kRows);
    EXPECT_EQ(counters.centroid_distances, 0U);
}

TEST(DistanceIntegerKernel, InvalidShapesLeaveOutputUnchanged) {
    constexpr std::size_t kRows = 4U;
    constexpr std::uint32_t kStride = 64U;
    PaddedRows base(kRows, kStride, kStride);
    const std::vector<std::uint8_t> query(kStride, std::uint8_t{5});

    const auto expect_rejected = [](const char* what, VectorView bad_query, VectorBlock bad_base,
                                    std::size_t out_size) {
        std::vector<ScanDistance> out(out_size, -12345);
        Counters counters;
        const Status status = distance::l2_one_to_many(bad_query, bad_base, out, counters);
        EXPECT_EQ(status.code(), StatusCode::invalid_argument) << what;
        for (const ScanDistance value : out) {
            EXPECT_EQ(value, -12345) << what << " wrote to the output";
        }
        EXPECT_EQ(counters.scan_distances, 0U) << what << " touched counters";
    };

    const std::vector<std::uint8_t> short_query(kStride - 1U, std::uint8_t{5});
    expect_rejected("short query", short_query, base.view(), kRows);
    expect_rejected("short output", query, base.view(), kRows - 1U);

    VectorBlock unaligned = base.view();
    unaligned.stride = 63U;
    expect_rejected("stride not a multiple of 32", query, unaligned, kRows);

    VectorBlock oversized = base.view();
    oversized.stride = max_dimension + dimension_multiple;
    oversized.dimension = oversized.stride;
    expect_rejected("stride over max_dimension", query, oversized, kRows);

    VectorBlock wide = base.view();
    wide.dimension = kStride + 1U;
    expect_rejected("dimension greater than stride", query, wide, kRows);

    VectorBlock zero = base.view();
    zero.dimension = 0U;
    expect_rejected("zero dimension", query, zero, kRows);

    VectorBlock short_data = base.view();
    short_data.rows = kRows + 1U;
    expect_rejected("data shorter than rows * stride", query, short_data, kRows + 1U);
}

TEST(DistanceFloatKernel, MatchesDirectReferenceWithinDocumentedTolerance) {
    std::mt19937 random(20261218U);
    for (const std::uint32_t dimension : {1U, 32U, 96U, 128U, 257U}) {
        const std::uint32_t stride = pad_to_multiple(dimension);
        constexpr std::size_t kRows = 23U;

        PaddedFloatRows centroids(kRows, dimension, stride);
        centroids.fill_random(random);
        const std::vector<std::uint8_t> query = padded_query(dimension, stride, random);

        std::vector<CentroidDistance> out(kRows, -1.0F);
        Counters counters;
        const Status status = distance::l2_one_to_many(query, centroids.view(), out, counters);
        ASSERT_TRUE(status.ok()) << status.message();

        for (std::size_t row = 0; row < kRows; ++row) {
            expect_close(out[row], l2_ref(query, centroids.row(row), stride),
                         kRefKernelRelativeTolerance, "float one_to_many vs direct reference");
        }
        EXPECT_EQ(counters.centroid_distances, kRows);
    }
}

TEST(DistanceFloatKernel, IsExactWhenEveryTermIsRepresentable) {
    constexpr std::uint32_t kStride = 128U;
    PaddedFloatRows centroids(1U, kStride, kStride);
    for (std::uint32_t lane = 0; lane < kStride; ++lane) {
        centroids.set(0U, lane, static_cast<float>(lane % 4U));
    }
    const std::vector<std::uint8_t> query(kStride, std::uint8_t{2});

    std::vector<CentroidDistance> out(1U, -1.0F);
    Counters counters;
    ASSERT_TRUE(distance::l2_one_to_many(query, centroids.view(), out, counters).ok());
    EXPECT_EQ(out[0], l2_ref(query, centroids.row(0U), kStride));
}

TEST(DistanceFloatKernel, RejectsInvalidShapes) {
    PaddedFloatRows centroids(4U, 64U, 64U);
    const std::vector<std::uint8_t> query(64U, std::uint8_t{1});
    std::vector<CentroidDistance> out(3U, -1.0F);
    Counters counters;
    EXPECT_EQ(distance::l2_one_to_many(query, centroids.view(), out, counters).code(),
              StatusCode::invalid_argument);
    EXPECT_EQ(out[0], -1.0F);
}

TEST(DistanceManyToMany, Uint8AgainstFloatMatchesExpandedReference) {
    std::mt19937 random(20261219U);
    for (const std::uint32_t dimension : {32U, 128U}) {
        const std::uint32_t stride = pad_to_multiple(dimension);
        constexpr std::size_t kVectors = 19U;
        constexpr std::size_t kCentroids = 7U;

        PaddedRows vectors(kVectors, dimension, stride);
        vectors.fill_random(random);
        PaddedFloatRows centroids(kCentroids, dimension, stride);
        centroids.fill_random(random);

        std::vector<CentroidDistance> out(kVectors * kCentroids, -1.0F);
        Counters counters;
        const Status status =
            distance::l2_many_to_many(vectors.view(), centroids.view(), out, counters);
        ASSERT_TRUE(status.ok()) << status.message();

        for (std::size_t v = 0; v < kVectors; ++v) {
            for (std::size_t c = 0; c < kCentroids; ++c) {
                expect_close(out[(v * kCentroids) + c],
                             l2_ref_expanded(vectors.row(v), centroids.row(c), stride),
                             kRefKernelRelativeTolerance, "many_to_many vs expanded reference");
            }
        }
        EXPECT_EQ(counters.centroid_distances, kVectors * kCentroids);
    }
}

// Exercises more than one 256-row vector tile with a ragged final tile, using a stride that is
// large enough to catch indexing errors in the staged rows.
TEST(DistanceManyToMany, MultipleVectorTilesMatchExpandedReference) {
    std::mt19937 random(20261230U);
    constexpr std::uint32_t kStride = 1024U;
    constexpr std::size_t kVectors = 300U;
    constexpr std::size_t kCentroids = 37U;

    PaddedRows bytes(kVectors, kStride, kStride);
    bytes.fill_random(random);
    PaddedFloatRows floats(kVectors, kStride, kStride);
    floats.fill_random(random);
    PaddedFloatRows centroids(kCentroids, kStride, kStride);
    centroids.fill_random(random);

    std::vector<CentroidDistance> byte_out(kVectors * kCentroids, -1.0F);
    std::vector<CentroidDistance> float_out(kVectors * kCentroids, -1.0F);
    Counters counters;
    ASSERT_TRUE(distance::l2_many_to_many(bytes.view(), centroids.view(), byte_out, counters).ok());
    ASSERT_TRUE(
        distance::l2_many_to_many(floats.view(), centroids.view(), float_out, counters).ok());

    for (std::size_t v = 0; v < kVectors; ++v) {
        for (std::size_t c = 0; c < kCentroids; ++c) {
            const std::size_t index = (v * kCentroids) + c;
            expect_close(byte_out[index], l2_ref_expanded(bytes.row(v), centroids.row(c), kStride),
                         kRefKernelRelativeTolerance, "uint8 many_to_many across tiles");
            expect_close(float_out[index],
                         l2_ref_expanded(floats.row(v), centroids.row(c), kStride),
                         kRefKernelRelativeTolerance, "float many_to_many across tiles");
        }
    }
}

TEST(DistanceManyToMany, FloatAgainstFloatMatchesExpandedReference) {
    std::mt19937 random(20261220U);
    constexpr std::uint32_t kStride = 128U;
    constexpr std::size_t kVectors = 11U;
    constexpr std::size_t kCentroids = 5U;

    PaddedFloatRows vectors(kVectors, kStride, kStride);
    vectors.fill_random(random);
    PaddedFloatRows centroids(kCentroids, kStride, kStride);
    centroids.fill_random(random);

    std::vector<CentroidDistance> out(kVectors * kCentroids, -1.0F);
    Counters counters;
    ASSERT_TRUE(distance::l2_many_to_many(vectors.view(), centroids.view(), out, counters).ok());

    for (std::size_t v = 0; v < kVectors; ++v) {
        for (std::size_t c = 0; c < kCentroids; ++c) {
            expect_close(out[(v * kCentroids) + c],
                         l2_ref_expanded(vectors.row(v), centroids.row(c), kStride),
                         kRefKernelRelativeTolerance, "CB x CB vs expanded reference");
            expect_close(out[(v * kCentroids) + c],
                         distance_ref::l2_sq_f32(vectors.row(v), centroids.row(c), kStride),
                         kExpandedDirectRelativeTolerance, "CB x CB vs direct reference");
        }
    }
}

TEST(DistanceManyToMany, BothInputTypesMatchDirectReference) {
    std::mt19937 random(20261223U);
    constexpr std::uint32_t kDimension = 33U;
    constexpr std::uint32_t kStride = 64U;
    constexpr std::size_t kVectors = 13U;
    constexpr std::size_t kCentroids = 9U;
    PaddedRows bytes(kVectors, kDimension, kStride);
    PaddedFloatRows floats(kVectors, kDimension, kStride);
    PaddedFloatRows centroids(kCentroids, kDimension, kStride);
    bytes.fill_random(random);
    floats.fill_random(random);
    centroids.fill_random(random);

    std::vector<CentroidDistance> byte_out(kVectors * kCentroids, -1.0F);
    std::vector<CentroidDistance> float_out(kVectors * kCentroids, -1.0F);
    Counters byte_counters;
    Counters float_counters;
    ASSERT_TRUE(
        distance::l2_many_to_many(bytes.view(), centroids.view(), byte_out, byte_counters).ok());
    ASSERT_TRUE(
        distance::l2_many_to_many(floats.view(), centroids.view(), float_out, float_counters).ok());
    for (std::size_t v = 0; v < kVectors; ++v) {
        for (std::size_t c = 0; c < kCentroids; ++c) {
            const std::size_t index = v * kCentroids + c;
            expect_close(byte_out[index],
                         distance_ref::l2_sq_u8_f32(bytes.row(v), centroids.row(c), kDimension),
                         kExpandedDirectRelativeTolerance, "uint8 vs direct reference");
            expect_close(float_out[index],
                         distance_ref::l2_sq_f32(floats.row(v), centroids.row(c), kDimension),
                         kExpandedDirectRelativeTolerance, "float vs direct reference");
        }
    }
    EXPECT_EQ(byte_counters.centroid_distances, kVectors * kCentroids);
    EXPECT_EQ(float_counters.centroid_distances, kVectors * kCentroids);
}

TEST(DistanceManyToMany, AgreesWithLoopOfOneToManyWithinExpandedTolerance) {
    std::mt19937 random(20261221U);
    constexpr std::uint32_t kStride = 128U;
    constexpr std::size_t kVectors = 9U;
    constexpr std::size_t kCentroids = 6U;

    PaddedRows vectors(kVectors, kStride, kStride);
    vectors.fill_random(random);
    PaddedFloatRows centroids(kCentroids, kStride, kStride);
    centroids.fill_random(random);

    std::vector<CentroidDistance> blocked(kVectors * kCentroids, -1.0F);
    Counters blocked_counters;
    ASSERT_TRUE(
        distance::l2_many_to_many(vectors.view(), centroids.view(), blocked, blocked_counters)
            .ok());

    for (std::size_t v = 0; v < kVectors; ++v) {
        std::vector<CentroidDistance> direct(kCentroids, -1.0F);
        Counters direct_counters;
        ASSERT_TRUE(
            distance::l2_one_to_many(vectors.row(v), centroids.view(), direct, direct_counters)
                .ok());
        for (std::size_t c = 0; c < kCentroids; ++c) {
            expect_close(blocked[(v * kCentroids) + c], direct[c], kExpandedDirectRelativeTolerance,
                         "expanded vs direct");
        }
    }
}

TEST(DistanceManyToMany, CrossesTheStagingTileBoundary) {
    std::mt19937 random(20261222U);
    constexpr std::uint32_t kStride = 32U;
    constexpr std::size_t kVectors = 517U;
    constexpr std::size_t kCentroids = 3U;

    PaddedRows vectors(kVectors, kStride, kStride);
    vectors.fill_random(random);
    PaddedFloatRows centroids(kCentroids, kStride, kStride);
    centroids.fill_random(random);

    std::vector<CentroidDistance> out(kVectors * kCentroids, -1.0F);
    Counters counters;
    ASSERT_TRUE(distance::l2_many_to_many(vectors.view(), centroids.view(), out, counters).ok());

    for (std::size_t v = 0; v < kVectors; ++v) {
        for (std::size_t c = 0; c < kCentroids; ++c) {
            expect_close(out[(v * kCentroids) + c],
                         l2_ref_expanded(vectors.row(v), centroids.row(c), kStride),
                         kRefKernelRelativeTolerance, "staged tile boundary");
        }
    }
}

TEST(DistanceManyToMany, CoincidentPointsGiveExactlyZeroNeverNegative) {
    constexpr std::uint32_t kStride = 128U;
    PaddedRows vectors(1U, kStride, kStride);
    PaddedFloatRows centroids(1U, kStride, kStride);
    for (std::uint32_t lane = 0; lane < kStride; ++lane) {
        vectors.set(0U, lane, 200U);
        centroids.set(0U, lane, 200.0F);
    }

    std::vector<CentroidDistance> out(1U, -1.0F);
    Counters counters;
    ASSERT_TRUE(distance::l2_many_to_many(vectors.view(), centroids.view(), out, counters).ok());
    EXPECT_EQ(out[0], 0.0F);
    EXPECT_FALSE(std::signbit(out[0]));
}

TEST(DistanceManyToMany, EmptyOperandsSucceed) {
    PaddedRows vectors(0U, 32U, 32U);
    PaddedFloatRows centroids(4U, 32U, 32U);
    std::vector<CentroidDistance> out;
    Counters counters;
    EXPECT_TRUE(distance::l2_many_to_many(vectors.view(), centroids.view(), out, counters).ok());
    EXPECT_EQ(counters.centroid_distances, 0U);
}

TEST(DistanceManyToMany, RejectsMismatchedShapes) {
    PaddedRows vectors(3U, 64U, 64U);
    PaddedFloatRows centroids(2U, 32U, 32U);
    std::vector<CentroidDistance> out(6U, -1.0F);
    Counters counters;
    EXPECT_EQ(distance::l2_many_to_many(vectors.view(), centroids.view(), out, counters).code(),
              StatusCode::invalid_argument);

    PaddedFloatRows matching(2U, 64U, 64U);
    std::vector<CentroidDistance> wrong_size(5U, -1.0F);
    EXPECT_EQ(
        distance::l2_many_to_many(vectors.view(), matching.view(), wrong_size, counters).code(),
        StatusCode::invalid_argument);
}

TEST(DistanceReference, IntegerReferenceFormulationIsEquivalentForEveryBytePair) {
    std::vector<std::uint8_t> a(dimension_multiple, std::uint8_t{0});
    std::vector<std::uint8_t> b(dimension_multiple, std::uint8_t{0});
    for (int left = 0; left < 256; ++left) {
        for (int right = 0; right < 256; right += 7) {
            a[0] = static_cast<std::uint8_t>(left);
            b[0] = static_cast<std::uint8_t>(right);
            const std::int32_t difference = left - right;
            EXPECT_EQ(l2_ref(a, b), difference * difference);
            EXPECT_EQ(l2_ref(b, a), difference * difference);
        }
    }
}

constexpr std::uint32_t kDim = 128U;
constexpr std::uint32_t kStride = 128U;

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters) -- test helper; call sites are explicit
VectorStoreDouble make_store(std::size_t rows, std::uint32_t seed) {
    VectorStoreDouble store(kDim, kStride);
    std::mt19937 random(seed);
    for (std::size_t index = 0; index < rows; ++index) {
        store.add_row(padded_query(kDim, kDim, random), static_cast<VecId>(1000U + index));
    }
    return store;
}

std::vector<std::uint8_t> make_query(std::uint32_t seed) {
    std::mt19937 random(seed);
    return padded_query(kDim, kStride, random);
}

PostingView make_posting(std::span<const RowId> owned, std::span<const RowId> overlap_rows,
                         std::span<const CentroidDistance> overlap_distances,
                         std::span<const float> centroid, float radius) {
    PostingView posting;
    posting.id = 0U;
    posting.centroid = centroid;
    posting.owned = owned;
    posting.overlap_rows = overlap_rows;
    posting.overlap_distances = overlap_distances;
    posting.radius = radius;
    return posting;
}

TEST(ScanPosting, ScoresOwnedRowsExactlyAndResolvesExternalIds) {
    const VectorStoreDouble store = make_store(8U, 11U);
    const std::vector<std::uint8_t> query = make_query(12U);
    const std::vector<RowId> owned = {0U, 3U, 5U};

    scan::SeenSet seen;
    seen.reset(static_cast<std::size_t>(store.size()));
    TopKDouble out;
    ASSERT_TRUE(out.reset(owned.size(), 0U).ok());
    Counters counters;

    ASSERT_TRUE(
        scan::posting(query, store, make_posting(owned, {}, {}, {}, 0.0F), seen, counters, out)
            .ok());

    std::vector<Result> results(owned.size());
    const auto written_or = out.sorted(results);
    ASSERT_TRUE(written_or.ok());
    ASSERT_EQ(written_or.value(), owned.size());

    for (const Result& result : results) {
        const auto row = static_cast<RowId>(result.id - 1000U);
        const auto vector_or = store.at(row);
        ASSERT_TRUE(vector_or.ok());
        EXPECT_EQ(result.distance, l2_ref(query, vector_or.value()));
    }
    EXPECT_EQ(counters.postings_scanned, 1U);
    EXPECT_EQ(counters.scan_distances, owned.size());
}

TEST(ScanPosting, OverlapRowsAreScoredAndMarkedSeen) {
    const VectorStoreDouble store = make_store(8U, 21U);
    const std::vector<std::uint8_t> query = make_query(22U);
    const std::vector<RowId> owned = {1U};
    const std::vector<RowId> overlap = {4U, 6U};
    const std::vector<CentroidDistance> overlap_distances = {10.0F, 20.0F};

    scan::SeenSet seen;
    seen.reset(static_cast<std::size_t>(store.size()));
    TopKDouble out;
    ASSERT_TRUE(out.reset(3U, 0U).ok());
    Counters counters;

    ASSERT_TRUE(scan::posting(query, store,
                              make_posting(owned, overlap, overlap_distances, {}, 0.0F), seen,
                              counters, out)
                    .ok());

    EXPECT_EQ(out.candidate_count(), 3U);
    EXPECT_EQ(counters.scan_distances, 3U);
    EXPECT_TRUE(seen.contains(1U));
    EXPECT_TRUE(seen.contains(4U));
    EXPECT_TRUE(seen.contains(6U));
    EXPECT_FALSE(seen.contains(0U));
    EXPECT_FALSE(seen.contains(7U));
}

TEST(ScanPosting, DuplicateOverlapRowsAreScoredOnce) {
    const VectorStoreDouble store = make_store(8U, 23U);
    const std::vector<std::uint8_t> query = make_query(24U);
    const std::vector<RowId> overlap = {3U, 3U, 5U, 3U};
    const std::vector<CentroidDistance> overlap_distances = {1.0F, 2.0F, 3.0F, 4.0F};

    scan::SeenSet seen;
    seen.reset(static_cast<std::size_t>(store.size()));
    TopKDouble out;
    ASSERT_TRUE(out.reset(2U, 0U).ok());
    Counters counters;

    ASSERT_TRUE(scan::posting(query, store, make_posting({}, overlap, overlap_distances, {}, 0.0F),
                              seen, counters, out)
                    .ok());

    EXPECT_EQ(counters.scan_distances, 2U);
    EXPECT_EQ(out.candidate_count(), 2U);
}

TEST(ScanPosting, RowInBothOwnedAndOverlapIsScoredOnce) {
    const VectorStoreDouble store = make_store(8U, 25U);
    const std::vector<std::uint8_t> query = make_query(26U);
    const std::vector<RowId> owned = {2U, 4U};
    const std::vector<RowId> overlap = {4U, 6U};
    const std::vector<CentroidDistance> overlap_distances = {1.0F, 2.0F};

    scan::SeenSet seen;
    seen.reset(static_cast<std::size_t>(store.size()));
    TopKDouble out;
    ASSERT_TRUE(out.reset(3U, 0U).ok());
    Counters counters;

    ASSERT_TRUE(scan::posting(query, store,
                              make_posting(owned, overlap, overlap_distances, {}, 0.0F), seen,
                              counters, out)
                    .ok());

    EXPECT_EQ(counters.scan_distances, 3U) << "row 4 is shared and must be scored once";
    EXPECT_EQ(out.candidate_count(), 3U);
    for (const RowId row : {2U, 4U, 6U}) {
        EXPECT_TRUE(seen.contains(row)) << "row " << row;
    }
}

TEST(ScanPosting, RowSharedAcrossPostingsIsScoredOncePerQuery) {
    const VectorStoreDouble store = make_store(8U, 27U);
    const std::vector<std::uint8_t> query = make_query(28U);
    const std::vector<RowId> first_owned = {1U, 2U};
    const std::vector<RowId> second_owned = {2U, 3U};
    const std::vector<RowId> second_overlap = {1U};
    const std::vector<CentroidDistance> second_distances = {5.0F};

    scan::SeenSet seen;
    seen.reset(static_cast<std::size_t>(store.size()));
    TopKDouble out;
    ASSERT_TRUE(out.reset(4U, 0U).ok());
    Counters counters;

    ASSERT_TRUE(scan::posting(query, store, make_posting(first_owned, {}, {}, {}, 0.0F), seen,
                              counters, out)
                    .ok());
    ASSERT_TRUE(
        scan::posting(query, store,
                      make_posting(second_owned, second_overlap, second_distances, {}, 0.0F), seen,
                      counters, out)
            .ok());

    EXPECT_EQ(counters.scan_distances, 3U) << "rows 1, 2, 3 scored once each across two postings";
    EXPECT_EQ(counters.postings_scanned, 2U);
    EXPECT_EQ(out.candidate_count(), 3U);

    scan::SeenSet fresh;
    fresh.reset(static_cast<std::size_t>(store.size()));
    TopKDouble second_query_out;
    ASSERT_TRUE(second_query_out.reset(4U, 0U).ok());
    Counters second_counters;
    ASSERT_TRUE(scan::posting(query, store, make_posting(first_owned, {}, {}, {}, 0.0F), fresh,
                              second_counters, second_query_out)
                    .ok());
    EXPECT_EQ(second_counters.scan_distances, 2U) << "a fresh SeenSet rescores for a new query";
}

TEST(ScanPosting, OwnedRowsAlreadySeenAreNotRescored) {
    const VectorStoreDouble store = make_store(8U, 31U);
    const std::vector<std::uint8_t> query = make_query(32U);
    const std::vector<RowId> owned = {2U, 2U, 7U};

    scan::SeenSet seen;
    seen.reset(static_cast<std::size_t>(store.size()));
    TopKDouble out;
    ASSERT_TRUE(out.reset(2U, 0U).ok());
    Counters counters;

    ASSERT_TRUE(
        scan::posting(query, store, make_posting(owned, {}, {}, {}, 0.0F), seen, counters, out)
            .ok());

    EXPECT_EQ(counters.scan_distances, 2U) << "the repeated row must be scored once";
    EXPECT_EQ(out.candidate_count(), 2U);
}

TEST(ScanPosting, SeenSetClearIsAnIndependentEpoch) {
    scan::SeenSet seen;
    seen.reset(4U);
    EXPECT_FALSE(seen.test_and_set(2U));
    EXPECT_TRUE(seen.test_and_set(2U));
    seen.clear();
    EXPECT_FALSE(seen.contains(2U)) << "clear must start a fresh epoch";
    EXPECT_FALSE(seen.test_and_set(2U));
    EXPECT_FALSE(seen.test_and_set(99U));
    EXPECT_FALSE(seen.contains(99U));
}

TEST(ScanPosting, RequiresASeenSetSizedForTheStore) {
    const VectorStoreDouble store = make_store(8U, 41U);
    const std::vector<std::uint8_t> query = make_query(42U);
    const std::vector<RowId> owned = {0U};

    scan::SeenSet seen;
    seen.reset(2U);
    TopKDouble out;
    ASSERT_TRUE(out.reset(1U, 0U).ok());
    Counters counters;

    EXPECT_EQ(
        scan::posting(query, store, make_posting(owned, {}, {}, {}, 0.0F), seen, counters, out)
            .code(),
        StatusCode::failed_precondition);
}

TEST(ScanPosting, RejectsMalformedPostingsAndQueries) {
    const VectorStoreDouble store = make_store(4U, 51U);
    const std::vector<std::uint8_t> query = make_query(52U);
    scan::SeenSet seen;
    seen.reset(static_cast<std::size_t>(store.size()));
    TopKDouble out;
    ASSERT_TRUE(out.reset(1U, 0U).ok());
    Counters counters;

    const std::vector<RowId> beyond = {9U};
    EXPECT_EQ(
        scan::posting(query, store, make_posting(beyond, {}, {}, {}, 0.0F), seen, counters, out)
            .code(),
        StatusCode::corrupt_data);

    const std::vector<std::uint8_t> short_query(kStride - 1U, std::uint8_t{0});
    const std::vector<RowId> owned = {0U};
    EXPECT_EQ(scan::posting(short_query, store, make_posting(owned, {}, {}, {}, 0.0F), seen,
                            counters, out)
                  .code(),
              StatusCode::invalid_argument);

    const std::vector<RowId> overlap = {1U, 2U};
    const std::vector<CentroidDistance> one_distance = {1.0F};
    EXPECT_EQ(scan::posting(query, store, make_posting(owned, overlap, one_distance, {}, 0.0F),
                            seen, counters, out)
                  .code(),
              StatusCode::invalid_argument);
}

TEST(ScanPosting, RadiusPruningSkipsThePostingWithoutTouchingAnyVector) {
    const VectorStoreDouble store = make_store(16U, 71U);
    std::vector<RowId> owned(16U);
    for (std::size_t i = 0; i < owned.size(); ++i) {
        owned[i] = static_cast<RowId>(i);
    }

    std::vector<std::uint8_t> query(kStride, std::uint8_t{255});
    const std::vector<float> centroid(kStride, 0.0F);

    scan::SeenSet seen;
    seen.reset(static_cast<std::size_t>(store.size()));
    TopKDouble out;
    ASSERT_TRUE(out.reset(4U, 0U).ok());
    Counters counters;

    scan::Options options;
    options.distance_budget = 1000;
    ASSERT_TRUE(scan::posting(query, store, make_posting(owned, {}, {}, centroid, 1.0F), seen,
                              counters, out, options)
                    .ok());

    EXPECT_EQ(counters.scan_distances, 0U) << "pruned posting must score nothing";
    EXPECT_EQ(counters.boundary_misses, 1U);
    EXPECT_EQ(out.candidate_count(), 0U);
}

TEST(ScanPosting, RadiusPruningDoesNotSkipWhenTheBudgetReaches) {
    const VectorStoreDouble store = make_store(4U, 81U);
    const std::vector<RowId> owned = {0U, 1U, 2U, 3U};
    const std::vector<std::uint8_t> query = make_query(82U);
    const std::vector<float> centroid(kStride, 128.0F);

    scan::SeenSet seen;
    seen.reset(static_cast<std::size_t>(store.size()));
    TopKDouble out;
    ASSERT_TRUE(out.reset(4U, 0U).ok());
    Counters counters;

    scan::Options options;
    options.distance_budget = std::numeric_limits<ScanDistance>::max();
    ASSERT_TRUE(scan::posting(query, store, make_posting(owned, {}, {}, centroid, 10.0F), seen,
                              counters, out, options)
                    .ok());

    EXPECT_EQ(counters.scan_distances, owned.size());
    EXPECT_EQ(counters.boundary_misses, 0U);
    EXPECT_EQ(counters.boundary_checks, 1U);
}

TEST(ScanPosting, OverlapRowOutsideOwnedRadiusIsNotPruned) {
    VectorStoreDouble store(1U, 32U);
    const std::vector<std::uint8_t> owned_vector = {1U};
    const std::vector<std::uint8_t> overlap_vector = {10U};
    store.add_row(owned_vector, 100U);
    store.add_row(overlap_vector, 101U);

    std::vector<std::uint8_t> query(32U, 0U);
    query[0] = 10U;
    const std::vector<RowId> owned = {0U};
    const std::vector<RowId> overlap = {1U};
    const std::vector<CentroidDistance> overlap_distances = {100.0F};
    const std::vector<float> centroid = {0.0F};

    scan::SeenSet seen;
    seen.reset(static_cast<std::size_t>(store.size()));
    TopKDouble out;
    ASSERT_TRUE(out.reset(1U, 0U).ok());
    Counters counters;
    scan::Options options;
    options.distance_budget = 4;

    ASSERT_TRUE(scan::posting(query, store,
                              make_posting(owned, overlap, overlap_distances, centroid, 1.0F), seen,
                              counters, out, options)
                    .ok());
    std::vector<Result> results(1U);
    const auto written_or = out.sorted(results);
    ASSERT_TRUE(written_or.ok());
    ASSERT_EQ(written_or.value(), 1U);
    EXPECT_EQ(results[0].id, 101U);
    EXPECT_EQ(results[0].distance, 0);
    EXPECT_FALSE(seen.contains(0U));
    EXPECT_TRUE(seen.contains(1U));
}

TEST(ScanPosting, ShortCentroidSpanIsRejected) {
    VectorStoreDouble store(2U, 32U);
    const std::vector<std::uint8_t> row = {1U, 2U};
    store.add_row(row, 100U);
    const std::vector<std::uint8_t> query(32U, 0U);
    const std::vector<RowId> owned = {0U};
    const std::vector<float> centroid = {0.0F};

    scan::SeenSet seen;
    seen.reset(static_cast<std::size_t>(store.size()));
    TopKDouble out;
    ASSERT_TRUE(out.reset(1U, 0U).ok());
    Counters counters;

    EXPECT_EQ(scan::posting(query, store, make_posting(owned, {}, {}, centroid, 0.0F), seen,
                            counters, out)
                  .code(),
              StatusCode::invalid_argument);
}

TEST(ScanPosting, OutputIsIdenticalAtOneTwoFourAndSixteenThreads) {
    constexpr std::size_t kRows = 256U;
    constexpr std::size_t kQueries = 64U;
    const VectorStoreDouble store = make_store(kRows, 91U);

    std::vector<std::vector<std::uint8_t>> queries;
    queries.reserve(kQueries);
    for (std::size_t q = 0; q < kQueries; ++q) {
        queries.push_back(make_query(static_cast<std::uint32_t>(200U + q)));
    }
    std::vector<RowId> owned(kRows);
    for (std::size_t i = 0; i < kRows; ++i) {
        owned[i] = static_cast<RowId>(i);
    }

    const auto run = [&](std::size_t thread_count) {
        std::vector<std::vector<Result>> results(kQueries);
        std::atomic<std::size_t> next{0};

        const auto worker = [&]() {
            for (;;) {
                const std::size_t q = next.fetch_add(1U, std::memory_order_relaxed);
                if (q >= kQueries) {
                    return;
                }
                scan::SeenSet seen;
                seen.reset(kRows);
                TopKDouble out;
                ASSERT_TRUE(out.reset(10U, 0U).ok());
                Counters counters;
                ASSERT_TRUE(scan::posting(queries[q], store, make_posting(owned, {}, {}, {}, 0.0F),
                                          seen, counters, out)
                                .ok());
                std::vector<Result> top(10U);
                const auto written_or = out.sorted(top);
                ASSERT_TRUE(written_or.ok());
                top.resize(written_or.value());
                results[q] = std::move(top);
            }
        };

        if (thread_count == 1U) {
            worker();
        } else {
            std::vector<std::thread> threads;
            threads.reserve(thread_count);
            for (std::size_t t = 0; t < thread_count; ++t) {
                threads.emplace_back(worker);
            }
            for (std::thread& thread : threads) {
                thread.join();
            }
        }
        return results;
    };

    const auto baseline = run(1U);
    for (const std::size_t thread_count : {2U, 4U, 16U}) {
        const auto observed = run(thread_count);
        EXPECT_EQ(observed, baseline) << "results differ at " << thread_count << " threads";
    }
}

} // namespace
} // namespace vdb
