#include "assign.hpp"
#include "hierarchy_build.hpp"
#include "internals/meta_store.hpp"
#include "internals/vector_store.h"
#include "minibatch_kmeans.hpp"
#include "segment_builder.hpp"
#include "segment_store.hpp"
#include "static_clustering_test_support.hpp"
#include "vdb/distance.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace vdb::clustering {
namespace {

using test_support::TestPool;
using test_support::TestVectors;

struct AlignedBytes {
    std::unique_ptr<std::byte[]> raw;
    std::span<std::uint8_t> view;

    explicit AlignedBytes(std::size_t bytes) {
        std::size_t space = bytes + block_alignment;
        raw = std::make_unique<std::byte[]>(space);
        void* ptr = raw.get();
        void* aligned = std::align(block_alignment, bytes, ptr, space);
        if (aligned == nullptr) {
            throw std::bad_alloc();
        }
        view = std::span<std::uint8_t>(static_cast<std::uint8_t*>(aligned), bytes);
        std::fill(view.begin(), view.end(), std::uint8_t{0});
    }
};

std::vector<float> compute_radii(const VectorStore& vectors, const KMeansResult& fitting,
                                 const AssignmentResult& assigned) {
    const std::size_t k = assigned.posting_count;
    const std::uint32_t dim = fitting.dimension;
    const std::uint32_t stride = fitting.stride;
    std::vector<float> radii(k, 0.0F);
    for (std::size_t p = 0; p < k; ++p) {
        double max_sq = 0.0;
        const auto begin = static_cast<std::size_t>(assigned.owned_offsets[p]);
        const auto end = static_cast<std::size_t>(assigned.owned_offsets[p + 1U]);
        for (std::size_t i = begin; i < end; ++i) {
            const auto row_or = vectors.at(assigned.owned_entries[i]);
            if (!row_or.ok()) {
                return {};
            }
            const auto row = row_or.value();
            double sq = 0.0;
            for (std::uint32_t d = 0; d < dim; ++d) {
                const double diff = static_cast<double>(row[d]) -
                                    static_cast<double>(fitting.centroids[p * stride + d]);
                sq += diff * diff;
            }
            max_sq = std::max(max_sq, sq);
        }
        radii[p] = static_cast<float>(std::sqrt(max_sq));
    }
    return radii;
}

TEST(StaticPipelineTest, Part1AndPart2ProduceValidSegmentIOPostingsWithRealVectorStore) {
    // 4 well-separated clusters across 5,000 rows (spans two 4,096-row chunks) so every
    // posting is nonempty and segment_io::validate_postings() checks the full contract.
    for (const std::uint32_t dim : {7u, 33u, 128u}) {
        SCOPED_TRACE(dim);
        constexpr std::uint32_t kRows = 5000;
        constexpr std::uint32_t kCentroids = 4;
        const std::uint32_t stride = internals::pad_dimension(dim);
        AlignedBytes raw_vecs(static_cast<std::size_t>(kRows) * stride);
        std::vector<VecId> ext_ids(kRows);
        for (std::uint32_t r = 0; r < kRows; ++r) {
            ext_ids[r] = 100000ULL + r;
            const std::uint8_t cluster = static_cast<std::uint8_t>(r % kCentroids);
            for (std::uint32_t d = 0; d < dim; ++d) {
                const std::uint32_t base = static_cast<std::uint32_t>(cluster) * 60U;
                const std::uint32_t jitter = (r / kCentroids + d) % 7U;
                raw_vecs.view[static_cast<std::size_t>(r) * stride + d] =
                    static_cast<std::uint8_t>(base + jitter);
            }
        }

        auto store_or = internals::VectorStore::from_aligned_span(
            raw_vecs.view, internals::VecStoreShape{kRows, dim}, 64U, ext_ids);
        ASSERT_TRUE(store_or.ok()) << store_or.status().message();
        const auto& vectors = store_or.value();

        KMeansOptions fit_opts;
        fit_opts.centroid_count = kCentroids;
        fit_opts.batch_size = 1024;
        fit_opts.max_iterations = 6;
        fit_opts.seed = 42;

        AssignOptions assign_opts;
        assign_opts.branching_factor = 2;
        assign_opts.probes = 2;
        assign_opts.seed = 99;

        TestPool fg(1), bg_1(1), bg_8(8, /*reverse=*/true);
        ExecutionContext exec_1{fg, bg_1};
        ExecutionContext exec_8{fg, bg_8};

        BuildCounters c1, c8;
        auto fit_1 = fit_minibatch_kmeans(vectors, fit_opts, exec_1, c1.fit);
        ASSERT_TRUE(fit_1.ok()) << fit_1.status().message();
        auto fit_8 = fit_minibatch_kmeans(vectors, fit_opts, exec_8, c8.fit);
        ASSERT_TRUE(fit_8.ok()) << fit_8.status().message();

        ASSERT_EQ(fit_1.value().centroids.size(), fit_8.value().centroids.size());
        for (std::size_t i = 0; i < fit_1.value().centroids.size(); ++i) {
            EXPECT_EQ(std::bit_cast<std::uint32_t>(fit_1.value().centroids[i]),
                      std::bit_cast<std::uint32_t>(fit_8.value().centroids[i]));
        }
        EXPECT_EQ(fit_1.value().cluster_counts, fit_8.value().cluster_counts);

        auto assign_1 = assign_vectors(vectors, fit_1.value(), assign_opts, exec_1, c1.assign);
        ASSERT_TRUE(assign_1.ok()) << assign_1.status().message();
        auto assign_8 = assign_vectors(vectors, fit_8.value(), assign_opts, exec_8, c8.assign);
        ASSERT_TRUE(assign_8.ok()) << assign_8.status().message();

        EXPECT_EQ(assign_1.value().owners, assign_8.value().owners);
        EXPECT_EQ(assign_1.value().nearest, assign_8.value().nearest);
        EXPECT_EQ(assign_1.value().owned_offsets, assign_8.value().owned_offsets);
        EXPECT_EQ(assign_1.value().owned_entries, assign_8.value().owned_entries);
        EXPECT_EQ(assign_1.value().overlap_offsets, assign_8.value().overlap_offsets);
        EXPECT_EQ(assign_1.value().overlap_rows, assign_8.value().overlap_rows);
        EXPECT_EQ(c1.assign.centroid_distances, c8.assign.centroid_distances);
        EXPECT_EQ(c1.assign.boundary_checks, c8.assign.boundary_checks);
        EXPECT_EQ(c1.assign.boundary_misses, c8.assign.boundary_misses);
        EXPECT_EQ(c1.assign.retained_candidates_exhausted, c8.assign.retained_candidates_exhausted);
        EXPECT_EQ(fg.calls, 0U);

        // Build segment_io::PostingDataView and verify validate_postings() passes.
        auto radii = compute_radii(vectors, fit_8.value(), assign_8.value());
        ASSERT_EQ(radii.size(), kCentroids);
        const segment_io::PostingDataView view{
            .vectors = VectorBlock{raw_vecs.view, kRows, dim, stride},
            .ids = ext_ids,
            .owned = assign_8.value().owned_csr(),
            .overlap_rows = assign_8.value().overlap_rows_csr(),
            .overlap_distances = assign_8.value().overlap_distances,
            .centroids = CentroidBlock{fit_8.value().centroids, kCentroids, dim, stride},
            .radii = radii,
            .rows_clustered = false,
        };
        const Status valid = segment_io::validate_postings(view);
        EXPECT_TRUE(valid.ok()) << valid.message();
    }
}

class RowMetadata final : public MetadataStore {
  public:
    explicit RowMetadata(std::size_t rows) : values_(rows) {
        std::iota(values_.begin(), values_.end(), RowId{0});
    }

    MetadataEncoding encoding() const noexcept override { return MetadataEncoding::dense; }

    StatusOr<Blob> at(RowId row) const override {
        if (row >= values_.size() || row == failed_row) {
            return Status{StatusCode::not_found, "test metadata row unavailable"};
        }
        if (row % 7 == 0) {
            return Blob{};
        }
        return std::as_bytes(std::span(values_).subspan(row, 1));
    }

    RowId failed_row = invalid_posting;

  private:
    std::vector<RowId> values_;
};

class StaticSegmentBuilderTest : public ::testing::Test {
  protected:
    void SetUp() override {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto directory =
            std::filesystem::temp_directory_path() / ("vdb-static-build-" + std::to_string(now));
        ASSERT_TRUE(std::filesystem::create_directory(directory));
        options.directory = directory;
        options.id = 42;
        options.level = 1;
        options.config.dimension = 1;
        options.config.seal_threshold = 600;
        options.config.durability = Durability::explicit_flush;
        options.config.backpressure = Backpressure::block_inserts;
        options.config.branching_factor = 2;
    }

    void TearDown() override {
        if (!options.directory.empty()) {
            std::error_code error;
            std::filesystem::remove_all(options.directory, error);
            EXPECT_FALSE(error) << error.message();
        }
    }

    StaticSegmentBuilder builder;
    SegmentBuildOptions options;
    TestPool foreground{1};
    TestPool background{4, true};
    ExecutionContext execution{foreground, background};
    BuildCounters counters;
};

TEST_F(StaticSegmentBuilderTest, StagedSegmentKeepsPackedRowsMetadataAndDistancesAligned) {
    constexpr std::size_t rows = 1200;
    constexpr std::array<std::uint8_t, 4> centers{10, 70, 140, 220};
    TestVectors vectors(rows, options.config.dimension);
    RowMetadata metadata(rows);
    for (std::size_t row = 0; row < rows; ++row) {
        vectors.data[row * vectors.stride()] =
            row % 100 == 0 ? std::uint8_t{40} : centers[row % centers.size()];
    }
    SegmentBuilder& entry_point = builder;
    const auto built = entry_point.build(vectors, metadata, options, execution, counters);
    ASSERT_TRUE(built.ok()) << built.status().message();
    EXPECT_EQ(built.value()->id(), options.id);
    const auto read = built.value()->read();
    ASSERT_TRUE(read.ok()) << read.status().message();
    const auto& segment = *read.value();
    const auto hierarchy = segment.hierarchy();
    ASSERT_EQ(hierarchy.levels.size(), 3U);
    EXPECT_EQ(hierarchy.levels.front().centroids.rows, 4U);
    EXPECT_EQ(hierarchy.levels.back().centroids.rows, 1U);

    RowId expected_row = 0;
    std::size_t replicas = 0;
    bool reordered = false;
    std::vector<bool> seen_ids(rows);
    for (PostingId p = 0; p < segment.posting_count(); ++p) {
        const auto posting = segment.posting(p);
        ASSERT_TRUE(posting.ok()) << posting.status().message();
        const auto& view = posting.value();
        float radius = 0;
        for (const auto row : view.owned) {
            EXPECT_EQ(row, expected_row++);
            const auto id = segment.vectors().id(row);
            const auto values = segment.vectors().at(row);
            const auto blob = segment.metadata().at(row);
            ASSERT_TRUE(id.ok() && values.ok() && blob.ok());
            ASSERT_LT(id.value(), rows);
            EXPECT_FALSE(seen_ids[id.value()]);
            seen_ids[id.value()] = true;
            reordered = reordered || id.value() != row;
            const auto source = static_cast<RowId>(id.value());
            EXPECT_TRUE(std::ranges::equal(values.value(), vectors.at(source).value()));
            EXPECT_TRUE(std::ranges::equal(blob.value(), metadata.at(source).value()));
            const auto difference = static_cast<float>(values.value()[0]) - view.centroid[0];
            radius = std::max(radius, std::abs(difference));
        }
        EXPECT_FLOAT_EQ(view.radius, radius);
        ASSERT_EQ(view.overlap_rows.size(), view.overlap_distances.size());
        replicas += view.overlap_rows.size();
        EXPECT_TRUE(std::ranges::is_sorted(view.overlap_rows));
        for (std::size_t i = 0; i < view.overlap_rows.size(); ++i) {
            const auto values = segment.vectors().at(view.overlap_rows[i]);
            ASSERT_TRUE(values.ok());
            const auto difference = static_cast<float>(values.value()[0]) - view.centroid[0];
            EXPECT_FLOAT_EQ(view.overlap_distances[i], difference * difference);
        }
    }
    EXPECT_EQ(expected_row, rows);
    EXPECT_TRUE(reordered);
    EXPECT_GT(replicas, 0U);
    EXPECT_GT(counters.fit.centroid_distances, 0U);
    EXPECT_GT(counters.assign.centroid_distances, 0U);
    EXPECT_GT(counters.hierarchy.centroid_distances, 0U);
    EXPECT_EQ(foreground.calls, 0U);

    constexpr std::size_t beam = 4;
    const auto scratch_bytes = routing::scratch_bytes(hierarchy, beam);
    ASSERT_TRUE(scratch_bytes.ok());
    std::vector<std::byte> raw(scratch_bytes.value() + block_alignment);
    auto size = raw.size();
    void* pointer = raw.data();
    ASSERT_NE(std::align(block_alignment, scratch_bytes.value(), pointer, size), nullptr);
    const std::span scratch(static_cast<std::byte*>(pointer), scratch_bytes.value());
    std::array<routing::Candidate, beam> found;
    Counters route_counters;
    const auto result =
        routing::descend(hierarchy, vectors.at(0).value(), beam, found, scratch, route_counters);
    ASSERT_TRUE(result.ok()) << result.status().message();
    EXPECT_EQ(result.value(), beam);
}

TEST_F(StaticSegmentBuilderTest, IdenticalInputsCompactEmptyPostingsToOneLeaf) {
    TestVectors vectors(900, options.config.dimension);
    RowMetadata metadata(900);
    options.config.seed = std::uint64_t{1} << 40U;
    const auto built = builder.build(vectors, metadata, options, execution, counters);
    ASSERT_TRUE(built.ok()) << built.status().message();
    const auto read = built.value()->read();
    ASSERT_TRUE(read.ok());
    ASSERT_EQ(read.value()->posting_count(), 1U);
    const auto posting = read.value()->posting(0);
    ASSERT_TRUE(posting.ok());
    EXPECT_EQ(posting.value().owned.size(), vectors.size());
    EXPECT_TRUE(posting.value().overlap_rows.empty());
    EXPECT_EQ(posting.value().radius, 0.0F);
    EXPECT_EQ(read.value()->hierarchy().levels.size(), 1U);
    EXPECT_EQ(counters.hierarchy.centroid_distances, 0U);
}

TEST_F(StaticSegmentBuilderTest, MetadataReadFailureLeavesStagingEmpty) {
    TestVectors vectors(3, options.config.dimension);
    RowMetadata metadata(3);
    metadata.failed_row = 1;
    const auto built = builder.build(vectors, metadata, options, execution, counters);
    EXPECT_EQ(built.status().code(), StatusCode::not_found);
    EXPECT_TRUE(std::filesystem::is_empty(options.directory));
}

TEST_F(StaticSegmentBuilderTest, LevelZeroPreservesInsertionOrderAndSparseMetadata) {
    constexpr RowId rows = 600;
    options.level = 0;
    options.config.seed = 4;
    TestVectors vectors(rows, options.config.dimension);
    for (RowId row = 0; row < rows; ++row) {
        vectors.data[static_cast<std::size_t>(row) * vectors.stride()] =
            row % 2 == 0 ? std::uint8_t{10} : std::uint8_t{140};
    }
    constexpr std::array first{std::byte{0}, std::byte{0x15}};
    constexpr std::array second{std::byte{0x26}};
    std::vector<Blob> blobs(rows);
    blobs[11] = first;
    blobs[418] = second;
    const auto metadata = MetaStore::create(rows, blobs, options.config.metadata_size_cap);
    ASSERT_TRUE(metadata.ok()) << metadata.status().message();
    const auto built = builder.build(vectors, metadata.value(), options, execution, counters);
    ASSERT_TRUE(built.ok()) << built.status().message();
    const auto read = built.value()->read();
    ASSERT_TRUE(read.ok()) << read.status().message();
    const auto& segment = *read.value();
    ASSERT_EQ(segment.posting_count(), 2U);
    EXPECT_EQ(segment.metadata().encoding(), MetadataEncoding::sparse);
    for (RowId row = 0; row < rows; ++row) {
        SCOPED_TRACE(row);
        const auto id = segment.vectors().id(row);
        const auto values = segment.vectors().at(row);
        const auto blob = segment.metadata().at(row);
        ASSERT_TRUE(id.ok() && values.ok() && blob.ok());
        EXPECT_EQ(id.value(), row);
        EXPECT_TRUE(std::ranges::equal(values.value(), vectors.at(row).value()));
        EXPECT_TRUE(std::ranges::equal(blob.value(), blobs[row]));
    }
    for (PostingId p = 0; p < segment.posting_count(); ++p) {
        const auto posting = segment.posting(p);
        ASSERT_TRUE(posting.ok());
        const auto owned = posting.value().owned;
        ASSERT_EQ(owned.size(), rows / 2);
        EXPECT_EQ(owned.back() - owned.front(), rows - 2);
    }
}

TEST_F(StaticSegmentBuilderTest, WritesIdenticalFilesAcrossWorkerCounts) {
    constexpr std::size_t rows = 4301;
    options.config.dimension = 33;
    options.config.branching_factor = 4;
    TestVectors vectors(rows, options.config.dimension);
    RowMetadata metadata(rows);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t d = 0; d < vectors.dimension(); ++d) {
            vectors.data[row * vectors.stride() + d] =
                static_cast<std::uint8_t>((row * 29 + d * 7) % 251);
        }
    }
    auto serial_options = options;
    serial_options.directory /= "serial";
    auto parallel_options = options;
    parallel_options.directory /= "parallel";
    ASSERT_TRUE(std::filesystem::create_directory(serial_options.directory));
    ASSERT_TRUE(std::filesystem::create_directory(parallel_options.directory));

    TestPool serial_pool{1};
    ExecutionContext serial_execution{foreground, serial_pool};
    BuildCounters serial_counters;
    const auto serial =
        builder.build(vectors, metadata, serial_options, serial_execution, serial_counters);
    ASSERT_TRUE(serial.ok()) << serial.status().message();
    const auto parallel = builder.build(vectors, metadata, parallel_options, execution, counters);
    ASSERT_TRUE(parallel.ok()) << parallel.status().message();

    EXPECT_EQ(serial_counters.fit.centroid_distances, counters.fit.centroid_distances);
    EXPECT_EQ(serial_counters.assign.centroid_distances, counters.assign.centroid_distances);
    EXPECT_EQ(serial_counters.assign.boundary_checks, counters.assign.boundary_checks);
    EXPECT_EQ(serial_counters.assign.boundary_misses, counters.assign.boundary_misses);
    EXPECT_EQ(serial_counters.hierarchy.centroid_distances, counters.hierarchy.centroid_distances);
    EXPECT_GT(counters.hierarchy.centroid_distances, 0U);

    std::ptrdiff_t files = 0;
    for (const auto& entry : std::filesystem::directory_iterator(serial_options.directory)) {
        const auto name = entry.path().filename();
        SCOPED_TRACE(name.string());
        const auto expected = MappedFile::open_readonly(entry.path());
        ASSERT_TRUE(expected.ok()) << expected.status().message();
        const auto actual = MappedFile::open_readonly(parallel_options.directory / name);
        ASSERT_TRUE(actual.ok()) << actual.status().message();
        EXPECT_TRUE(std::ranges::equal(expected.value()->bytes(), actual.value()->bytes()));
        ++files;
    }
    EXPECT_EQ(files, 10);
    EXPECT_EQ(files, std::distance(std::filesystem::directory_iterator(parallel_options.directory),
                                   std::filesystem::directory_iterator{}));
}

TEST_F(StaticSegmentBuilderTest, RadiusRoundsUpToCoverTheFarthestOwnedRow) {
    options.config.dimension = 33;
    options.config.metadata_size_cap = 0;
    TestVectors vectors(2, options.config.dimension);
    vectors.data[vectors.stride()] = 2;
    vectors.data[vectors.stride() + 32] = 2;
    const auto metadata = MetaStore::create(vectors.size(), {}, options.config.metadata_size_cap);
    ASSERT_TRUE(metadata.ok());
    const auto built = builder.build(vectors, metadata.value(), options, execution, counters);
    ASSERT_TRUE(built.ok()) << built.status().message();
    EXPECT_FALSE(std::filesystem::exists(options.directory / "metadata.bin"));

    const auto read = built.value()->read();
    ASSERT_TRUE(read.ok()) << read.status().message();
    EXPECT_EQ(read.value()->metadata().encoding(), MetadataEncoding::none);
    ASSERT_EQ(read.value()->posting_count(), 1U);
    const auto posting = read.value()->posting(0);
    ASSERT_TRUE(posting.ok());
    EXPECT_EQ(posting.value().centroid[0], 1.0F);
    EXPECT_EQ(posting.value().centroid[32], 1.0F);
    const double exact = std::sqrt(2.0);
    const float radius = posting.value().radius;
    EXPECT_GE(static_cast<double>(radius), exact);
    EXPECT_LT(static_cast<double>(std::nextafter(radius, 0.0F)), exact);
}

TEST_F(StaticSegmentBuilderTest, DuplicateIdsLeaveStagingReusable) {
    constexpr RowId rows = 3;
    constexpr VecId high_id = std::uint64_t{1} << 40U;
    std::array<VecId, rows> ids{high_id, 8, high_id};
    AlignedBytes bytes(static_cast<std::size_t>(rows) * dimension_multiple);
    const auto vectors = internals::VectorStore::from_aligned_span(
        bytes.view, {rows, options.config.dimension}, 0, ids);
    ASSERT_TRUE(vectors.ok()) << vectors.status().message();
    const auto metadata = MetaStore::create(rows, {}, options.config.metadata_size_cap);
    ASSERT_TRUE(metadata.ok());

    const auto rejected =
        builder.build(vectors.value(), metadata.value(), options, execution, counters);
    EXPECT_EQ(rejected.status().code(), StatusCode::invalid_argument);
    EXPECT_TRUE(std::filesystem::is_empty(options.directory));

    ids.back() = high_id + 1;
    BuildCounters retry_counters;
    const auto retried =
        builder.build(vectors.value(), metadata.value(), options, execution, retry_counters);
    ASSERT_TRUE(retried.ok()) << retried.status().message();
    const auto read = retried.value()->read();
    ASSERT_TRUE(read.ok()) << read.status().message();
    for (RowId row = 0; row < rows; ++row) {
        const auto id = read.value()->vectors().id(row);
        ASSERT_TRUE(id.ok());
        EXPECT_EQ(id.value(), ids[row]);
    }
}

TEST_F(StaticSegmentBuilderTest, RejectsEmptyInputAndDimensionMismatchBeforeScheduling) {
    const TestVectors empty(0, options.config.dimension);
    const RowMetadata empty_metadata(0);
    const auto empty_build = builder.build(empty, empty_metadata, options, execution, counters);
    EXPECT_EQ(empty_build.status().code(), StatusCode::invalid_argument);

    const TestVectors mismatched(2, 33);
    const RowMetadata metadata(2);
    const auto mismatched_build = builder.build(mismatched, metadata, options, execution, counters);
    EXPECT_EQ(mismatched_build.status().code(), StatusCode::invalid_argument);
    EXPECT_EQ(background.calls, 0U);
    EXPECT_TRUE(std::filesystem::is_empty(options.directory));
}

TEST_F(StaticSegmentBuilderTest, RejectsShortRowsAndNonzeroPaddingBeforeWriting) {
    TestVectors vectors(2, options.config.dimension);
    const RowMetadata metadata(2);
    vectors.short_rows = true;
    const auto short_rows = builder.build(vectors, metadata, options, execution, counters);
    EXPECT_EQ(short_rows.status().code(), StatusCode::invalid_argument);
    EXPECT_TRUE(std::filesystem::is_empty(options.directory));

    vectors.short_rows = false;
    vectors.data.back() = 1;
    const auto bad_padding = builder.build(vectors, metadata, options, execution, counters);
    EXPECT_EQ(bad_padding.status().code(), StatusCode::invalid_argument);
    EXPECT_TRUE(std::filesystem::is_empty(options.directory));
}

TEST_F(StaticSegmentBuilderTest, RejectsMetadataOverTheCapBeforeCreatingFiles) {
    const TestVectors vectors(3, options.config.dimension);
    const RowMetadata metadata(3);
    options.config.metadata_size_cap = sizeof(RowId) - 1;
    const auto built = builder.build(vectors, metadata, options, execution, counters);
    EXPECT_EQ(built.status().code(), StatusCode::invalid_argument);
    EXPECT_TRUE(std::filesystem::is_empty(options.directory));
}

TEST_F(StaticSegmentBuilderTest, WriteCollisionPreservesExistingFileAndAllowsRetry) {
    const TestVectors vectors(3, options.config.dimension);
    const RowMetadata metadata(3);
    const auto conflict = options.directory / "postings.owned";
    constexpr std::array contents{std::byte{0x12}, std::byte{0x34}, std::byte{0x56}};
    const auto file = WritableFile::create_new(conflict);
    ASSERT_TRUE(file.ok()) << file.status().message();
    ASSERT_TRUE(file.value()->append(contents).ok());
    ASSERT_TRUE(file.value()->close().ok());

    const auto collided = builder.build(vectors, metadata, options, execution, counters);
    EXPECT_EQ(collided.status().code(), StatusCode::io_error);
    EXPECT_TRUE(std::filesystem::exists(options.directory / "base.ids"));
    EXPECT_FALSE(std::filesystem::exists(options.directory / "manifest.json"));
    const auto preserved = MappedFile::open_readonly(conflict);
    ASSERT_TRUE(preserved.ok()) << preserved.status().message();
    EXPECT_TRUE(std::ranges::equal(preserved.value()->bytes(), contents));

    auto fresh = options;
    fresh.directory /= "retry";
    ASSERT_TRUE(std::filesystem::create_directory(fresh.directory));
    BuildCounters fresh_counters;
    const auto retried = builder.build(vectors, metadata, fresh, execution, fresh_counters);
    ASSERT_TRUE(retried.ok()) << retried.status().message();
    EXPECT_TRUE(std::filesystem::exists(fresh.directory / "manifest.json"));
}

TEST_F(StaticSegmentBuilderTest, ReadGuardKeepsDataAliveAfterReleasingInputsAndSegment) {
    std::unique_ptr<SegmentRead> pinned;
    {
        TestVectors vectors(2, options.config.dimension);
        vectors.data[vectors.stride()] = 42;
        const RowMetadata metadata(2);
        const auto built = builder.build(vectors, metadata, options, execution, counters);
        ASSERT_TRUE(built.ok()) << built.status().message();
        auto read = built.value()->read();
        ASSERT_TRUE(read.ok()) << read.status().message();
        pinned = std::move(read).value();
    }

    const auto values = pinned->vectors().at(1);
    const auto metadata = pinned->metadata().at(1);
    ASSERT_TRUE(values.ok() && metadata.ok());
    EXPECT_EQ(values.value().front(), 42U);
    constexpr std::array<RowId, 1> row{1};
    EXPECT_TRUE(std::ranges::equal(metadata.value(), std::as_bytes(std::span(row))));
    const auto posting = pinned->posting(0);
    ASSERT_TRUE(posting.ok());
    EXPECT_EQ(posting.value().centroid.front(), 21.0F);
    EXPECT_EQ(posting.value().owned.size(), 2U);
    ASSERT_EQ(pinned->hierarchy().levels.size(), 1U);
    EXPECT_EQ(pinned->hierarchy().levels.front().centroids.data.data(),
              posting.value().centroid.data());
}

TEST_F(StaticSegmentBuilderTest, LargeMergePreservesEveryRowAndRoutesAcrossTheHierarchy) {
    constexpr RowId rows = 36001;
    options.level = 3;
    options.config.dimension = 33;
    options.config.branching_factor = 8;
    TestVectors vectors(rows, options.config.dimension);
    const RowMetadata metadata(rows);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t d = 0; d < vectors.dimension(); ++d) {
            vectors.data[row * vectors.stride() + d] =
                static_cast<std::uint8_t>((row * 29 + (row / 251) * d * 13 + d * 7) % 251);
        }
    }
    const auto built = builder.build(vectors, metadata, options, execution, counters);
    ASSERT_TRUE(built.ok()) << built.status().message();
    const auto read = built.value()->read();
    ASSERT_TRUE(read.ok()) << read.status().message();
    const auto& segment = *read.value();
    EXPECT_EQ(segment.vectors().size(), rows);

    const auto hierarchy = segment.hierarchy();
    ASSERT_GE(hierarchy.levels.size(), 3U);
    const auto leaves = hierarchy.levels.front().centroids;
    EXPECT_EQ(leaves.rows, segment.posting_count());
    EXPECT_EQ(hierarchy.levels.back().centroids.rows, 1U);
    RowId packed_row = 0;
    std::vector<bool> seen(rows);
    for (PostingId p = 0; p < segment.posting_count(); ++p) {
        const auto posting = segment.posting(p);
        ASSERT_TRUE(posting.ok());
        ASSERT_FALSE(posting.value().owned.empty());
        for (const auto row : posting.value().owned) {
            ASSERT_EQ(row, packed_row++);
            const auto id = segment.vectors().id(row);
            const auto stored = segment.vectors().at(row);
            const auto blob = segment.metadata().at(row);
            ASSERT_TRUE(id.ok() && stored.ok() && blob.ok());
            ASSERT_LT(id.value(), rows);
            ASSERT_FALSE(seen[id.value()]);
            seen[id.value()] = true;
            const auto source = static_cast<RowId>(id.value());
            EXPECT_TRUE(std::ranges::equal(stored.value(), vectors.at(source).value()));
            EXPECT_TRUE(std::ranges::equal(blob.value(), metadata.at(source).value()));
        }
    }
    EXPECT_EQ(packed_row, rows);

    const auto scratch_size = routing::scratch_bytes(hierarchy, leaves.rows);
    ASSERT_TRUE(scratch_size.ok()) << scratch_size.status().message();
    AlignedBytes scratch(scratch_size.value());
    std::vector<routing::Candidate> found(leaves.rows);
    std::vector<CentroidDistance> flat_distances(leaves.rows);
    constexpr std::array<RowId, 3> queries{0, rows / 2, rows - 1};
    for (const auto row : queries) {
        SCOPED_TRACE(row);
        const auto query = vectors.at(row).value();
        Counters distance_counters;
        ASSERT_TRUE(
            distance::l2_one_to_many(query, leaves, flat_distances, distance_counters).ok());
        const auto result =
            routing::descend(hierarchy, query, leaves.rows, found,
                             std::as_writable_bytes(scratch.view), distance_counters);
        ASSERT_TRUE(result.ok()) << result.status().message();
        ASSERT_EQ(result.value(), leaves.rows);
        std::vector<PostingId> expected(leaves.rows);
        std::iota(expected.begin(), expected.end(), PostingId{0});
        std::ranges::sort(expected, [&](PostingId a, PostingId b) {
            return std::pair{flat_distances[a], a} < std::pair{flat_distances[b], b};
        });
        for (std::size_t i = 0; i < expected.size(); ++i) {
            EXPECT_EQ(found[i].posting, expected[i]);
            EXPECT_FLOAT_EQ(found[i].distance, flat_distances[expected[i]]);
        }
    }
}

TEST_F(StaticSegmentBuilderTest, CapacityPenaltyKeepsPostingSizesBalanced) {
    constexpr std::size_t rows = 12000;
    options.config.dimension = 32;
    options.config.branching_factor = 16;
    TestVectors vectors(rows, options.config.dimension);
    // Skewed density: values bunch near zero, so an unpenalized fit gives uneven postings.
    std::mt19937 random(7);
    for (auto& value : vectors.data) {
        const auto draw = random() % 256U;
        value = static_cast<std::uint8_t>(draw * draw / 255U);
    }
    const RowMetadata metadata(rows);
    const auto built = builder.build(vectors, metadata, options, execution, counters);
    ASSERT_TRUE(built.ok()) << built.status().message();
    const auto read = built.value()->read();
    ASSERT_TRUE(read.ok());
    std::size_t largest = 0;
    double squares = 0;
    const auto postings = read.value()->posting_count();
    for (PostingId p = 0; p < postings; ++p) {
        const auto size = read.value()->posting(p).value().owned.size();
        largest = std::max(largest, size);
        squares += static_cast<double>(size) * static_cast<double>(size);
    }
    const auto mean = static_cast<double>(rows) / static_cast<double>(postings);
    const auto variation = std::sqrt(squares / static_cast<double>(postings) - mean * mean) / mean;
    EXPECT_GT(counters.assign.boundary_misses, 0U); // The penalty moved some owners.
    EXPECT_LE(largest, Baseline::split_threshold);
    EXPECT_LT(variation, 0.25);
    RecordProperty("largest", std::to_string(largest));
    RecordProperty("variation", std::to_string(variation));
}

TEST(StaticPipelineTest, RoutingOverlapUsesSecondNearestParentWithSquaredTolerance) {
    constexpr std::array positions{0.0F, 0.0F, 0.0F, 0.0F, 4.9F, 5.1F, 10.0F, 10.0F, 10.0F, 10.0F};
    std::vector<float> values(positions.size() * dimension_multiple);
    for (std::size_t i = 0; i < positions.size(); ++i) {
        values[i * dimension_multiple] = positions[i];
    }
    const CentroidBlock leaves{values, positions.size(), 1, dimension_multiple};
    TestPool pool(2);
    ExecutionContext execution{pool, pool};
    Counters counters;
    const auto hierarchy =
        routing::build_hierarchy(leaves, {.branching_factor = 5, .seed = 2}, execution, counters);
    ASSERT_TRUE(hierarchy.ok()) << hierarchy.status().message();
    ASSERT_EQ(hierarchy.value().size(), 2U);
    const auto first = hierarchy.value().front().view(leaves);
    ASSERT_EQ(first.centroids.rows, 2U);
    for (std::size_t parent = 0; parent < first.centroids.rows; ++parent) {
        const auto owned = first.owned_children.entries.subspan(
            first.owned_children.offsets[parent],
            first.owned_children.offsets[parent + 1] - first.owned_children.offsets[parent]);
        const auto overlap = first.overlap_children.entries.subspan(
            first.overlap_children.offsets[parent],
            first.overlap_children.offsets[parent + 1] - first.overlap_children.offsets[parent]);
        ASSERT_EQ(overlap.size(), 1U);
        EXPECT_EQ(overlap.front(), first.centroids.data[parent * leaves.stride] < 5 ? 5U : 4U);
        EXPECT_FALSE(std::ranges::binary_search(owned, overlap.front()));
    }
    EXPECT_TRUE(hierarchy.value().back().overlap_children.empty());
}

TEST(StaticPipelineTest, RoutingOverlapIncludesChildrenAcrossTilesAndWorkerChunks) {
    constexpr std::size_t children = 4099;
    std::vector<float> values(children * dimension_multiple);
    for (std::size_t child = 0; child < children; ++child) {
        values[child * dimension_multiple] = child % 2 == 0 ? 0.0F : 10.0F;
    }
    constexpr std::array<std::size_t, 2> boundary_rows{64, 4096};
    for (const auto child : boundary_rows) {
        values[child * dimension_multiple] = 4.9F;
        values[(child + 1) * dimension_multiple] = 5.1F;
    }
    const CentroidBlock leaves{values, children, 1, dimension_multiple};
    TestPool foreground{1};
    TestPool background{2, true};
    ExecutionContext execution{foreground, background};
    Counters counters;
    const auto hierarchy = routing::build_hierarchy(leaves, {.branching_factor = 2500, .seed = 1},
                                                    execution, counters);
    ASSERT_TRUE(hierarchy.ok()) << hierarchy.status().message();
    ASSERT_EQ(hierarchy.value().size(), 2U);
    const auto first = hierarchy.value().front().view(leaves);
    ASSERT_EQ(first.centroids.rows, 2U);
    ASSERT_EQ(first.owned_children.entries.size(), children);
    constexpr std::array<NodeId, 2> left_replicas{65, 4097};
    constexpr std::array<NodeId, 2> right_replicas{64, 4096};
    for (std::size_t parent = 0; parent < first.centroids.rows; ++parent) {
        const auto begin = first.overlap_children.offsets[parent];
        const auto end = first.overlap_children.offsets[parent + 1];
        const auto actual = first.overlap_children.entries.subspan(begin, end - begin);
        const auto& expected =
            first.centroids.data[parent * leaves.stride] < 5.0F ? left_replicas : right_replicas;
        EXPECT_TRUE(std::ranges::equal(actual, expected));
    }
}

TEST(StaticPipelineTest, HierarchyCompactsEmptyParentsAndPreservesEveryChild) {
    constexpr std::size_t children = 8;
    std::vector<float> values(children * dimension_multiple);
    for (std::size_t child = 0; child < children; ++child) {
        values[child * dimension_multiple] = 23.0F;
    }
    const CentroidBlock leaves{values, children, 1, dimension_multiple};
    TestPool pool{1};
    ExecutionContext execution{pool, pool};
    Counters counters;
    const auto hierarchy =
        routing::build_hierarchy(leaves, {.branching_factor = 2}, execution, counters);
    ASSERT_TRUE(hierarchy.ok()) << hierarchy.status().message();
    ASSERT_EQ(hierarchy.value().size(), 1U);
    const auto root = hierarchy.value().front().view(leaves);
    ASSERT_EQ(root.centroids.rows, 1U);
    EXPECT_EQ(root.centroids.data.front(), 23.0F);
    constexpr std::array<std::uint64_t, 2> owned_offsets{0, children};
    constexpr std::array<NodeId, children> owned{0, 1, 2, 3, 4, 5, 6, 7};
    constexpr std::array<std::uint64_t, 2> overlap_offsets{0, 0};
    EXPECT_TRUE(std::ranges::equal(root.owned_children.offsets, owned_offsets));
    EXPECT_TRUE(std::ranges::equal(root.owned_children.entries, owned));
    EXPECT_TRUE(std::ranges::equal(root.overlap_children.offsets, overlap_offsets));
    EXPECT_TRUE(root.overlap_children.entries.empty());
}

TEST(StaticPipelineTest, HierarchyPropagatesSchedulingFailureAfterParentFit) {
    constexpr std::array positions{0.0F, 0.0F, 0.0F, 0.0F, 4.9F, 5.1F, 10.0F, 10.0F, 10.0F, 10.0F};
    std::vector<float> values(positions.size() * dimension_multiple);
    for (std::size_t child = 0; child < positions.size(); ++child) {
        values[child * dimension_multiple] = positions[child];
    }
    const CentroidBlock leaves{values, positions.size(), 1, dimension_multiple};
    const routing::CentroidIndexOptions options{.branching_factor = 5, .seed = 2};
    TestPool foreground{1};
    TestPool background{2};
    background.fail_call = 1;
    ExecutionContext execution{foreground, background};
    Counters counters;
    const auto failed = routing::build_hierarchy(leaves, options, execution, counters);
    EXPECT_EQ(failed.status().code(), StatusCode::unavailable);
    EXPECT_EQ(background.calls, 1U);
    EXPECT_GT(counters.centroid_distances, 0U);
    EXPECT_EQ(foreground.calls, 0U);
}

TEST(StaticPipelineTest, LargeHierarchyMatchesReferenceOwnershipAndRoutingOverlap) {
    constexpr std::size_t leaf_count = 16387;
    std::vector<float> values(leaf_count * dimension_multiple);
    for (std::size_t leaf = 0; leaf < leaf_count; ++leaf) {
        values[leaf * dimension_multiple] =
            static_cast<float>(leaf % 64) * 4.0F + static_cast<float>((leaf / 64) % 13) * 0.125F;
    }
    auto children = CentroidBlock{values, leaf_count, 1, dimension_multiple};
    TestPool foreground{1};
    TestPool background{4, true};
    ExecutionContext execution{foreground, background};
    Counters counters;
    const auto result = routing::build_hierarchy(
        children, {.branching_factor = 256, .max_iterations = 5, .seed = 11}, execution, counters);
    ASSERT_TRUE(result.ok()) << result.status().message();
    ASSERT_GE(result.value().size(), 2U);

    constexpr double scale = 1.0 + static_cast<double>(Baseline::overlap_tolerance);
    std::size_t replicas = 0;
    for (const auto& level : result.value()) {
        const auto parents = level.view(children);
        ASSERT_LT(parents.centroids.rows, children.rows);
        ASSERT_EQ(parents.owned_children.entries.size(), children.rows);
        std::vector<NodeId> owners(children.rows, invalid_posting);
        std::vector<NodeId> overlaps(children.rows, invalid_posting);
        for (std::size_t parent = 0; parent < parents.centroids.rows; ++parent) {
            const auto first = parents.owned_children.offsets[parent];
            const auto last = parents.owned_children.offsets[parent + 1];
            const auto owned = parents.owned_children.entries.subspan(first, last - first);
            ASSERT_FALSE(owned.empty());
            EXPECT_TRUE(std::ranges::is_sorted(owned));
            double sum = 0;
            for (const auto child : owned) {
                ASSERT_LT(child, children.rows);
                ASSERT_EQ(owners[child], invalid_posting);
                owners[child] = static_cast<NodeId>(parent);
                sum += children.data[static_cast<std::size_t>(child) * children.stride];
            }
            EXPECT_FLOAT_EQ(parents.centroids.data[parent * children.stride],
                            static_cast<float>(sum / static_cast<double>(owned.size())));

            const auto overlap_first = parents.overlap_children.offsets[parent];
            const auto overlap_last = parents.overlap_children.offsets[parent + 1];
            const auto overlap = parents.overlap_children.entries.subspan(
                overlap_first, overlap_last - overlap_first);
            EXPECT_TRUE(std::ranges::is_sorted(overlap));
            replicas += overlap.size();
            for (const auto child : overlap) {
                ASSERT_LT(child, children.rows);
                ASSERT_EQ(overlaps[child], invalid_posting);
                overlaps[child] = static_cast<NodeId>(parent);
            }
        }

        if (parents.centroids.rows == 1) {
            EXPECT_TRUE(parents.overlap_children.entries.empty());
        } else {
            std::vector<std::pair<CentroidDistance, NodeId>> distances(parents.centroids.rows);
            for (std::size_t child = 0; child < children.rows; ++child) {
                const double coordinate = children.data[child * children.stride];
                for (std::size_t parent = 0; parent < parents.centroids.rows; ++parent) {
                    const auto difference =
                        coordinate - parents.centroids.data[parent * children.stride];
                    distances[parent] = {static_cast<CentroidDistance>(difference * difference),
                                         static_cast<NodeId>(parent)};
                }
                std::partial_sort(distances.begin(), distances.begin() + 2, distances.end());
                const auto nearest_distance = distances[0].first;
                const auto [second_distance, second] = distances[1];
                ASSERT_NE(owners[child], invalid_posting);
                const auto expected =
                    second != owners[child] && second_distance <= scale * scale * nearest_distance
                        ? second
                        : invalid_posting;
                EXPECT_EQ(overlaps[child], expected) << "child " << child;
            }
        }
        children = parents.centroids;
    }
    EXPECT_GT(replicas, 0U);
    EXPECT_EQ(children.rows, 1U);
}

} // namespace
} // namespace vdb::clustering
