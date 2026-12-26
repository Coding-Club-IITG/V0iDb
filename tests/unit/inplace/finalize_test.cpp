#include "active_state.hpp"
#include "finalize.hpp"
#include "segment_store.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <limits>
#include <string>

namespace vdb::inplace {
namespace {

namespace fs = std::filesystem;

Status read_error() {
    return {StatusCode::unavailable, "injected read error"};
}

struct Vectors final : VectorStore {
    using AlignedBytes = std::vector<std::uint8_t, detail::BlockAllocator<std::uint8_t>>;
    AlignedBytes bytes = AlignedBytes(128);
    std::array<VecId, 4> ids{0xffffffffffffffffULL, 5, 0x20000000000001ULL, 3};
    std::uint64_t count = 4;
    VectorBlock data{bytes, 4, 1, 32};
    bool fail_block = false;
    bool fail_id = false;

    std::uint64_t size() const noexcept override { return count; }
    std::uint32_t dimension() const noexcept override { return 1; }
    std::uint32_t stride() const noexcept override { return 32; }
    StatusOr<VectorView> at(RowId) const override {
        ADD_FAILURE() << "persistence should request a block";
        return read_error();
    }
    StatusOr<VectorBlock> block(RowId first, std::size_t rows) const override {
        EXPECT_EQ(first, 0u);
        EXPECT_EQ(rows, count);
        if (fail_block) {
            return read_error();
        }
        return data;
    }
    StatusOr<VecId> id(RowId row) const override {
        if (fail_id && row == 2) {
            return read_error();
        }
        return ids.at(row);
    }
};

struct Metadata final : MetadataStore {
    std::array<std::byte, 2> bytes{std::byte{0}, std::byte{42}};
    std::array<Blob, 4> blobs{};
    MetadataEncoding mode = MetadataEncoding::none;
    bool fail_at = false;

    MetadataEncoding encoding() const noexcept override { return mode; }
    StatusOr<Blob> at(RowId row) const override {
        EXPECT_NE(mode, MetadataEncoding::none);
        if (fail_at && row == 2) {
            return read_error();
        }
        return blobs.at(row);
    }
};

struct Source final : Segment {
    Vectors vectors;
    Metadata metadata;
    std::array<float, 64> leaves{};
    std::array<float, 32> root{};
    std::array<std::uint64_t, 2> offsets{0, 2};
    std::array<NodeId, 2> children{0, 1};
    std::array<std::uint64_t, 2> empty{0, 0};
    std::array<routing::HierarchyLevelView, 2> levels{};
    routing::HierarchyView hierarchy{levels};
    std::array<RowId, 2> even{0, 2}, odd{1, 3};
    std::array<float, 2> distances{25, 36};
    std::array<PostingView, 2> postings{};
    std::size_t posting_count = postings.size();
    bool fail_read = false;
    bool fail_posting = false;
    mutable int reads = 0;
    mutable int live_guards = 0;

    Source() {
        vectors.bytes[0] = 1;
        vectors.bytes[32] = 6;
        vectors.bytes[64] = 5;
        vectors.bytes[96] = 11;
        leaves[0] = 1;
        leaves[32] = 11;
        root[0] = 6;
        levels[0] = {{leaves, 2, 1, 32}, {}, {}};
        levels[1] = {{root, 1, 1, 32}, {offsets, children}, {empty, {}}};
        postings[0] = {0,
                       std::span(leaves).first(32),
                       even,
                       std::span(odd).first(1),
                       std::span(distances).first(1),
                       4};
        postings[1] = {1,
                       std::span(leaves).last(32),
                       odd,
                       std::span(even).last(1),
                       std::span(distances).last(1),
                       5};
    }

    struct Guard final : SegmentRead {
        const Source& source;
        explicit Guard(const Source& s) : source(s) { ++source.live_guards; }
        ~Guard() override { --source.live_guards; }
        const VectorStore& vectors() const noexcept override { return source.vectors; }
        const MetadataStore& metadata() const noexcept override { return source.metadata; }
        routing::HierarchyView hierarchy() const noexcept override { return source.hierarchy; }
        std::size_t posting_count() const noexcept override { return source.posting_count; }
        StatusOr<PostingView> posting(PostingId id) const override {
            if (source.fail_posting && id == 1) {
                return read_error();
            }
            return source.postings.at(id);
        }
    };

    SegmentId id() const noexcept override { return 0x100000001ULL; }
    StatusOr<std::unique_ptr<SegmentRead>> read() const override {
        ++reads;
        if (fail_read) {
            return read_error();
        }
        return std::unique_ptr<SegmentRead>(new Guard(*this));
    }
};

enum class Failure { none, create, append, sync, reopen };

struct FailingWriter final : WritableFile {
    Failure failure;
    explicit FailingWriter(Failure f) : failure(f) {}
    Status append(Blob) override {
        if (failure == Failure::append) {
            return {StatusCode::io_error, "append"};
        }
        return {};
    }
    Status sync() override { return {StatusCode::io_error, "sync"}; }
    Status close() override { return {}; }
};

struct Files final : segment_io::FileAccess {
    const Source& source;
    Failure failure = Failure::none;
    int creates = 0;
    int reopens = 0;

    explicit Files(const Source& s) : source(s) {}
    StatusOr<std::unique_ptr<WritableFile>> create_new(const fs::path& path) override {
        EXPECT_EQ(source.live_guards, 1);
        ++creates;
        // Allow one file to complete before failing the next.
        if (creates == 2) {
            if (failure == Failure::create) {
                return Status{StatusCode::io_error, "create"};
            }
            if (failure == Failure::append || failure == Failure::sync) {
                return std::unique_ptr<WritableFile>(new FailingWriter(failure));
            }
        }
        return WritableFile::create_new(path);
    }
    StatusOr<std::unique_ptr<MappedFile>> open_readonly(const fs::path& path) override {
        if (path.filename() == "manifest.json") {
            ++reopens;
            if (failure == Failure::reopen) {
                return Status{StatusCode::io_error, "reopen"};
            }
        }
        return MappedFile::open_readonly(path);
    }
};

class PersistSegment : public testing::Test {
  protected:
    Source source;
    Files files{source};
    FinalizeOptions options;
    fs::path temp;

    void SetUp() override {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto dir = fs::temp_directory_path() / ("vdb_persist_" + std::to_string(stamp));
        ASSERT_TRUE(fs::create_directory(dir));
        temp = dir;
        options.segment_id = source.id();
        options.config.dimension = 1;
        options.config.seal_threshold = 100;
        options.config.durability = Durability::explicit_flush;
        options.config.backpressure = Backpressure::block_inserts;
        options.staging_directory = temp;
        options.files = &files;
    }

    void TearDown() override {
        EXPECT_EQ(source.live_guards, 0);
        if (!temp.empty()) {
            fs::remove_all(temp);
        }
    }

    void expect_rejected(StatusCode code) {
        const auto result = persist_segment(source, options);
        EXPECT_EQ(result.status().code(), code) << result.status().message();
        EXPECT_EQ(source.live_guards, 0);
        EXPECT_EQ(files.creates, 0);
        EXPECT_EQ(files.reopens, 0);
        EXPECT_TRUE(fs::is_empty(temp));
    }
};

TEST_F(PersistSegment, RoundTripsInsertionOrderAndGeometryWithOneGuard) {
    const auto result = persist_segment(source, options);
    ASSERT_TRUE(result.ok()) << result.status().message();
    EXPECT_EQ(source.reads, 1);
    EXPECT_EQ(source.live_guards, 0);
    EXPECT_EQ(files.reopens, 1);
    EXPECT_EQ(result.value()->id(), source.id());
    EXPECT_TRUE(segment_io::verify_segment_files(temp, files).ok());

    const auto guard = result.value()->read();
    ASSERT_TRUE(guard.ok());
    const auto& read = *guard.value();
    const auto block = read.vectors().block(0, 4);
    ASSERT_TRUE(block.ok());
    EXPECT_EQ(block.value().dimension, 1u);
    EXPECT_EQ(block.value().stride, 32u);
    EXPECT_TRUE(std::ranges::equal(block.value().data, source.vectors.bytes));
    for (RowId row = 0; row < 4; ++row) {
        const auto id = read.vectors().id(row);
        ASSERT_TRUE(id.ok());
        EXPECT_EQ(id.value(), source.vectors.ids[row]);
    }
    const auto levels = read.hierarchy().levels;
    ASSERT_EQ(levels.size(), 2u);
    EXPECT_TRUE(std::ranges::equal(levels[0].centroids.data, source.leaves));
    EXPECT_TRUE(std::ranges::equal(levels[1].centroids.data, source.root));
    EXPECT_TRUE(std::ranges::equal(levels[1].owned_children.offsets, source.offsets));
    EXPECT_TRUE(std::ranges::equal(levels[1].owned_children.entries, source.children));
    EXPECT_TRUE(std::ranges::equal(levels[1].overlap_children.offsets, source.empty));
    EXPECT_TRUE(levels[1].overlap_children.entries.empty());
    ASSERT_EQ(read.posting_count(), 2u);
    for (PostingId p = 0; p < 2; ++p) {
        const auto posting = read.posting(p);
        ASSERT_TRUE(posting.ok());
        const auto& actual = posting.value();
        const auto& expected = source.postings[p];
        EXPECT_EQ(actual.id, p);
        EXPECT_EQ(actual.centroid.data(), levels[0].centroids.data.data() + std::size_t{32} * p);
        EXPECT_TRUE(std::ranges::equal(actual.centroid, expected.centroid));
        EXPECT_TRUE(std::ranges::equal(actual.owned, expected.owned));
        EXPECT_TRUE(std::ranges::equal(actual.overlap_rows, expected.overlap_rows));
        EXPECT_TRUE(std::ranges::equal(actual.overlap_distances, expected.overlap_distances));
        EXPECT_EQ(actual.radius, expected.radius);
    }
}

TEST_F(PersistSegment, SingleRowNeedsNoUpperLevelOrOverlaps) {
    source.vectors.count = 1;
    source.vectors.data = {std::span(source.vectors.bytes).first(32), 1, 1, 32};
    source.posting_count = 1;
    source.postings[0] = {
        0, std::span(source.leaves).first(32), std::span(source.even).first(1), {}, {}, 0};
    source.levels[0].centroids = {source.postings[0].centroid, 1, 1, 32};
    source.hierarchy = {std::span(source.levels).first(1)};

    const auto result = persist_segment(source, options);
    ASSERT_TRUE(result.ok()) << result.status().message();
    const auto guard = result.value()->read();
    ASSERT_TRUE(guard.ok());
    EXPECT_EQ(guard.value()->hierarchy().levels.size(), 1u);
    const auto post = guard.value()->posting(0);
    ASSERT_TRUE(post.ok());
    EXPECT_TRUE(post.value().overlap_rows.empty());
    EXPECT_TRUE(post.value().overlap_distances.empty());
    EXPECT_EQ(post.value().radius, 0);
}

TEST_F(PersistSegment, PlatformFilesPreserveMetadataGapsAndChooseEncodingByDensity) {
    options.files = nullptr;
    auto& metadata = source.metadata;
    for (unsigned populated : {0u, 1u, 2u, 4u}) {
        SCOPED_TRACE(populated);
        options.staging_directory = temp / std::to_string(populated);
        ASSERT_TRUE(fs::create_directory(options.staging_directory));
        metadata.mode = populated ? MetadataEncoding::dense : MetadataEncoding::none;
        if (populated >= 1) {
            metadata.blobs[3] = metadata.bytes;
        }
        if (populated >= 2) {
            metadata.blobs[1] = Blob(metadata.bytes).last(1);
        }
        if (populated == 4) {
            metadata.blobs[0] = metadata.blobs[2] = metadata.bytes;
        }
        const auto result = persist_segment(source, options);
        ASSERT_TRUE(result.ok()) << result.status().message();
        const auto guard = result.value()->read();
        ASSERT_TRUE(guard.ok());
        const auto& stored = guard.value()->metadata();
        const auto mode = populated == 0   ? MetadataEncoding::none
                          : populated == 1 ? MetadataEncoding::sparse
                                           : MetadataEncoding::dense;
        EXPECT_EQ(stored.encoding(), mode);
        for (RowId row = 0; row < 4; ++row) {
            const auto blob = stored.at(row);
            ASSERT_TRUE(blob.ok());
            EXPECT_TRUE(std::ranges::equal(blob.value(), metadata.blobs[row]));
        }
    }
}

TEST_F(PersistSegment, RejectsRelabelingNonzeroLevelsAndBadOptionsBeforeReading) {
    ++options.segment_id;
    expect_rejected(StatusCode::invalid_argument);
    options.segment_id = source.id();
    options.level = 1;
    expect_rejected(StatusCode::invalid_argument);
    options.level = 0;
    options.staging_directory.clear();
    expect_rejected(StatusCode::invalid_argument);
    options.staging_directory = temp;
    options.config.seal_threshold = 0;
    expect_rejected(StatusCode::invalid_argument);
    EXPECT_EQ(source.reads, 0);
}

TEST_F(PersistSegment, RejectsInvalidVectorShapesAndPadding) {
    options.config.dimension = 2;
    expect_rejected(StatusCode::invalid_argument);
    options.config.dimension = 1;
    source.vectors.count = 0;
    expect_rejected(StatusCode::failed_precondition);
    source.vectors.count = 1ULL << 32;
    expect_rejected(StatusCode::failed_precondition);
    source.vectors.count = 4;
    source.vectors.data.rows = 3;
    expect_rejected(StatusCode::failed_precondition);
    source.vectors.data.rows = 4;
    source.vectors.bytes[31] = 1;
    expect_rejected(StatusCode::invalid_argument);
}

TEST_F(PersistSegment, RejectsMissingOrStaleHierarchyIncludingChangedCentroid) {
    source.hierarchy = {};
    expect_rejected(StatusCode::failed_precondition);
    source.hierarchy = {source.levels};
    source.levels[1].centroids.rows = 2;
    expect_rejected(StatusCode::failed_precondition);
    source.levels[1].centroids.rows = 1;
    source.levels[0].centroids.rows = 1;
    expect_rejected(StatusCode::failed_precondition);
    source.levels[0].centroids.rows = 2;
    auto stale = source.leaves;
    stale[32] = 99;
    source.levels[0].centroids.data = stale;
    expect_rejected(StatusCode::failed_precondition);
}

TEST_F(PersistSegment, RejectsInconsistentPostingsBeforeWriting) {
    auto& post = source.postings[1];
    const auto valid = post;
    post.id = 0;
    expect_rejected(StatusCode::failed_precondition);
    post = valid;
    post.overlap_distances = {};
    expect_rejected(StatusCode::failed_precondition);
    post = valid;
    post.owned = {};
    expect_rejected(StatusCode::failed_precondition);
    post.owned = std::span(source.odd).first(1);
    expect_rejected(StatusCode::failed_precondition);
    post = valid;
    for (const auto radius :
         {-1.0F, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        post.radius = radius;
        expect_rejected(StatusCode::failed_precondition);
    }
    post = valid;
    source.odd[1] = 2; // Duplicate ownership despite a correct total.
    expect_rejected(StatusCode::invalid_argument);
}

TEST_F(PersistSegment, PropagatesReadFailuresBeforeWriting) {
    source.metadata.mode = MetadataEncoding::dense;
    for (auto* fail : {&source.fail_read, &source.vectors.fail_block, &source.vectors.fail_id,
                       &source.fail_posting, &source.metadata.fail_at}) {
        *fail = true;
        expect_rejected(StatusCode::unavailable);
        *fail = false;
    }
}

TEST_F(PersistSegment, PropagatesIoErrorsAndAllowsRetryInFreshStaging) {
    for (auto failure : {Failure::create, Failure::append, Failure::sync, Failure::reopen}) {
        SCOPED_TRACE(static_cast<int>(failure));
        Files injected(source);
        injected.failure = failure;
        options.files = &injected;
        options.staging_directory = temp / std::to_string(static_cast<int>(failure));
        ASSERT_TRUE(fs::create_directory(options.staging_directory));
        const auto result = persist_segment(source, options);
        EXPECT_EQ(result.status().code(), StatusCode::io_error);
        EXPECT_EQ(source.live_guards, 0);
        EXPECT_EQ(injected.reopens, failure == Failure::reopen ? 1 : 0);
        EXPECT_EQ(fs::exists(options.staging_directory / "manifest.json"),
                  failure == Failure::reopen);
    }
    options.files = &files;
    options.staging_directory = temp / "retry";
    ASSERT_TRUE(fs::create_directory(options.staging_directory));
    const auto retry = persist_segment(source, options);
    ASSERT_TRUE(retry.ok()) << retry.status().message();
    EXPECT_EQ(retry.value()->id(), source.id());
}

} // namespace
} // namespace vdb::inplace
