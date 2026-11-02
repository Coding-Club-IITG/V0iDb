#include "binary_encoding.hpp"
#include "segment_store.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <map>
#include <new>
#include <string>
#include <vector>

namespace vdb::segment_io {
namespace {

struct MemoryDisk {
    std::map<std::string, std::vector<std::byte>> files;
    std::vector<std::string> events;
    std::string fail_path;
    std::string fail_operation;
    bool corrupt_after_close = false;
    std::size_t live_mappings = 0;
};

class TestWriter final : public WritableFile {
    MemoryDisk& disk_;
    std::string path_;
    Status event(const char* operation) {
        disk_.events.push_back(std::string(operation) + ":" + path_);
        if (disk_.fail_path == path_ && disk_.fail_operation == operation) {
            return {StatusCode::io_error, "injected file failure"};
        }
        return {};
    }

  public:
    TestWriter(MemoryDisk& disk, std::string path) : disk_(disk), path_(std::move(path)) {}
    Status append(Blob bytes) override {
        const auto status = event("append");
        if (!status.ok()) {
            return status;
        }
        auto& data = disk_.files[path_];
        data.insert(data.end(), bytes.begin(), bytes.end());
        return {};
    }
    Status sync() override { return event("sync"); }
    Status close() override {
        const auto status = event("close");
        if (disk_.corrupt_after_close && path_.ends_with("base.vecs")) {
            disk_.files[path_].back() ^= std::byte{1};
        }
        return status;
    }
};

class TestMapping final : public MappedFile {
    MemoryDisk& disk_;
    std::byte* data_;
    std::size_t size_;

  public:
    TestMapping(MemoryDisk& disk, Blob input)
        : disk_(disk), data_(static_cast<std::byte*>(::operator new(
                           std::max(input.size(), std::size_t{1}), std::align_val_t{64}))),
          size_(input.size()) {
        if (!input.empty()) {
            std::memcpy(data_, input.data(), input.size());
        }
        ++disk_.live_mappings;
    }
    ~TestMapping() override {
        ::operator delete(data_, std::align_val_t{64});
        --disk_.live_mappings;
    }
    Blob bytes() const noexcept override { return {data_, size_}; }
    StatusOr<std::span<std::byte>> writable_bytes() override {
        return Status{StatusCode::failed_precondition, "read only"};
    }
    Status grow(std::size_t) override { return {StatusCode::failed_precondition, "read only"}; }
    Status flush() override { return {}; }
};

class TestFiles final : public FileAccess {
  public:
    MemoryDisk disk;
    StatusOr<std::unique_ptr<WritableFile>> create_new(const std::filesystem::path& path) override {
        const auto key = path.generic_string();
        disk.events.push_back("create:" + key);
        if (disk.fail_path == key && disk.fail_operation == "create") {
            return Status{StatusCode::io_error, "injected create failure"};
        }
        if (disk.files.contains(key)) {
            return Status{StatusCode::already_exists, "file exists"};
        }
        disk.files.emplace(key, std::vector<std::byte>{});
        return std::unique_ptr<WritableFile>(new TestWriter(disk, key));
    }
    StatusOr<std::unique_ptr<MappedFile>>
    open_readonly(const std::filesystem::path& path) override {
        const auto key = path.generic_string();
        disk.events.push_back("open:" + key);
        if (disk.fail_path == key && disk.fail_operation == "open") {
            return Status{StatusCode::io_error, "injected open failure"};
        }
        const auto found = disk.files.find(key);
        if (found == disk.files.end()) {
            return Status{StatusCode::not_found, "file missing"};
        }
        return std::unique_ptr<MappedFile>(new TestMapping(disk, found->second));
    }
};

class SegmentStoreTest : public testing::Test {
  protected:
    TestFiles files;
    std::vector<std::uint8_t> vectors = std::vector<std::uint8_t>(128, 0);
    std::array<VecId, 4> ids{0xFFFFFFFFFFFFFFFFULL, 0x20000000000001ULL, 3, 4};
    std::array<std::uint64_t, 3> offsets{0, 2, 4};
    std::array<RowId, 4> owned{0, 1, 2, 3};
    std::array<std::uint64_t, 3> overlap_offsets{0, 1, 2};
    std::array<RowId, 2> overlap{2, 1};
    std::array<float, 2> distances{2.25F, 2.25F};
    std::vector<float> centroids = std::vector<float>(64, 0);
    std::vector<float> upper = std::vector<float>(32, 0);
    std::array<float, 2> radii{0.5F, 0.5F};
    std::array<std::uint64_t, 2> children_offsets{0, 2};
    std::array<NodeId, 2> children{0, 1};
    std::array<std::uint64_t, 2> empty_children{0, 0};
    std::array<routing::HierarchyLevelView, 2> levels;
    std::array<std::byte, 2> data{std::byte{0}, std::byte{0}};
    std::array<Blob, 4> metadata{};
    SegmentWriteOptions options;

    void SetUp() override {
        vectors[32] = 1;
        vectors[64] = 2;
        vectors[96] = 3;
        centroids[0] = 0.5F;
        centroids[32] = 2.5F;
        upper[0] = 1.5F;
        levels[0] = {{centroids, 2, 1, 32}, {}, {}};
        levels[1] = {{upper, 1, 1, 32}, {children_offsets, children}, {empty_children, {}}};
        options.id = 42;
        options.level = 1;
        options.config.dimension = 1;
        options.config.seal_threshold = 100;
        options.config.durability = Durability::explicit_flush;
        options.config.backpressure = Backpressure::block_inserts;
    }
    SegmentWriteInput input() const {
        return {{{vectors, 4, 1, 32},
                 ids,
                 {offsets, owned},
                 {overlap_offsets, overlap},
                 distances,
                 {centroids, 2, 1, 32},
                 radii,
                 options.level != 0},
                {levels},
                metadata};
    }
    std::string manifest_text(const std::string& dir = "segment") const {
        const auto& bytes = files.disk.files.at(dir + "/manifest.json");
        return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
    }
    void set_manifest(std::string text) {
        const auto bytes = std::as_bytes(std::span(text.data(), text.size()));
        files.disk.files["segment/manifest.json"] = {bytes.begin(), bytes.end()};
    }
};

TEST_F(SegmentStoreTest, RoundTripsAllMetadataModesAndReadsPublicInterfaces) {
    for (const unsigned populated : {0u, 1u, 2u, 4u}) {
        SCOPED_TRACE(populated);
        files.disk.files.clear();
        metadata.fill({});
        for (unsigned row = 0; row < populated; ++row) {
            metadata[row] = data;
        }
        const auto written = write_segment("segment", input(), options, files);
        ASSERT_TRUE(written.ok()) << written.message();
        const auto expected_count = populated == 0 ? 8u : populated == 1 ? 11u : 10u;
        EXPECT_EQ(files.disk.files.size(), expected_count);
        EXPECT_EQ(files.disk.events.back(), "close:segment/manifest.json");
        EXPECT_TRUE(verify_segment_files("segment", files).ok());
        auto segment = open_segment("segment", files);
        ASSERT_TRUE(segment.ok()) << segment.status().message();
        EXPECT_EQ(segment.value()->id(), 42u);
        auto guard = segment.value()->read();
        ASSERT_TRUE(guard.ok());
        const auto& read = *guard.value();
        EXPECT_EQ(read.vectors().size(), 4u);
        EXPECT_EQ(read.vectors().id(0).value(), ids[0]);
        EXPECT_EQ(read.vectors().id(1).value(), ids[1]);
        EXPECT_EQ(read.vectors().at(2).value()[0], 2u);
        EXPECT_EQ(read.vectors().block(1, 2).value().rows, 2u);
        EXPECT_FALSE(read.vectors().block(3, 2).ok());
        EXPECT_FALSE(read.vectors().at(4).ok());
        const auto mode = populated == 0   ? MetadataEncoding::none
                          : populated == 1 ? MetadataEncoding::sparse
                                           : MetadataEncoding::dense;
        EXPECT_EQ(read.metadata().encoding(), mode);
        for (RowId row = 0; row < 4; ++row) {
            auto blob = read.metadata().at(row);
            ASSERT_TRUE(blob.ok());
            EXPECT_EQ(blob.value().size(), row < populated ? 2u : 0u);
            if (!blob.value().empty()) {
                EXPECT_EQ(blob.value()[0], std::byte{0});
            }
        }
        EXPECT_FALSE(read.metadata().at(4).ok());
        auto posting = read.posting(0);
        ASSERT_TRUE(posting.ok());
        EXPECT_EQ(posting.value().owned.size(), 2u);
        EXPECT_EQ(posting.value().overlap_rows[0], 2u);
        EXPECT_EQ(posting.value().overlap_distances[0], 2.25F);
        EXPECT_EQ(posting.value().radius, 0.5F);
        EXPECT_FALSE(read.posting(2).ok());
        const auto hierarchy = read.hierarchy();
        ASSERT_EQ(hierarchy.levels.size(), 2u);
        EXPECT_EQ(hierarchy.levels[0].centroids.data.data(), posting.value().centroid.data());
        EXPECT_EQ(hierarchy.levels[1].owned_children.entries.size(), 2u);
        EXPECT_EQ(hierarchy.levels[1].centroids.data[0], 1.5F);
    }
    EXPECT_EQ(files.disk.live_mappings, 0u);
}

TEST_F(SegmentStoreTest, ReadGuardPinsMappingsAfterSegmentIsReleased) {
    ASSERT_TRUE(write_segment("segment", input(), options, files).ok());
    auto segment = open_segment("segment", files);
    ASSERT_TRUE(segment.ok());
    auto guard = segment.value()->read();
    ASSERT_TRUE(guard.ok());
    auto posting = guard.value()->posting(1);
    ASSERT_TRUE(posting.ok());
    const auto* before = posting.value().owned.data();
    segment.value().reset();
    EXPECT_GT(files.disk.live_mappings, 0u);
    EXPECT_EQ(guard.value()->posting(1).value().owned.data(), before);
    EXPECT_EQ(before[0], 2u);
    guard.value().reset();
    EXPECT_EQ(files.disk.live_mappings, 0u);
}

TEST_F(SegmentStoreTest, WriteReadWriteProducesIdenticalFiles) {
    metadata[1] = data;
    ASSERT_TRUE(write_segment("segment", input(), options, files).ok());
    auto segment = open_segment("segment", files);
    ASSERT_TRUE(segment.ok());
    auto guard = segment.value()->read();
    ASSERT_TRUE(guard.ok());
    const auto& read = *guard.value();
    std::vector<std::uint64_t> owned_offsets{0}, replica_offsets{0};
    std::vector<RowId> owned_rows, replica_rows;
    std::vector<float> replica_distances, posting_radii;
    std::vector<VecId> external_ids;
    std::vector<Blob> blobs;
    for (RowId row = 0; row < 4; ++row) {
        external_ids.push_back(read.vectors().id(row).value());
        blobs.push_back(read.metadata().at(row).value());
    }
    for (PostingId p = 0; p < 2; ++p) {
        auto posting = read.posting(p);
        ASSERT_TRUE(posting.ok());
        const auto& value = posting.value();
        owned_rows.insert(owned_rows.end(), value.owned.begin(), value.owned.end());
        owned_offsets.push_back(owned_rows.size());
        replica_rows.insert(replica_rows.end(), value.overlap_rows.begin(),
                            value.overlap_rows.end());
        replica_offsets.push_back(replica_rows.size());
        replica_distances.insert(replica_distances.end(), value.overlap_distances.begin(),
                                 value.overlap_distances.end());
        posting_radii.push_back(value.radius);
    }
    const auto hierarchy = read.hierarchy();
    SegmentWriteInput reconstructed{{read.vectors().block(0, 4).value(),
                                     external_ids,
                                     {owned_offsets, owned_rows},
                                     {replica_offsets, replica_rows},
                                     replica_distances,
                                     hierarchy.levels[0].centroids,
                                     posting_radii,
                                     true},
                                    hierarchy,
                                    blobs};
    const auto rewritten = write_segment("copy", reconstructed, options, files);
    ASSERT_TRUE(rewritten.ok()) << rewritten.message();
    for (const auto& [name, bytes] : files.disk.files) {
        if (name.starts_with("segment/")) {
            EXPECT_EQ(bytes, files.disk.files.at("copy/" + name.substr(8))) << name;
        }
    }
}

TEST_F(SegmentStoreTest, RejectsInvalidInputBeforeCreatingAnyFiles) {
    ids[1] = ids[0];
    EXPECT_FALSE(write_segment("segment", input(), options, files).ok());
    EXPECT_TRUE(files.disk.files.empty());
    ids[1] = 2;
    options.config.dimension = 2;
    EXPECT_FALSE(write_segment("segment", input(), options, files).ok());
    EXPECT_TRUE(files.disk.files.empty());
}

TEST_F(SegmentStoreTest, FailedWritesNeverPublishManifestAndLeaveCleanupToCaller) {
    for (const auto operation : {"create", "append", "sync", "close", "open"}) {
        files.disk.files.clear();
        files.disk.fail_path = "segment/postings.owned";
        files.disk.fail_operation = operation;
        auto status = write_segment("segment", input(), options, files);
        EXPECT_FALSE(status.ok()) << operation;
        EXPECT_FALSE(files.disk.files.contains("segment/manifest.json"));
        EXPECT_TRUE(files.disk.files.contains("segment/base.vecs"));
    }
}

TEST_F(SegmentStoreTest, PostWriteVerificationDetectsCorruptStorage) {
    files.disk.corrupt_after_close = true;
    EXPECT_EQ(write_segment("segment", input(), options, files).code(), StatusCode::corrupt_data);
    EXPECT_FALSE(files.disk.files.contains("segment/manifest.json"));
}

TEST_F(SegmentStoreTest, LazyOpenSkipsPayloadCrcButExplicitVerificationDetectsIt) {
    ASSERT_TRUE(write_segment("segment", input(), options, files).ok());
    files.disk.files["segment/base.vecs"].back() ^= std::byte{1};
    EXPECT_TRUE(open_segment("segment", files).ok());
    EXPECT_EQ(verify_segment_files("segment", files).code(), StatusCode::corrupt_data);
}

TEST_F(SegmentStoreTest, RejectsMissingFilesBadHeadersAndTruncation) {
    ASSERT_TRUE(write_segment("segment", input(), options, files).ok());
    const auto saved = files.disk.files;
    files.disk.files.erase("segment/base.ids");
    EXPECT_FALSE(open_segment("segment", files).ok());
    files.disk.files = saved;
    files.disk.files["segment/base.ids"][10] ^= std::byte{1};
    EXPECT_FALSE(open_segment("segment", files).ok());
    files.disk.files = saved;
    files.disk.files["segment/centroids.bin"].pop_back();
    EXPECT_FALSE(open_segment("segment", files).ok());
}

TEST_F(SegmentStoreTest, RejectsCorruptHierarchyAndMetadataOffsets) {
    metadata[1] = data;
    ASSERT_TRUE(write_segment("segment", input(), options, files).ok());
    const auto saved = files.disk.files;
    // First directory record's centroid offset is at payload byte 24.
    files.disk.files["segment/hierarchy.bin"][64 + 24] ^= std::byte{1};
    EXPECT_FALSE(open_segment("segment", files).ok());
    files.disk.files = saved;
    auto& offsets_file = files.disk.files["segment/metadata.offsets"];
    ASSERT_TRUE(binary::write_u64(std::span(offsets_file).subspan(72, 8), 999).ok());
    EXPECT_FALSE(open_segment("segment", files).ok());
}

TEST_F(SegmentStoreTest, ManifestIsDeterministicAndRejectsMalformedOrUnsafeRecords) {
    ASSERT_TRUE(write_segment("segment", input(), options, files).ok());
    const auto original = manifest_text();
    auto parsed = decode_manifest(original);
    ASSERT_TRUE(parsed.ok());
    std::reverse(parsed.value().files.begin(), parsed.value().files.end());
    auto canonical = encode_manifest(parsed.value());
    ASSERT_TRUE(canonical.ok());
    EXPECT_EQ(canonical.value(), original);
    for (const auto invalid :
         {"", "{}", "{\"format_version\":1,\"format_version\":1}", "[]", "{\"n\":01}"}) {
        EXPECT_FALSE(decode_manifest(invalid).ok());
    }
    auto unsafe = original;
    const auto pos = unsafe.find("base.vecs");
    ASSERT_NE(pos, std::string::npos);
    unsafe.replace(pos, 9, "../secret");
    EXPECT_FALSE(decode_manifest(unsafe).ok());
    auto duplicate = parsed.value();
    duplicate.files.push_back(duplicate.files.front());
    EXPECT_FALSE(encode_manifest(duplicate).ok());
    set_manifest(original + "garbage");
    EXPECT_FALSE(open_segment("segment", files).ok());
}

TEST_F(SegmentStoreTest, LevelZeroKeepsInsertionOrderAndWritesNoMetadataFiles) {
    options.level = 0;
    owned = {0, 2, 1, 3};
    overlap = {1, 2};
    ASSERT_TRUE(write_segment("segment", input(), options, files).ok());
    auto parsed = decode_manifest(manifest_text());
    ASSERT_TRUE(parsed.ok());
    EXPECT_FALSE(parsed.value().rows_clustered);
    EXPECT_EQ(parsed.value().metadata_mode, MetadataEncoding::none);
    EXPECT_FALSE(files.disk.files.contains("segment/metadata.bin"));
    auto segment = open_segment("segment", files);
    ASSERT_TRUE(segment.ok());
    auto guard = segment.value()->read();
    ASSERT_TRUE(guard.ok());
    EXPECT_EQ(guard.value()->posting(0).value().owned[1], 2u);
}

TEST_F(SegmentStoreTest, HierarchyWriterRejectsInvalidChildrenAndFloatPadding) {
    children[1] = 0;
    EXPECT_FALSE(write_segment("segment", input(), options, files).ok());
    EXPECT_TRUE(files.disk.files.empty());
    children[1] = 1;
    upper[31] = 1;
    EXPECT_FALSE(write_segment("segment", input(), options, files).ok());
    EXPECT_TRUE(files.disk.files.empty());
    upper[31] = -0.0F;
    EXPECT_FALSE(write_segment("segment", input(), options, files).ok());
    EXPECT_TRUE(files.disk.files.empty());
}

TEST_F(SegmentStoreTest, SingleLeafReusesCentroidsWithoutAnUpperLevelPayload) {
    const std::array<std::uint64_t, 2> owned_bounds{0, 2};
    const std::array<std::uint64_t, 2> no_overlap{0, 0};
    const CentroidBlock leaves{std::span<const float>(centroids).first(32), 1, 1, 32};
    const std::array<routing::HierarchyLevelView, 1> only_leaf{{{leaves, {}, {}}}};
    SegmentWriteInput single{{{std::span<const std::uint8_t>(vectors).first(64), 2, 1, 32},
                              std::span<const VecId>(ids).first(2),
                              {owned_bounds, std::span<const RowId>(owned).first(2)},
                              {no_overlap, {}},
                              {},
                              leaves,
                              std::span<const float>(radii).first(1),
                              true},
                             {only_leaf},
                             {}};
    ASSERT_TRUE(write_segment("single", single, options, files).ok());
    EXPECT_EQ(files.disk.files.at("single/hierarchy.bin").size(), 64u);
    auto segment = open_segment("single", files);
    ASSERT_TRUE(segment.ok());
    auto guard = segment.value()->read();
    ASSERT_TRUE(guard.ok());
    EXPECT_EQ(guard.value()->hierarchy().levels.size(), 1u);
    EXPECT_TRUE(guard.value()->posting(0).value().overlap_rows.empty());
}

TEST_F(SegmentStoreTest, MultipleLevelsPreserveSeparateRoutingOverlap) {
    const std::array<std::uint64_t, 3> bounds{0, 1, 2};
    const std::array<NodeId, 2> owned_nodes{0, 1};
    const std::array<NodeId, 2> overlap_nodes{1, 0};
    const std::array<routing::HierarchyLevelView, 3> tree{
        levels[0],
        routing::HierarchyLevelView{
            {centroids, 2, 1, 32}, {bounds, owned_nodes}, {bounds, overlap_nodes}},
        levels[1]};
    auto write_input = input();
    write_input.hierarchy = {tree};
    const auto status = write_segment("segment", write_input, options, files);
    ASSERT_TRUE(status.ok()) << status.message();
    auto segment = open_segment("segment", files);
    ASSERT_TRUE(segment.ok());
    auto guard = segment.value()->read();
    ASSERT_TRUE(guard.ok());
    const auto hierarchy = guard.value()->hierarchy();
    ASSERT_EQ(hierarchy.levels.size(), 3u);
    EXPECT_EQ(hierarchy.levels[1].owned_children.entries[0], 0u);
    EXPECT_EQ(hierarchy.levels[1].overlap_children.entries[0], 1u);
    EXPECT_EQ(hierarchy.levels[1].overlap_children.entries[1], 0u);
}

TEST_F(SegmentStoreTest, RejectsMetadataCapViolationsAndSparseRowCorruption) {
    metadata[1] = data;
    options.config.metadata_size_cap = 1;
    EXPECT_FALSE(write_segment("segment", input(), options, files).ok());
    EXPECT_TRUE(files.disk.files.empty());
    options.config.metadata_size_cap = 2;
    ASSERT_TRUE(write_segment("segment", input(), options, files).ok());
    auto& row_file = files.disk.files["segment/metadata.rows"];
    ASSERT_TRUE(binary::write_u32(std::span(row_file).subspan(64, 4), 4).ok());
    EXPECT_FALSE(open_segment("segment", files).ok());
}

TEST_F(SegmentStoreTest, ManifestPreservesFullWidthIntegersAndRejectsDuplicateKeys) {
    options.id = std::numeric_limits<SegmentId>::max();
    options.config.seed = std::numeric_limits<std::uint64_t>::max();
    ASSERT_TRUE(write_segment("segment", input(), options, files).ok());
    auto manifest = decode_manifest(manifest_text());
    ASSERT_TRUE(manifest.ok());
    EXPECT_EQ(manifest.value().id, options.id);
    EXPECT_EQ(manifest.value().config.seed, options.config.seed);
    auto text = manifest_text();
    text.insert(1, "\"n\":4,");
    EXPECT_FALSE(decode_manifest(text).ok());
}

} // namespace
} // namespace vdb::segment_io
