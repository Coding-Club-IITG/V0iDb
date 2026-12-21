#pragma once

#include "segment_manifest.hpp"
#include "vdb/segment.hpp"

namespace vdb::segment_io {

// Dependency boundary: production uses the platform factories; tests supply files
// in memory. Directory creation/deletion and publication belong to the caller.
class FileAccess {
  public:
    virtual ~FileAccess() = default;
    virtual StatusOr<std::unique_ptr<WritableFile>>
    create_new(const std::filesystem::path& path) = 0;
    virtual StatusOr<std::unique_ptr<MappedFile>>
    open_readonly(const std::filesystem::path& path) = 0;
};

struct SegmentWriteInput {
    PostingDataView postings;
    routing::HierarchyView hierarchy;
    std::span<const Blob> metadata;
};

struct SegmentWriteOptions {
    SegmentId id = 0;
    std::uint32_t level = 0;
    Config config;
};

// The directory is an unpublished caller-provided staging directory.
// Validates before creating files, verifies full CRCs after each write,
// then syncs/closes manifest.json last. Errors leave cleanup to LSM.
[[nodiscard]] Status write_segment(const std::filesystem::path& directory,
                                   const SegmentWriteInput& input,
                                   const SegmentWriteOptions& options, FileAccess& files);
[[nodiscard]] StatusOr<std::shared_ptr<const Segment>>
open_segment(const std::filesystem::path& directory, FileAccess& files);

// Full-file integrity scan, deliberately separate from open_segment.
[[nodiscard]] Status verify_segment_files(const std::filesystem::path& directory,
                                          FileAccess& files);

// Production adapters; implementations call the shared platform-backed factories.
[[nodiscard]] Status write_segment(const std::filesystem::path& directory,
                                   const SegmentWriteInput& input,
                                   const SegmentWriteOptions& options);
[[nodiscard]] StatusOr<std::shared_ptr<const Segment>>
open_segment(const std::filesystem::path& directory);

} // namespace vdb::segment_io
