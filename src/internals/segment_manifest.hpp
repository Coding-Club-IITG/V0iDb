#pragma once

#include "segment_aux.hpp"
#include "vdb/config.hpp"

#include <string>
#include <string_view>

namespace vdb::segment_io {

struct ManifestFile {
    FileKind kind;
    WrittenFileInfo integrity;
};

struct SegmentManifest {
    SegmentId id = 0;
    std::uint32_t level = 0;
    CoreShape shape{};
    Config config;
    bool rows_clustered = false;
    MetadataEncoding metadata_mode = MetadataEncoding::none;
    std::uint64_t metadata_populated = 0;
    std::vector<std::uint64_t> hierarchy_nodes;
    std::vector<ManifestFile> files;
};

[[nodiscard]] std::string_view file_name(FileKind kind) noexcept;
[[nodiscard]] StatusOr<std::string> encode_manifest(const SegmentManifest& manifest);
[[nodiscard]] StatusOr<SegmentManifest> decode_manifest(std::string_view json);

} // namespace vdb::segment_io
