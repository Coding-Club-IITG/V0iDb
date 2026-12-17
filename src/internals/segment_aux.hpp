#pragma once

#include "segment_layout.hpp"

namespace vdb::segment_io {

struct HierarchySections {
    std::uint64_t nodes;
    Blob centroids;
    Blob owned_offsets;
    Blob owned_rows;
    Blob overlap_offsets;
    Blob overlap_rows;
};

// Level 0 aliases the leaf centroids and has no children. Each upper level uses
// a 64-byte directory record followed by aligned numeric sections.
[[nodiscard]] StatusOr<EncodedCoreFile> encode_hierarchy(routing::HierarchyView hierarchy,
                                                         CentroidBlock leaves);
[[nodiscard]] StatusOr<std::vector<HierarchySections>>
read_hierarchy_sections(BinaryFileView file, const CoreShape& shape,
                        std::span<const std::uint64_t> level_counts);

struct EncodedMetadata {
    MetadataEncoding mode = MetadataEncoding::none;
    std::uint64_t populated = 0;
    std::vector<EncodedCoreFile> files;
};

// Input is empty, or one blob per row. NONE emits no files.
[[nodiscard]] StatusOr<EncodedMetadata>
encode_metadata(std::uint64_t rows, std::span<const Blob> metadata, std::size_t cap);
[[nodiscard]] Status validate_metadata_sections(MetadataEncoding mode, std::uint64_t rows,
                                                std::uint64_t populated, Blob bytes, Blob offsets,
                                                Blob sparse_rows, std::size_t cap);

} // namespace vdb::segment_io
