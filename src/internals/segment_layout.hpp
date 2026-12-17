#pragma once

#include "segment_file.hpp"
#include "segment_io.hpp"

#include <vector>

namespace vdb::segment_io {

// File-specific sections for the proposed version-1 layout.
// Every section begins at a multiple of 64 bytes from the file start.
// Vectors/IDs/owned rows/owned offsets each have one section.
// Overlap has offsets, rows, then distances; centroids has values, then radii.
struct EncodedCoreFile {
    FileInfo info;
    std::vector<std::byte> payload;
};

struct CoreShape {
    std::uint64_t rows;
    std::uint64_t postings;
    std::uint32_t dimension;
    std::uint32_t padded_dimension;
};

// Borrows encoded sections, with no copying or typed reinterpretation of mmap bytes.
// Section values can be decoded with binary::read_u32/u64/f32.
struct CoreFileSections {
    Blob primary;
    Blob secondary;
    Blob tertiary;
};

// One file at a time bounds temporary encoding memory. Allocation may throw.
[[nodiscard]] StatusOr<EncodedCoreFile> encode_core_file(const PostingDataView& input,
                                                         FileKind kind);
[[nodiscard]] StatusOr<WrittenFileInfo>
write_core_file(WritableFile& file, const PostingDataView& input, FileKind kind);

// Shape comes from the segment manifest. Checks sizes, counts and CSR offsets;
// does not scan rows, vector data, centroid values, or distances at open.
[[nodiscard]] StatusOr<CoreFileSections> read_core_sections(BinaryFileView file,
                                                            const CoreShape& shape);

} // namespace vdb::segment_io
