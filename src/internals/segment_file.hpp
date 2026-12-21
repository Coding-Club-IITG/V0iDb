#pragma once

#include "vdb/storage.hpp"

#include <cstdint>
#include <span>

namespace vdb::segment_io {

// Provisional version-1 common binary envelope, pending team format review.
// 64-byte header: magic[8], version:u32, kind:u32, header_size:u64,
// payload_size:u64, count:u64, auxiliary_count:u64, reserved:u64,
// header_crc32c:u32, reserved:u32. Numbers are little-endian.
// Header CRC covers all 64 bytes with bytes 56..59 zeroed.
// Payload starts at byte 64; callers encode its file-specific sections.
enum class FileKind : std::uint32_t {
    vectors = 1,
    ids,
    owned_offsets,
    owned_rows,
    overlap,
    centroids,
    hierarchy,
    metadata_bytes,
    metadata_offsets,
    metadata_rows
};

struct FileInfo {
    FileKind kind;
    std::uint64_t count = 0;
    std::uint64_t auxiliary_count = 0;
};

struct WrittenFileInfo {
    std::uint64_t size = 0;
    std::uint32_t crc32c = 0;
};

// The caller supplies a newly created sequential file and encoded payload chunks.
// Always attempts close, including after an append/sync error. Never deletes files.
// The returned CRC describes bytes submitted; post-write verification is separate.
[[nodiscard]] StatusOr<WrittenFileInfo> write_binary_file(WritableFile& file, FileInfo info,
                                                          std::span<const Blob> payload_chunks);

struct BinaryFileView {
    FileInfo info;
    Blob payload;
};

// Validates the envelope, header CRC and exact size, without scanning the payload.
// The mapping owner must remain alive while the returned view is used.
[[nodiscard]] StatusOr<BinaryFileView> read_binary_file(const MappedFile& mapping,
                                                        FileKind expected_kind);

// Used after writing and by audit, not during lazy open.
[[nodiscard]] Status verify_file_crc(const MappedFile& mapping, std::uint32_t expected);

} // namespace vdb::segment_io
