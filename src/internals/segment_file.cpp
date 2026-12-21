#include "segment_file.hpp"
#include "binary_encoding.hpp"

#include <algorithm>
#include <array>
#include <limits>

namespace vdb::segment_io {
namespace {

constexpr std::size_t header_size = 64;
constexpr std::array magic{std::byte{'V'}, std::byte{'0'}, std::byte{'I'}, std::byte{'D'},
                           std::byte{'B'}, std::byte{'S'}, std::byte{'E'}, std::byte{'G'}};

bool valid_kind(FileKind kind) {
    const auto value = static_cast<std::uint32_t>(kind);
    return value >= static_cast<std::uint32_t>(FileKind::vectors) &&
           value <= static_cast<std::uint32_t>(FileKind::metadata_rows);
}

} // namespace

StatusOr<WrittenFileInfo> write_binary_file(WritableFile& file, FileInfo info,
                                            std::span<const Blob> chunks) {
    // Preserve the original error if closing also fails.
    const auto finish_error = [&file](Status status) -> StatusOr<WrittenFileInfo> {
        const auto close_status = file.close();
        (void)close_status;
        return status;
    };
    if (!valid_kind(info.kind)) {
        return finish_error({StatusCode::invalid_argument, "unknown binary file kind"});
    }
    std::uint64_t payload_size = 0;
    for (const auto chunk : chunks) {
        if (chunk.size() > std::numeric_limits<std::uint64_t>::max() - header_size - payload_size) {
            return finish_error({StatusCode::invalid_argument, "binary file size overflow"});
        }
        payload_size += chunk.size();
    }

    std::array<std::byte, header_size> header{};
    std::copy(magic.begin(), magic.end(), header.begin());
    auto bytes = std::span(header);
    // Fixed-size slices make all these encoding calls infallible by construction.
    const auto put32 = [&](std::size_t offset, std::uint32_t value) {
        return binary::write_u32(bytes.subspan(offset, 4), value);
    };
    const auto put64 = [&](std::size_t offset, std::uint64_t value) {
        return binary::write_u64(bytes.subspan(offset, 8), value);
    };
    for (const auto& status :
         {put32(8, 1), put32(12, static_cast<std::uint32_t>(info.kind)), put64(16, header_size),
          put64(24, payload_size), put64(32, info.count), put64(40, info.auxiliary_count)}) {
        if (!status.ok()) {
            return finish_error(status);
        }
    }
    auto status = put32(56, binary::crc32c(header));
    if (!status.ok()) {
        return finish_error(status);
    }
    status = file.append(header);
    if (!status.ok()) {
        return finish_error(status);
    }
    auto crc = binary::crc32c(header);
    for (const auto chunk : chunks) {
        if (chunk.empty()) {
            continue;
        }
        status = file.append(chunk);
        if (!status.ok()) {
            return finish_error(status);
        }
        crc = binary::crc32c(chunk, crc);
    }
    status = file.sync();
    if (!status.ok()) {
        return finish_error(status);
    }
    status = file.close();
    if (!status.ok()) {
        return status;
    }
    return WrittenFileInfo{header_size + payload_size, crc};
}

StatusOr<BinaryFileView> read_binary_file(const MappedFile& mapping, FileKind expected_kind) {
    const auto bytes = mapping.bytes();
    const auto corrupt = [](const char* message) -> StatusOr<BinaryFileView> {
        return Status(StatusCode::corrupt_data, message);
    };
    if (bytes.size() < header_size) {
        return corrupt("truncated binary file header");
    }
    if (!std::equal(magic.begin(), magic.end(), bytes.begin())) {
        return corrupt("invalid binary file magic");
    }
    std::array<std::byte, header_size> header{};
    std::copy_n(bytes.begin(), header_size, header.begin());
    const auto stored_crc = binary::read_u32(bytes.subspan(56, 4)).value();
    std::fill_n(header.begin() + 56, 4, std::byte{0});
    if (binary::crc32c(header) != stored_crc) {
        return corrupt("binary file header CRC mismatch");
    }
    // All accesses below are within the already checked 64-byte header.
    const auto u32 = [&](std::size_t offset) {
        return binary::read_u32(bytes.subspan(offset, 4)).value();
    };
    const auto u64 = [&](std::size_t offset) {
        return binary::read_u64(bytes.subspan(offset, 8)).value();
    };
    if (u32(8) != 1) {
        return Status(StatusCode::failed_precondition, "unsupported binary file version");
    }
    if (!valid_kind(expected_kind)) {
        return Status(StatusCode::invalid_argument, "unknown expected binary file kind");
    }
    if (u32(12) != static_cast<std::uint32_t>(expected_kind) || u64(16) != header_size ||
        u64(48) != 0 || u32(60) != 0) {
        return corrupt("invalid binary file kind, header size, or reserved bytes");
    }
    if (u64(24) != bytes.size() - header_size) {
        return corrupt("binary file size mismatch");
    }
    return BinaryFileView{{expected_kind, u64(32), u64(40)}, bytes.subspan(header_size)};
}

Status verify_file_crc(const MappedFile& mapping, std::uint32_t expected) {
    if (binary::crc32c(mapping.bytes()) != expected) {
        return {StatusCode::corrupt_data, "binary file CRC mismatch"};
    }
    return {};
}

} // namespace vdb::segment_io
