#include "segment_layout.hpp"
#include "binary_encoding.hpp"

#include <algorithm>
#include <limits>
#include <type_traits>

namespace vdb::segment_io {
namespace {

bool multiply(std::uint64_t count, std::uint64_t width, std::size_t& result) {
    if (count > std::numeric_limits<std::size_t>::max() / width) {
        return false;
    }
    result = static_cast<std::size_t>(count * width);
    return true;
}

bool align64(std::size_t size, std::size_t& result) {
    if (size > std::numeric_limits<std::size_t>::max() - 63) {
        return false;
    }
    result = (size + 63) & ~std::size_t{63};
    return true;
}

bool add(std::size_t a, std::size_t b, std::size_t& result) {
    if (b > std::numeric_limits<std::size_t>::max() - a) {
        return false;
    }
    result = a + b;
    return true;
}

struct Layout {
    std::size_t first = 0;
    std::size_t second_start = 0;
    std::size_t second = 0;
    std::size_t third_start = 0;
    std::size_t third = 0;
    std::size_t total = 0;
};

StatusOr<Layout> layout(FileInfo info, const CoreShape& shape) {
    const auto bad = []() -> StatusOr<Layout> {
        return Status{StatusCode::corrupt_data, "inconsistent core file shape or size"};
    };
    if (shape.rows == 0 || shape.rows > std::numeric_limits<RowId>::max() || shape.postings == 0 ||
        shape.postings > shape.rows || shape.dimension == 0 || shape.dimension > max_dimension ||
        shape.padded_dimension != (shape.dimension + 31) / 32 * 32) {
        return bad();
    }
    Layout out;
    switch (info.kind) {
    case FileKind::vectors:
        if (info.count != shape.rows || info.auxiliary_count != shape.padded_dimension ||
            !multiply(shape.rows, shape.padded_dimension, out.first)) {
            return bad();
        }
        break;
    case FileKind::ids:
        if (info.count != shape.rows || info.auxiliary_count != 0 ||
            !multiply(shape.rows, 8, out.first)) {
            return bad();
        }
        break;
    case FileKind::owned_rows:
        if (info.count != shape.rows || info.auxiliary_count != 0 ||
            !multiply(shape.rows, 4, out.first)) {
            return bad();
        }
        break;
    case FileKind::owned_offsets:
        if (info.count != shape.postings || info.auxiliary_count != shape.rows ||
            !multiply(shape.postings + 1, 8, out.first)) {
            return bad();
        }
        break;
    case FileKind::centroids:
        if (info.count != shape.postings || info.auxiliary_count != shape.padded_dimension ||
            !multiply(shape.postings, std::uint64_t{shape.padded_dimension} * 4, out.first) ||
            !multiply(shape.postings, 4, out.second)) {
            return bad();
        }
        break;
    case FileKind::overlap:
        if (info.count != shape.postings || !multiply(shape.postings + 1, 8, out.first) ||
            !multiply(info.auxiliary_count, 4, out.second)) {
            return bad();
        }
        out.third = out.second;
        break;
    default:
        return Status{StatusCode::invalid_argument, "not a core posting file kind"};
    }
    out.total = out.first;
    // Empty overlap still has aligned (empty) row/distance sections.
    if (info.kind == FileKind::overlap || info.kind == FileKind::centroids) {
        if (!align64(out.first, out.second_start) ||
            !add(out.second_start, out.second, out.total)) {
            return bad();
        }
    }
    if (info.kind == FileKind::overlap) {
        if (!align64(out.total, out.third_start) || !add(out.third_start, out.third, out.total)) {
            return bad();
        }
    }
    return out;
}

template <typename T> Status encode_values(std::span<std::byte> out, std::span<const T> values) {
    constexpr std::size_t width = sizeof(T);
    for (std::size_t i = 0; i < values.size(); ++i) {
        auto slot = out.subspan(i * width, width);
        Status status;
        if constexpr (std::is_same_v<T, float>) {
            status = binary::write_f32(slot, values[i]);
        } else if constexpr (width == 8) {
            status = binary::write_u64(slot, values[i]);
        } else {
            status = binary::write_u32(slot, values[i]);
        }
        if (!status.ok()) {
            return status;
        }
    }
    return {};
}

Status check_offsets(Blob bytes, std::uint64_t final, bool nonempty) {
    std::uint64_t previous = 0;
    for (std::size_t offset = 0; offset < bytes.size(); offset += 8) {
        const auto value = binary::read_u64(bytes.subspan(offset, 8)).value();
        if ((offset == 0 && value != 0) || value < previous || value > final ||
            (offset != 0 && nonempty && value == previous)) {
            return {StatusCode::corrupt_data, "invalid core CSR offsets"};
        }
        previous = value;
    }
    if (previous != final) {
        return {StatusCode::corrupt_data, "invalid final core CSR offset"};
    }
    return {};
}

} // namespace

StatusOr<EncodedCoreFile> encode_core_file(const PostingDataView& input, FileKind kind) {
    const auto valid = validate_postings(input);
    if (!valid.ok()) {
        return valid;
    }
    FileInfo info{kind, 0, 0};
    switch (kind) {
    case FileKind::vectors:
        info.count = input.vectors.rows;
        info.auxiliary_count = input.vectors.stride;
        break;
    case FileKind::ids:
    case FileKind::owned_rows:
        info.count = input.vectors.rows;
        break;
    case FileKind::owned_offsets:
        info.count = input.centroids.rows;
        info.auxiliary_count = input.vectors.rows;
        break;
    case FileKind::overlap:
        info.count = input.centroids.rows;
        info.auxiliary_count = input.overlap_rows.entries.size();
        break;
    case FileKind::centroids:
        info.count = input.centroids.rows;
        info.auxiliary_count = input.centroids.stride;
        break;
    default:
        return Status{StatusCode::invalid_argument, "not a core posting file kind"};
    }
    const CoreShape shape{input.vectors.rows, input.centroids.rows, input.vectors.dimension,
                          input.vectors.stride};
    auto sizes = layout(info, shape);
    if (!sizes.ok()) {
        return sizes.status();
    }
    const auto parts = sizes.value();
    EncodedCoreFile output{info, std::vector<std::byte>(parts.total, std::byte{0})};
    auto bytes = std::span(output.payload);
    Status status;
    switch (kind) {
    case FileKind::vectors:
        std::transform(input.vectors.data.begin(), input.vectors.data.end(), bytes.begin(),
                       [](std::uint8_t value) { return static_cast<std::byte>(value); });
        break;
    case FileKind::ids:
        status = encode_values(bytes, input.ids);
        break;
    case FileKind::owned_rows:
        status = encode_values(bytes, input.owned.entries);
        break;
    case FileKind::owned_offsets:
        status = encode_values(bytes, input.owned.offsets);
        break;
    case FileKind::centroids:
        status = encode_values(bytes.first(parts.first), input.centroids.data);
        if (status.ok()) {
            status = encode_values(bytes.subspan(parts.second_start, parts.second), input.radii);
        }
        break;
    case FileKind::overlap:
        status = encode_values(bytes.first(parts.first), input.overlap_rows.offsets);
        if (status.ok()) {
            status = encode_values(bytes.subspan(parts.second_start, parts.second),
                                   input.overlap_rows.entries);
        }
        if (status.ok()) {
            status = encode_values(bytes.subspan(parts.third_start, parts.third),
                                   input.overlap_distances);
        }
        break;
    default:
        break; // Unsupported kinds returned above.
    }
    if (!status.ok()) {
        return status;
    }
    return output;
}

StatusOr<WrittenFileInfo> write_core_file(WritableFile& file, const PostingDataView& input,
                                          FileKind kind) {
    auto encoded = encode_core_file(input, kind);
    if (!encoded.ok()) {
        const auto closed = file.close();
        (void)closed;
        return encoded.status();
    }
    const Blob payload(encoded.value().payload);
    return write_binary_file(file, encoded.value().info, std::span<const Blob>(&payload, 1));
}

StatusOr<CoreFileSections> read_core_sections(BinaryFileView file, const CoreShape& shape) {
    auto sizes = layout(file.info, shape);
    if (!sizes.ok()) {
        return sizes.status();
    }
    const auto parts = sizes.value();
    if (file.payload.size() != parts.total) {
        return Status{StatusCode::corrupt_data, "core payload size mismatch"};
    }
    CoreFileSections out{file.payload.first(parts.first), {}, {}};
    if (file.info.kind == FileKind::centroids || file.info.kind == FileKind::overlap) {
        out.secondary = file.payload.subspan(parts.second_start, parts.second);
    }
    if (file.info.kind == FileKind::overlap) {
        out.tertiary = file.payload.subspan(parts.third_start, parts.third);
    }
    if (file.info.kind == FileKind::owned_offsets || file.info.kind == FileKind::overlap) {
        auto status = check_offsets(out.primary, file.info.auxiliary_count,
                                    file.info.kind == FileKind::owned_offsets);
        if (!status.ok()) {
            return status;
        }
    }
    return out;
}

} // namespace vdb::segment_io
