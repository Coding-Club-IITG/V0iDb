#include "segment_aux.hpp"
#include "binary_encoding.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <type_traits>

namespace vdb::segment_io {
namespace {

Status bad(const char* message) {
    return {StatusCode::invalid_argument, message};
}
Status corrupt(const char* message) {
    return {StatusCode::corrupt_data, message};
}

class Buffer {
  public:
    std::vector<std::byte> bytes;
    void align() { bytes.resize((bytes.size() + 63) & ~std::size_t{63}, std::byte{0}); }
    std::uint64_t u64(std::uint64_t value) {
        const auto at = bytes.size();
        bytes.resize(at + 8);
        const auto status = binary::write_u64(std::span(bytes).subspan(at, 8), value);
        (void)status;
        return at;
    }
    template <typename T> std::uint64_t array(std::span<const T> values) {
        align();
        const auto at = bytes.size();
        for (const auto value : values) {
            const auto offset = bytes.size();
            bytes.resize(offset + sizeof(T));
            auto slot = std::span(bytes).subspan(offset, sizeof(T));
            Status status;
            if constexpr (std::is_same_v<T, float>) {
                status = binary::write_f32(slot, value);
            } else if constexpr (sizeof(T) == 8) {
                status = binary::write_u64(slot, value);
            } else {
                status = binary::write_u32(slot, value);
            }
            (void)status;
        }
        return at;
    }
};

struct CsrBounds {
    std::uint64_t lists;
    std::uint64_t entries;
};

Status validate_children(CsrView<NodeId> csr, CsrBounds bounds, bool owned) {
    const auto parents = bounds.lists;
    const auto children = bounds.entries;
    if (csr.offsets.size() != parents + 1 || csr.offsets.front() != 0 ||
        csr.offsets.back() != csr.entries.size()) {
        return bad("invalid hierarchy CSR shape");
    }
    std::vector<bool> seen(owned ? children : 0, false);
    for (std::size_t row = 0; row < parents; ++row) {
        const auto first = csr.offsets[row];
        const auto last = csr.offsets[row + 1];
        if (last < first || last > csr.entries.size() || (owned && first == last)) {
            return bad("invalid hierarchy CSR offsets or empty owned node");
        }
        for (auto i = first; i < last; ++i) {
            const auto child = csr.entries[static_cast<std::size_t>(i)];
            if (child >= children || (i > first && child <= csr.entries[i - 1])) {
                return bad("hierarchy children must be sorted, unique and in range");
            }
            if (owned) {
                if (seen[child]) {
                    return bad("hierarchy child has multiple owners");
                }
                seen[child] = true;
            }
        }
    }
    if (owned && std::find(seen.begin(), seen.end(), false) != seen.end()) {
        return bad("hierarchy child has no owner");
    }
    return {};
}

Status check_encoded_offsets(Blob offsets, CsrBounds bounds, bool nonempty) {
    const auto count = bounds.lists;
    const auto entries = bounds.entries;
    if (count >= std::numeric_limits<std::size_t>::max() / 8 || offsets.size() != (count + 1) * 8) {
        return corrupt("invalid auxiliary CSR size");
    }
    std::uint64_t previous = 0;
    for (std::size_t i = 0; i < offsets.size(); i += 8) {
        const auto value = binary::read_u64(offsets.subspan(i, 8)).value();
        if ((i == 0 && value != 0) || value < previous || value > entries ||
            (i != 0 && nonempty && value == previous)) {
            return corrupt("invalid auxiliary CSR offset");
        }
        previous = value;
    }
    return previous == entries ? Status{} : corrupt("invalid auxiliary CSR sentinel");
}

} // namespace

StatusOr<EncodedCoreFile> encode_hierarchy(routing::HierarchyView hierarchy, CentroidBlock leaves) {
    const auto levels = hierarchy.levels;
    if (levels.empty() || leaves.rows == 0 || leaves.rows > std::numeric_limits<RowId>::max() ||
        leaves.dimension == 0 || leaves.dimension > max_dimension ||
        leaves.stride != (leaves.dimension + 31) / 32 * 32 ||
        leaves.data.size() % leaves.stride != 0 ||
        leaves.data.size() / leaves.stride != leaves.rows || levels.back().centroids.rows != 1) {
        return bad("hierarchy must have leaves and end in one root");
    }
    const auto& base = levels.front();
    if (base.centroids.data.data() != leaves.data.data() ||
        base.centroids.data.size() != leaves.data.size() || base.centroids.rows != leaves.rows ||
        base.centroids.dimension != leaves.dimension || base.centroids.stride != leaves.stride ||
        !base.owned_children.entries.empty() || !base.overlap_children.entries.empty()) {
        return bad("hierarchy level zero must reuse leaf centroids and have no children");
    }
    for (const auto offset : base.owned_children.offsets) {
        if (offset != 0) {
            return bad("leaf child offsets must be zero");
        }
    }
    for (const auto offset : base.overlap_children.offsets) {
        if (offset != 0) {
            return bad("leaf overlap offsets must be zero");
        }
    }
    Buffer out;
    if (levels.size() - 1 > out.bytes.max_size() / 64) {
        return bad("hierarchy level directory too large");
    }
    out.bytes.resize((levels.size() - 1) * 64, std::byte{0});
    for (std::size_t i = 1; i < levels.size(); ++i) {
        const auto& level = levels[i];
        const auto nodes = level.centroids.rows;
        const auto children = levels[i - 1].centroids.rows;
        if (nodes == 0 || nodes > children || level.centroids.dimension != leaves.dimension ||
            level.centroids.stride != leaves.stride ||
            level.centroids.data.size() % leaves.stride != 0 ||
            level.centroids.data.size() / leaves.stride != nodes) {
            return bad("invalid upper hierarchy centroid shape");
        }
        for (std::size_t value = 0; value < level.centroids.data.size(); ++value) {
            const auto x = level.centroids.data[value];
            if (!std::isfinite(x) || (value % leaves.stride >= leaves.dimension &&
                                      std::bit_cast<std::uint32_t>(x) != 0)) {
                return bad("upper centroids must be finite with zero padding");
            }
        }
        const CsrBounds child_bounds{.lists = nodes, .entries = children};
        auto status = validate_children(level.owned_children, child_bounds, true);
        if (!status.ok()) {
            return status;
        }
        status = validate_children(level.overlap_children, child_bounds, false);
        if (!status.ok()) {
            return status;
        }
        for (std::size_t p = 0; p < nodes; ++p) {
            auto owned = level.owned_children.offsets[p];
            const auto end = level.owned_children.offsets[p + 1];
            for (auto j = level.overlap_children.offsets[p];
                 j < level.overlap_children.offsets[p + 1]; ++j) {
                const auto child = level.overlap_children.entries[j];
                while (owned < end && level.owned_children.entries[owned] < child) {
                    ++owned;
                }
                if (owned < end && level.owned_children.entries[owned] == child) {
                    return bad("routing overlap contains an owned child");
                }
            }
        }
        const std::array<std::uint64_t, 8> record{nodes,
                                                  level.owned_children.entries.size(),
                                                  level.overlap_children.entries.size(),
                                                  out.array(level.centroids.data),
                                                  out.array(level.owned_children.offsets),
                                                  out.array(level.owned_children.entries),
                                                  out.array(level.overlap_children.offsets),
                                                  out.array(level.overlap_children.entries)};
        for (std::size_t field = 0; field < record.size(); ++field) {
            const auto written = binary::write_u64(
                std::span(out.bytes).subspan((i - 1) * 64 + field * 8, 8), record[field]);
            (void)written;
        }
    }
    return EncodedCoreFile{{FileKind::hierarchy, levels.size(), leaves.rows}, std::move(out.bytes)};
}

StatusOr<std::vector<HierarchySections>>
read_hierarchy_sections(BinaryFileView file, const CoreShape& shape,
                        std::span<const std::uint64_t> counts) {
    if (file.info.kind != FileKind::hierarchy || counts.empty() ||
        counts.front() != shape.postings || counts.back() != 1 ||
        file.info.count != counts.size() || file.info.auxiliary_count != shape.postings ||
        counts.size() - 1 > file.payload.size() / 64 || shape.padded_dimension == 0) {
        return corrupt("invalid hierarchy header or level counts");
    }
    std::size_t cursor = (counts.size() - 1) * 64;
    std::vector<HierarchySections> result;
    result.push_back({shape.postings, {}, {}, {}, {}, {}});
    for (std::size_t i = 1; i < counts.size(); ++i) {
        std::array<std::uint64_t, 8> r{};
        for (std::size_t j = 0; j < r.size(); ++j) {
            r[j] = binary::read_u64(file.payload.subspan((i - 1) * 64 + j * 8, 8)).value();
        }
        if (r[0] != counts[i] || r[0] == 0 || r[0] > counts[i - 1] || r[1] != counts[i - 1]) {
            return corrupt("invalid hierarchy level shape");
        }
        struct Section {
            std::uint64_t offset;
            std::uint64_t count;
            std::uint64_t width;
        };
        const auto take = [&](Section section) -> StatusOr<Blob> {
            const auto [offset, count, width] = section;
            if (cursor > std::numeric_limits<std::size_t>::max() - 63 ||
                count > std::numeric_limits<std::size_t>::max() / width) {
                return corrupt("hierarchy section overflow");
            }
            const auto aligned = (cursor + 63) & ~std::size_t{63};
            const auto size = static_cast<std::size_t>(count * width);
            if (offset != aligned || offset > file.payload.size() ||
                size > file.payload.size() - offset) {
                return corrupt("invalid hierarchy section location");
            }
            cursor = aligned + size;
            return file.payload.subspan(aligned, size);
        };
        auto centroids = take(
            {.offset = r[3], .count = r[0], .width = std::uint64_t{shape.padded_dimension} * 4});
        if (!centroids.ok()) {
            return centroids.status();
        }
        auto owned_offsets = take({.offset = r[4], .count = r[0] + 1, .width = 8});
        if (!owned_offsets.ok()) {
            return owned_offsets.status();
        }
        auto owned = take({.offset = r[5], .count = r[1], .width = 4});
        if (!owned.ok()) {
            return owned.status();
        }
        auto overlap_offsets = take({.offset = r[6], .count = r[0] + 1, .width = 8});
        if (!overlap_offsets.ok()) {
            return overlap_offsets.status();
        }
        auto overlap = take({.offset = r[7], .count = r[2], .width = 4});
        if (!overlap.ok()) {
            return overlap.status();
        }
        auto status =
            check_encoded_offsets(owned_offsets.value(), {.lists = r[0], .entries = r[1]}, true);
        if (!status.ok()) {
            return status;
        }
        status =
            check_encoded_offsets(overlap_offsets.value(), {.lists = r[0], .entries = r[2]}, false);
        if (!status.ok()) {
            return status;
        }
        result.push_back({r[0], centroids.value(), owned_offsets.value(), owned.value(),
                          overlap_offsets.value(), overlap.value()});
    }
    if (cursor != file.payload.size()) {
        return corrupt("trailing hierarchy data");
    }
    return result;
}

StatusOr<EncodedMetadata> encode_metadata(std::uint64_t rows, std::span<const Blob> metadata,
                                          std::size_t cap) {
    if (rows == 0 || rows > std::numeric_limits<RowId>::max() ||
        (!metadata.empty() && metadata.size() != rows)) {
        return bad("invalid metadata row count");
    }
    std::uint64_t populated = 0;
    std::size_t total = 0;
    for (const auto blob : metadata) {
        if (blob.size() > cap || blob.size() > std::numeric_limits<std::size_t>::max() - total) {
            return bad("metadata size cap or total size exceeded");
        }
        total += blob.size();
        populated += !blob.empty();
    }
    EncodedMetadata result;
    result.populated = populated;
    if (populated == 0) {
        return result;
    }
    const bool dense = populated >= rows - populated;
    result.mode = dense ? MetadataEncoding::dense : MetadataEncoding::sparse;
    Buffer offsets;
    Buffer row_ids;
    std::vector<std::byte> bytes;
    bytes.reserve(total);
    offsets.u64(0);
    for (std::size_t row = 0; row < metadata.size(); ++row) {
        const auto blob = metadata[row];
        if (!blob.empty()) {
            bytes.insert(bytes.end(), blob.begin(), blob.end());
        }
        if (dense || !blob.empty()) {
            offsets.u64(bytes.size());
            if (!dense) {
                const auto at = row_ids.bytes.size();
                row_ids.bytes.resize(at + 4);
                const auto status = binary::write_u32(std::span(row_ids.bytes).subspan(at, 4),
                                                      static_cast<RowId>(row));
                (void)status;
            }
        }
    }
    result.files.push_back({{FileKind::metadata_bytes, rows, populated}, std::move(bytes)});
    result.files.push_back(
        {{FileKind::metadata_offsets, dense ? rows : populated, total}, std::move(offsets.bytes)});
    if (!dense) {
        result.files.push_back(
            {{FileKind::metadata_rows, populated, rows}, std::move(row_ids.bytes)});
    }
    return result;
}

Status validate_metadata_sections(MetadataEncoding mode, std::uint64_t rows,
                                  std::uint64_t populated, Blob bytes, Blob offsets,
                                  Blob sparse_rows, std::size_t cap) {
    if (mode == MetadataEncoding::none) {
        return populated == 0 && bytes.empty() && offsets.empty() && sparse_rows.empty()
                   ? Status{}
                   : corrupt("NONE metadata has data files");
    }
    if ((mode != MetadataEncoding::dense && mode != MetadataEncoding::sparse) || populated == 0 ||
        populated > rows || (mode == MetadataEncoding::dense) != (populated >= rows - populated)) {
        return corrupt("invalid metadata density or encoding");
    }
    const bool dense = mode == MetadataEncoding::dense;
    auto status = check_encoded_offsets(
        offsets, {.lists = dense ? rows : populated, .entries = bytes.size()}, !dense);
    if (!status.ok()) {
        return status;
    }
    if ((dense && !sparse_rows.empty()) ||
        (!dense && (populated > std::numeric_limits<std::size_t>::max() / 4 ||
                    sparse_rows.size() != populated * 4))) {
        return corrupt("invalid sparse metadata row array");
    }
    std::uint64_t nonempty = 0;
    for (std::size_t i = 8; i < offsets.size(); i += 8) {
        const auto first = binary::read_u64(offsets.subspan(i - 8, 8)).value();
        const auto last = binary::read_u64(offsets.subspan(i, 8)).value();
        if (last - first > cap) {
            return corrupt("metadata exceeds size cap");
        }
        nonempty += last != first;
    }
    if (nonempty != populated) {
        return corrupt("metadata population count mismatch");
    }
    RowId previous = 0;
    for (std::size_t i = 0; i < sparse_rows.size(); i += 4) {
        const auto row = binary::read_u32(sparse_rows.subspan(i, 4)).value();
        if (row >= rows || (i != 0 && row <= previous)) {
            return corrupt("invalid sparse metadata row order");
        }
        previous = row;
    }
    return {};
}

} // namespace vdb::segment_io
