#include "internals/vector_store.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <utility>

namespace vdb::internals {

namespace {

constexpr std::size_t kHeaderCrcCoveredBytes = 32U;
constexpr std::size_t kSegmentFileHeaderBytes = 64U;
constexpr std::uint32_t kSegmentFileVersion = 1U;
constexpr std::uint32_t kSegmentIdsFileKind = 2U;
constexpr std::array<std::byte, 8> kSegmentFileMagic{std::byte{'V'}, std::byte{'0'}, std::byte{'I'},
                                                     std::byte{'D'}, std::byte{'B'}, std::byte{'S'},
                                                     std::byte{'E'}, std::byte{'G'}};

std::uint32_t compute_header_crc32c(const VecStoreHeader& header) noexcept {
    std::array<std::byte, kHeaderCrcCoveredBytes> raw{};
    std::memcpy(raw.data(), &header, kHeaderCrcCoveredBytes);
    return vdb::binary::crc32c(raw);
}

Status validate_and_bind_ids_file(const MappedFile& ids_file, std::uint32_t expected_rows,
                                  std::span<const VecId>& out_ids) {
    if constexpr (std::endian::native != std::endian::little) {
        return Status(StatusCode::unimplemented,
                      "Zero-copy base.ids mapping requires little-endian host");
    }
    const Blob bytes = ids_file.bytes();
    if (bytes.size() < kSegmentFileHeaderBytes) {
        return Status(StatusCode::corrupt_data, "base.ids file smaller than 64-byte header");
    }
    if (!std::equal(kSegmentFileMagic.begin(), kSegmentFileMagic.end(), bytes.begin())) {
        return Status(StatusCode::corrupt_data, "Invalid base.ids magic bytes");
    }

    std::array<std::byte, kSegmentFileHeaderBytes> header_copy{};
    std::copy_n(bytes.begin(), kSegmentFileHeaderBytes, header_copy.begin());
    const auto stored_crc = vdb::binary::read_u32(bytes.subspan(56U, 4U)).value();
    std::fill_n(header_copy.begin() + 56, 4, std::byte{0});
    if (vdb::binary::crc32c(header_copy) != stored_crc) {
        return Status(StatusCode::corrupt_data, "base.ids header CRC-32C mismatch");
    }

    const auto version = vdb::binary::read_u32(bytes.subspan(8U, 4U)).value();
    const auto kind = vdb::binary::read_u32(bytes.subspan(12U, 4U)).value();
    const auto hdr_size = vdb::binary::read_u64(bytes.subspan(16U, 8U)).value();
    const auto payload_size = vdb::binary::read_u64(bytes.subspan(24U, 8U)).value();
    const auto count = vdb::binary::read_u64(bytes.subspan(32U, 8U)).value();
    const auto aux_count = vdb::binary::read_u64(bytes.subspan(40U, 8U)).value();
    const auto reserved1 = vdb::binary::read_u64(bytes.subspan(48U, 8U)).value();
    const auto reserved2 = vdb::binary::read_u32(bytes.subspan(60U, 4U)).value();

    if (version != kSegmentFileVersion) {
        return Status(StatusCode::failed_precondition, "Unsupported base.ids format version");
    }
    if (kind != kSegmentIdsFileKind || hdr_size != kSegmentFileHeaderBytes || aux_count != 0U ||
        reserved1 != 0U || reserved2 != 0U) {
        return Status(StatusCode::corrupt_data, "Invalid base.ids header fields");
    }
    if (count != static_cast<std::uint64_t>(expected_rows)) {
        return Status(StatusCode::corrupt_data, "base.ids row count does not match VectorStore");
    }

    const std::uint64_t expected_payload =
        static_cast<std::uint64_t>(expected_rows) * static_cast<std::uint64_t>(sizeof(VecId));
    if (payload_size != expected_payload ||
        static_cast<std::uint64_t>(bytes.size() - kSegmentFileHeaderBytes) != expected_payload) {
        return Status(StatusCode::corrupt_data, "base.ids payload size mismatch");
    }

    const Blob payload = bytes.subspan(kSegmentFileHeaderBytes);
    if (!payload.empty() &&
        reinterpret_cast<std::uintptr_t>(payload.data()) % alignof(VecId) != 0U) {
        return Status(StatusCode::internal, "base.ids payload is not aligned for VecId");
    }

    out_ids = payload.empty()
                  ? std::span<const VecId>{}
                  : std::span<const VecId>(reinterpret_cast<const VecId*>(payload.data()),
                                           static_cast<std::size_t>(expected_rows));
    return {};
}

} // namespace

VecStoreHeader make_vec_store_header(VecStoreShape shape, VecDType dtype) noexcept {
    VecStoreHeader header{};
    std::memcpy(header.magic, kVecStoreMagic.data(), kVecStoreMagic.size());
    header.version = kVecStoreVersion;
    header.endian_tag = kVecStoreEndianTag;
    header.num_vectors = shape.num_vectors;
    header.logical_dim = shape.logical_dim;
    header.padded_dim = pad_dimension(shape.logical_dim);
    header.dtype = static_cast<std::uint8_t>(dtype);
    header.header_crc32c = compute_header_crc32c(header);
    return header;
}

StatusOr<VectorStore> VectorStore::open_file(const std::filesystem::path& path) {
    auto file_or = MappedFile::open(path);
    if (!file_or.ok()) {
        return file_or.status();
    }
    MappedFile file = std::move(file_or.value());

    if (file.size() < sizeof(VecStoreHeader)) {
        return Status(StatusCode::corrupt_data, "VectorStore file smaller than 64-byte header");
    }

    VecStoreHeader header{};
    std::memcpy(&header, file.data(), sizeof(VecStoreHeader));

    if (std::memcmp(header.magic, kVecStoreMagic.data(), kVecStoreMagic.size()) != 0) {
        return Status(StatusCode::corrupt_data, "Invalid VectorStore magic bytes");
    }
    if (header.version != kVecStoreVersion) {
        return Status(StatusCode::corrupt_data, "Unsupported VectorStore format version");
    }
    if (header.endian_tag != kVecStoreEndianTag) {
        return Status(StatusCode::corrupt_data, "VectorStore endianness mismatch");
    }
    if (compute_header_crc32c(header) != header.header_crc32c) {
        return Status(StatusCode::corrupt_data, "VectorStore header CRC-32C mismatch");
    }
    if (header.dtype != static_cast<std::uint8_t>(VecDType::kUInt8)) {
        return Status(StatusCode::invalid_argument,
                      "Unsupported VectorStore dtype (only uint8 in v1)");
    }
    if (header.logical_dim == 0U || header.logical_dim > vdb::max_dimension) {
        return Status(StatusCode::corrupt_data, "Invalid VectorStore logical dimension");
    }

    const std::uint32_t expected_padded = pad_dimension(header.logical_dim);
    if (header.padded_dim != expected_padded) {
        return Status(StatusCode::corrupt_data,
                      "VectorStore padded_dim does not match 32-byte stride");
    }

    const std::uint64_t expected_size = static_cast<std::uint64_t>(sizeof(VecStoreHeader)) +
                                        static_cast<std::uint64_t>(header.num_vectors) *
                                            static_cast<std::uint64_t>(header.padded_dim);
    if (static_cast<std::uint64_t>(file.size()) != expected_size) {
        return Status(StatusCode::corrupt_data, "VectorStore file size does not match header");
    }

    const std::uint8_t* payload = file.data() + sizeof(VecStoreHeader);
    if (reinterpret_cast<std::uintptr_t>(payload) % vdb::block_alignment != 0U) {
        return Status(StatusCode::internal, "VectorStore payload base is not 64-byte aligned");
    }

    VectorStore store;
    store.mapped_file_ = std::move(file);
    store.payload_ptr_ = payload;
    store.file_base_offset_ = sizeof(VecStoreHeader);
    store.num_vectors_ = header.num_vectors;
    store.logical_dim_ = header.logical_dim;
    store.padded_dim_ = header.padded_dim;
    return store;
}

StatusOr<VectorStore> VectorStore::open_file(const VecStorePaths& paths) {
    auto store_or = open_file(paths.vectors_path);
    if (!store_or.ok()) {
        return store_or.status();
    }
    auto ids_file_or = MappedFile::open(paths.ids_path);
    if (!ids_file_or.ok()) {
        return ids_file_or.status();
    }

    VectorStore store = std::move(store_or.value());
    MappedFile ids_file = std::move(ids_file_or.value());
    std::span<const VecId> ids_span;
    if (Status st = validate_and_bind_ids_file(ids_file, store.num_vectors_, ids_span); !st.ok()) {
        return st;
    }

    store.ids_mapped_file_ = std::move(ids_file);
    store.ids_ = ids_span;
    return store;
}

StatusOr<VectorStore> VectorStore::from_aligned_span(std::span<const std::uint8_t> aligned_payload,
                                                     VecStoreShape shape,
                                                     std::size_t file_base_offset,
                                                     std::span<const VecId> external_ids) {
    if (shape.logical_dim == 0U || shape.logical_dim > vdb::max_dimension) {
        return Status(StatusCode::invalid_argument, "Invalid logical dimension");
    }
    if (reinterpret_cast<std::uintptr_t>(aligned_payload.data()) % vdb::dimension_multiple != 0U) {
        return Status(StatusCode::invalid_argument, "VectorStore span must be 32-byte aligned");
    }

    const std::uint32_t padded = pad_dimension(shape.logical_dim);
    const std::uint64_t expected_bytes =
        static_cast<std::uint64_t>(shape.num_vectors) * static_cast<std::uint64_t>(padded);
    if (static_cast<std::uint64_t>(aligned_payload.size()) != expected_bytes) {
        return Status(StatusCode::invalid_argument,
                      "VectorStore span size does not match N * D_pad");
    }
    if (!external_ids.empty() &&
        external_ids.size() != static_cast<std::size_t>(shape.num_vectors)) {
        return Status(StatusCode::invalid_argument,
                      "VectorStore external_ids size does not match num_vectors");
    }

    VectorStore store;
    store.payload_ptr_ = aligned_payload.data();
    store.ids_ = external_ids;
    store.file_base_offset_ = file_base_offset;
    store.num_vectors_ = shape.num_vectors;
    store.logical_dim_ = shape.logical_dim;
    store.padded_dim_ = padded;
    return store;
}

StatusOr<VectorView> VectorStore::at(RowId row) const {
    if (row >= num_vectors_) {
        return Status(StatusCode::invalid_argument, "VectorStore::at row out of bounds");
    }
    const std::size_t rel_offset =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(padded_dim_);
    record_byte_touch(file_base_offset_ + rel_offset, padded_dim_);
    return VectorView(payload_ptr_ + rel_offset, padded_dim_);
}

StatusOr<VectorBlock> VectorStore::block(RowId first, std::size_t count) const {
    if (first > num_vectors_ || count > static_cast<std::size_t>(num_vectors_ - first)) {
        return Status(StatusCode::invalid_argument, "VectorStore::block range out of bounds");
    }
    const std::size_t rel_offset =
        static_cast<std::size_t>(first) * static_cast<std::size_t>(padded_dim_);
    const std::size_t byte_len = count * static_cast<std::size_t>(padded_dim_);
    record_byte_touch(file_base_offset_ + rel_offset, byte_len);

    return VectorBlock{
        .data = std::span<const std::uint8_t>(payload_ptr_ + rel_offset, byte_len),
        .rows = count,
        .dimension = logical_dim_,
        .stride = padded_dim_,
    };
}

StatusOr<VecId> VectorStore::id(RowId row) const {
    if (row >= num_vectors_) {
        return Status(StatusCode::not_found, "VectorStore::id row out of bounds");
    }
    if (!ids_.empty()) {
        return ids_[static_cast<std::size_t>(row)];
    }
    return static_cast<VecId>(row);
}

} // namespace vdb::internals
