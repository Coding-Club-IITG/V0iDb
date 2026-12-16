#include "internals/vector_store.h"

#include <cstring>
#include <utility>

namespace vdb::internals {

namespace {

constexpr std::size_t kHeaderCrcCoveredBytes = 32U;

std::uint32_t compute_header_crc32c(const VecStoreHeader& header) noexcept {
    std::array<std::uint8_t, kHeaderCrcCoveredBytes> raw{};
    std::memcpy(raw.data(), &header, kHeaderCrcCoveredBytes);
    return crc32c(raw);
}

} // namespace

VecStoreHeader make_vec_store_header(std::uint32_t num_vectors, std::uint32_t logical_dim,
                                     VecDType dtype) noexcept {
    VecStoreHeader header{};
    std::memcpy(header.magic, kVecStoreMagic.data(), kVecStoreMagic.size());
    header.version = kVecStoreVersion;
    header.endian_tag = kVecStoreEndianTag;
    header.num_vectors = num_vectors;
    header.logical_dim = logical_dim;
    header.padded_dim = pad_dimension(logical_dim);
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

StatusOr<VectorStore> VectorStore::from_aligned_span(std::span<const std::uint8_t> aligned_payload,
                                                     std::uint32_t num_vectors,
                                                     std::uint32_t logical_dim,
                                                     std::size_t file_base_offset) {
    if (logical_dim == 0U || logical_dim > vdb::max_dimension) {
        return Status(StatusCode::invalid_argument, "Invalid logical dimension");
    }
    if (reinterpret_cast<std::uintptr_t>(aligned_payload.data()) % vdb::dimension_multiple != 0U) {
        return Status(StatusCode::invalid_argument, "VectorStore span must be 32-byte aligned");
    }

    const std::uint32_t padded = pad_dimension(logical_dim);
    const std::uint64_t expected_bytes =
        static_cast<std::uint64_t>(num_vectors) * static_cast<std::uint64_t>(padded);
    if (static_cast<std::uint64_t>(aligned_payload.size()) != expected_bytes) {
        return Status(StatusCode::invalid_argument,
                      "VectorStore span size does not match N * D_pad");
    }

    VectorStore store;
    store.payload_ptr_ = aligned_payload.data();
    store.file_base_offset_ = file_base_offset;
    store.num_vectors_ = num_vectors;
    store.logical_dim_ = logical_dim;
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
        return Status(StatusCode::invalid_argument, "VectorStore::id row out of bounds");
    }
    return static_cast<VecId>(row);
}

} // namespace vdb::internals
