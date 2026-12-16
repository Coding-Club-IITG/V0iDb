#pragma once

#include "internals/crc32c.h"
#include "internals/mapped_file.h"
#include "internals/page_counter.h"
#include "vdb/status.hpp"
#include "vdb/storage.hpp"
#include "vdb/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>

namespace vdb::internals {

inline constexpr std::array<char, 8> kVecStoreMagic = {'V', 'D', 'B', 'V', 'E', 'C', '0', '1'};
inline constexpr std::uint32_t kVecStoreVersion = 1U;
inline constexpr std::uint32_t kVecStoreEndianTag = 0x01020304U;

enum class VecDType : std::uint8_t {
    kUInt8 = 0,
    kFloat32 = 1,
};

struct alignas(64) VecStoreHeader {
    char magic[8];
    std::uint32_t version;
    std::uint32_t endian_tag;
    std::uint32_t num_vectors;
    std::uint32_t logical_dim;
    std::uint32_t padded_dim;
    std::uint8_t dtype;
    std::uint8_t flags[3];
    std::uint32_t header_crc32c; // CRC-32C of bytes [0..31]
    std::uint8_t reserved_zero[28];
};

static_assert(sizeof(VecStoreHeader) == 64U, "VecStoreHeader must be exactly 64 bytes");

constexpr std::uint32_t pad_dimension(std::uint32_t logical_dim) noexcept {
    return (logical_dim + (vdb::dimension_multiple - 1U)) & ~(vdb::dimension_multiple - 1U);
}

VecStoreHeader make_vec_store_header(std::uint32_t num_vectors,
                                     std::uint32_t logical_dim,
                                     VecDType dtype = VecDType::kUInt8) noexcept;

class VectorStore final : public vdb::VectorStore {
  public:
    VectorStore() noexcept = default;
    ~VectorStore() noexcept override = default;

    VectorStore(VectorStore&&) noexcept = default;
    VectorStore& operator=(VectorStore&&) noexcept = default;

    VectorStore(const VectorStore&) = delete;
    VectorStore& operator=(const VectorStore&) = delete;

    static StatusOr<VectorStore> open_file(const std::filesystem::path& path);

    static StatusOr<VectorStore> from_aligned_span(std::span<const std::uint8_t> aligned_payload,
                                                   std::uint32_t num_vectors,
                                                   std::uint32_t logical_dim,
                                                   std::size_t file_base_offset = 64U);

    std::uint64_t size() const noexcept override { return num_vectors_; }
    std::uint32_t dimension() const noexcept override { return logical_dim_; }
    std::uint32_t stride() const noexcept override { return padded_dim_; }

    StatusOr<VectorView> at(RowId row) const override;
    StatusOr<VectorBlock> block(RowId first, std::size_t count) const override;
    StatusOr<VecId> id(RowId row) const override;

  private:
    MappedFile mapped_file_;
    const std::uint8_t* payload_ptr_ = nullptr;
    std::size_t file_base_offset_ = sizeof(VecStoreHeader);
    std::uint32_t num_vectors_ = 0;
    std::uint32_t logical_dim_ = 0;
    std::uint32_t padded_dim_ = 0;
};

} // namespace vdb::internals
