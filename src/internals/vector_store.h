#pragma once

#include "internals/binary_encoding.hpp"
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

// `.vdbvec` (magic "VDBVEC01") is an ingest-only intermediate format produced by
// `sift1m_io` so raw SIFT `.bvecs`/`.fvecs` datasets can be memory-mapped with
// 32-byte row stride and 64-byte payload alignment without copying. Sealed
// database segments use the canonical `segment_format.md` layout (`base.vecs`
// plus `base.ids`) opened through `vdb::segment_io::open_segment`.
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

struct VecStoreShape {
    std::uint32_t num_vectors = 0;
    std::uint32_t logical_dim = 0;
};

struct VecStorePaths {
    std::filesystem::path vectors_path;
    std::filesystem::path ids_path;
};

VecStoreHeader make_vec_store_header(VecStoreShape shape,
                                     VecDType dtype = VecDType::kUInt8) noexcept;

class VectorStore final : public vdb::VectorStore {
  public:
    VectorStore() noexcept = default;
    ~VectorStore() noexcept override = default;

    VectorStore(VectorStore&&) noexcept = default;
    VectorStore& operator=(VectorStore&&) noexcept = default;

    VectorStore(const VectorStore&) = delete;
    VectorStore& operator=(const VectorStore&) = delete;

    // Opens a standalone `.vdbvec` ingest file (row ordinal used as VecId).
    static StatusOr<VectorStore> open_file(const std::filesystem::path& path);

    // Opens a `.vdbvec` file alongside a segment-format `base.ids` file so
    // `id(row)` resolves external 64-bit IDs from `base.ids`.
    static StatusOr<VectorStore> open_file(const VecStorePaths& paths);

    static StatusOr<VectorStore> from_aligned_span(std::span<const std::uint8_t> aligned_payload,
                                                   VecStoreShape shape,
                                                   std::size_t file_base_offset = 64U,
                                                   std::span<const VecId> external_ids = {});

    std::uint64_t size() const noexcept override { return num_vectors_; }
    std::uint32_t dimension() const noexcept override { return logical_dim_; }
    std::uint32_t stride() const noexcept override { return padded_dim_; }

    StatusOr<VectorView> at(RowId row) const override;
    StatusOr<VectorBlock> block(RowId first, std::size_t count) const override;
    StatusOr<VecId> id(RowId row) const override;

  private:
    MappedFile mapped_file_;
    MappedFile ids_mapped_file_;
    const std::uint8_t* payload_ptr_ = nullptr;
    std::span<const VecId> ids_;
    std::size_t file_base_offset_ = sizeof(VecStoreHeader);
    std::uint32_t num_vectors_ = 0;
    std::uint32_t logical_dim_ = 0;
    std::uint32_t padded_dim_ = 0;
};

} // namespace vdb::internals
