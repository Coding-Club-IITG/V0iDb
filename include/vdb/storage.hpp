#pragma once

#include "vdb/status.hpp"
#include "vdb/types.hpp"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>

namespace vdb {

class MappedFile {
  public:
    // Implemented by the platform-backed mapping layer.
    static StatusOr<std::unique_ptr<MappedFile>> open_readonly(const std::filesystem::path& path);

    virtual ~MappedFile() = default;
    virtual Blob bytes() const noexcept = 0;
    virtual StatusOr<std::span<std::byte>> writable_bytes() = 0;
    // Growing the file invalidates existing spans. Shrinking is unsupported.
    virtual Status grow(std::size_t bytes) = 0;
    // Destruction releases resources without a durability guarantee.
    virtual Status flush() = 0;
};

// Sequential segment output; mapping is reserved for reads.
class WritableFile {
  public:
    virtual ~WritableFile() = default;
    static StatusOr<std::unique_ptr<WritableFile>> create_new(const std::filesystem::path& path);
    virtual Status append(Blob bytes) = 0;
    virtual Status sync() = 0;
    virtual Status close() = 0;
};

class VectorStore {
  public:
    virtual ~VectorStore() = default;
    virtual std::uint64_t size() const noexcept = 0;
    virtual std::uint32_t dimension() const noexcept = 0;
    virtual std::uint32_t stride() const noexcept = 0;
    // Views include padding. Sliced blocks may be aligned to only 32 bytes.
    virtual StatusOr<VectorView> at(RowId row) const = 0;
    virtual StatusOr<VectorBlock> block(RowId first, std::size_t count) const = 0;
    virtual StatusOr<VecId> id(RowId row) const = 0;
};

class MetadataStore {
  public:
    virtual ~MetadataStore() = default;
    virtual MetadataEncoding encoding() const noexcept = 0;
    // Borrowed until SegmentRead is released.
    // An existing row without metadata returns an empty blob. Invalid rows return not_found.
    virtual StatusOr<Blob> at(RowId row) const = 0;
};

// reset() invalidates every allocation.
class Arena {
  public:
    virtual ~Arena() = default;
    virtual StatusOr<std::span<std::byte>> allocate(std::size_t bytes,
                                                    std::size_t alignment = block_alignment) = 0;
    virtual void reset() noexcept = 0;
};

} // namespace vdb
