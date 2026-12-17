#pragma once

#include "vdb/storage.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vdb {

class MetaStore final : public MetadataStore {
  public:
    // metadata is empty (all rows absent), or contains one blob per row.
    // Copies input bytes; input spans need only remain valid during this call.
    // Empty blobs mean absent metadata. A zero cap rejects nonempty blobs.
    // NONE if nothing is populated; SPARSE below 50%; DENSE otherwise.
    static StatusOr<MetaStore> create(std::uint64_t row_count, std::span<const Blob> metadata,
                                      std::size_t size_cap);

    MetadataEncoding encoding() const noexcept override;

    // Invalid rows return not_found; valid rows without metadata return an empty blob.
    // Returned bytes borrow this store's storage. Keep the owner alive and unchanged.
    StatusOr<Blob> at(RowId row) const override;

  private:
    MetaStore() = default;

    std::uint64_t row_count_ = 0;
    MetadataEncoding encoding_ = MetadataEncoding::none;

    // SPARSE only: populated rows, in ascending order.
    std::vector<RowId> populated_rows_;

    // DENSE: row_count + 1 offsets. SPARSE: populated_count + 1 offsets.
    // NONE: empty. Offsets index bytes_, not vector rows.
    std::vector<std::uint64_t> offsets_;
    std::vector<std::byte> bytes_;
};

} // namespace vdb
