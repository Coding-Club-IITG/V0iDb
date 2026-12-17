#include "meta_store.hpp"

#include <algorithm>
#include <limits>
#include <new>
#include <stdexcept>

namespace vdb {

StatusOr<MetaStore> MetaStore::create(std::uint64_t row_count, std::span<const Blob> metadata,
                                      std::size_t size_cap) {
    // Keep the public RowId unchanged, while enforcing the segment limit.
    if (row_count > std::numeric_limits<std::uint32_t>::max()) {
        return Status(StatusCode::invalid_argument,
                      "metadata segment must contain fewer than 2^32 rows");
    }
    if (!metadata.empty() && metadata.size() != row_count) {
        return Status(StatusCode::invalid_argument,
                      "metadata must be empty or contain one blob per row");
    }

    MetaStore store;
    store.row_count_ = row_count;

    std::size_t populated = 0;
    std::size_t total_bytes = 0;
    for (const Blob blob : metadata) {
        if (blob.size() > size_cap) {
            return Status(StatusCode::invalid_argument,
                          "metadata blob exceeds the configured size cap");
        }
        // Bound the sum by both the buffer capacity and the offset representation.
        if (blob.size() > store.bytes_.max_size() - total_bytes ||
            blob.size() > std::numeric_limits<std::uint64_t>::max() - total_bytes) {
            return Status(StatusCode::resource_exhausted,
                          "metadata byte count exceeds storage limits");
        }
        total_bytes += blob.size();
        if (!blob.empty()) {
            ++populated;
        }
    }

    if (populated == 0) {
        return store;
    }

    // populated >= half, including exactly half, without multiplying by two.
    const bool dense = populated >= metadata.size() - populated;
    store.encoding_ = dense ? MetadataEncoding::dense : MetadataEncoding::sparse;
    const auto offset_count = dense ? metadata.size() : populated;
    if (offset_count >= store.offsets_.max_size() ||
        (!dense && populated > store.populated_rows_.max_size())) {
        return Status(StatusCode::resource_exhausted, "metadata index exceeds storage limits");
    }

    try {
        store.bytes_.reserve(total_bytes);
        store.offsets_.reserve(offset_count + 1);
        if (!dense) {
            store.populated_rows_.reserve(populated);
        }
        store.offsets_.push_back(0);

        for (std::size_t row = 0; row < metadata.size(); ++row) {
            const Blob blob = metadata[row];
            if (!blob.empty()) {
                store.bytes_.insert(store.bytes_.end(), blob.begin(), blob.end());
            }
            if (dense || !blob.empty()) {
                if (!dense) {
                    store.populated_rows_.push_back(static_cast<RowId>(row));
                }
                store.offsets_.push_back(static_cast<std::uint64_t>(store.bytes_.size()));
            }
        }
    } catch (const std::bad_alloc&) {
        return Status(StatusCode::resource_exhausted, "metadata allocation failed");
    } catch (const std::length_error&) {
        return Status(StatusCode::resource_exhausted,
                      "metadata allocation exceeds container limits");
    }

    return store;
}

MetadataEncoding MetaStore::encoding() const noexcept {
    return encoding_;
}

StatusOr<Blob> MetaStore::at(RowId row) const {
    if (row >= row_count_) {
        return Status(StatusCode::not_found, "metadata row is out of range");
    }
    if (encoding_ == MetadataEncoding::none) {
        return Blob{};
    }

    std::size_t index;
    if (encoding_ == MetadataEncoding::sparse) {
        const auto found = std::lower_bound(populated_rows_.begin(), populated_rows_.end(), row);
        if (found == populated_rows_.end() || *found != row) {
            return Blob{};
        }
        index = static_cast<std::size_t>(found - populated_rows_.begin());
    } else {
        index = static_cast<std::size_t>(row);
    }

    const auto first = static_cast<std::size_t>(offsets_[index]);
    const auto last = static_cast<std::size_t>(offsets_[index + 1]);
    return Blob(bytes_).subspan(first, last - first);
}

} // namespace vdb
