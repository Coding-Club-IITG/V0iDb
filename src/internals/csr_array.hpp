#pragma once

#include "vdb/status.hpp"
#include "vdb/types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace vdb {

template <typename T> class CsrArray {
  public:
    // Zero lists still require one terminating offset.
    CsrArray() = default;

    static StatusOr<CsrArray<T>> create(std::vector<std::uint64_t> offsets,
                                        std::vector<T> entries) {
        if (offsets.empty() || offsets.front() != 0) {
            return Status(StatusCode::invalid_argument, "CSR offsets must start with zero");
        }
        for (std::size_t i = 1; i < offsets.size(); ++i) {
            if (offsets[i] < offsets[i - 1]) {
                return Status(StatusCode::invalid_argument, "CSR offsets must be nondecreasing");
            }
        }
        if (offsets.back() != entries.size()) {
            return Status(StatusCode::invalid_argument,
                          "CSR final offset must equal the entry count");
        }
        return CsrArray<T>(std::move(offsets), std::move(entries));
    }

    [[nodiscard]] std::size_t list_count() const noexcept {
        return offsets_.empty() ? 0 : offsets_.size() - 1;
    }

    // Borrowed views expire when the backing storage is destroyed or replaced.
    // Moving the owner transfers its storage; do not use the moved-from owner.
    [[nodiscard]] CsrView<T> view() const& noexcept { return {offsets_, entries_}; }
    CsrView<T> view() const&& = delete;

    [[nodiscard]] StatusOr<std::span<const T>> list(std::size_t index) const& {
        if (index >= list_count()) {
            return Status(StatusCode::not_found, "CSR list index is out of range");
        }
        // Validation makes both offsets representable as entry indices.
        const auto first = static_cast<std::size_t>(offsets_[index]);
        const auto last = static_cast<std::size_t>(offsets_[index + 1]);
        return std::span<const T>(entries_).subspan(first, last - first);
    }
    StatusOr<std::span<const T>> list(std::size_t) const&& = delete;

  private:
    CsrArray(std::vector<std::uint64_t> offsets, std::vector<T> entries)
        : offsets_(std::move(offsets)), entries_(std::move(entries)) {}

    std::vector<std::uint64_t> offsets_{0};
    std::vector<T> entries_;
};

} // namespace vdb
