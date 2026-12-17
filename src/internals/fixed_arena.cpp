#include "fixed_arena.hpp"

#include <cstdint>
#include <limits>
#include <new>

namespace vdb {

FixedArena::FixedArena(std::size_t capacity)
    : storage_(std::make_unique<std::byte[]>(capacity)), capacity_(capacity) {}

// The parameter order is fixed by the existing public Arena override.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
StatusOr<std::span<std::byte>> FixedArena::allocate(std::size_t bytes, std::size_t alignment) {

    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        return Status(StatusCode::invalid_argument, "alignment must be a nonzero power of two");
    }

    if (bytes == 0) {
        return std::span<std::byte>{};
    }

    if (offset_ > capacity_) {
        return Status(StatusCode::internal, "invalid arena offset");
    }

    const auto base = reinterpret_cast<std::uintptr_t>(storage_.get());

    if (offset_ > std::numeric_limits<std::uintptr_t>::max() - base) {
        return Status(StatusCode::resource_exhausted, "address calculation overflow");
    }

    const auto current = base + offset_;
    const auto mask = static_cast<std::uintptr_t>(alignment - 1);
    const auto padding = (alignment - (current & mask)) & mask;

    const auto remaining = capacity_ - offset_;

    if (padding > remaining || bytes > remaining - padding) {
        return Status(StatusCode::resource_exhausted, "arena capacity exhausted");
    }

    offset_ += padding;

    auto* result = storage_.get();

    if (offset_ != 0) {
        result += offset_;
    }

    offset_ += bytes;

    return std::span<std::byte>(result, bytes);
}

void FixedArena::reset() noexcept {
    offset_ = 0;
}

} // namespace vdb
