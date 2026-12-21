#pragma once

#include "vdb/storage.hpp"

#include <cstddef>
#include <memory>

namespace vdb {

class FixedArena final : public Arena {
  public:
    explicit FixedArena(std::size_t capacity);

    StatusOr<std::span<std::byte>> allocate(std::size_t bytes,
                                            std::size_t alignment = block_alignment) override;

    void reset() noexcept override;

    FixedArena(const FixedArena&) = delete;
    FixedArena& operator=(const FixedArena&) = delete;

  private:
    std::unique_ptr<std::byte[]> storage_;
    std::size_t capacity_;
    std::size_t offset_ = 0;
};

} // namespace vdb