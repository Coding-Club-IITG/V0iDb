#pragma once

#include "platform/platform.h"
#include "vdb/status.hpp"
#include "vdb/storage.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>

namespace vdb::internals {

class MappedFile final : public vdb::MappedFile {
  public:
    MappedFile() noexcept = default;
    ~MappedFile() noexcept override;

    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    static StatusOr<MappedFile> open(const std::filesystem::path& path);

    Blob bytes() const noexcept override;
    StatusOr<std::span<std::byte>> writable_bytes() override;
    Status grow(std::size_t bytes) override;
    Status flush() override;

    StatusOr<std::span<const uint8_t>> slice(std::size_t offset, std::size_t length) const;

    Status advise(std::size_t offset, std::size_t length, platform::PageAdvice advice) const;

    const uint8_t* data() const noexcept { return handle_.data; }
    std::size_t size() const noexcept { return handle_.size; }
    bool is_open() const noexcept { return handle_.data != nullptr; }

    void close() noexcept;

  private:
    explicit MappedFile(platform::PlatformMapHandle handle) noexcept : handle_(handle) {}

    platform::PlatformMapHandle handle_{};
};

} // namespace vdb::internals
