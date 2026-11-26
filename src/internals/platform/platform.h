#pragma once

#include "vdb/status.hpp"
#include <cstdint>
#include <filesystem>
#include <span>

namespace vdb::internals::platform {

struct PlatformMapHandle {
    const uint8_t* data = nullptr;
    size_t size = 0;
};

enum class PageAdvice : uint8_t { Normal = 0, Sequential, Random, WillNeed };

StatusOr<PlatformMapHandle> map_readonly(const std::filesystem::path& path) noexcept;
void unmap(PlatformMapHandle& handle) noexcept;
Status advise(const PlatformMapHandle& handle, size_t offset, size_t length,
              PageAdvice advice) noexcept;

class WritableFile {
  public:
    WritableFile() noexcept = default;
    ~WritableFile() noexcept;

    WritableFile(WritableFile&& other) noexcept;
    WritableFile& operator=(WritableFile&& other) noexcept;

    WritableFile(const WritableFile&) = delete;
    WritableFile& operator=(const WritableFile&) = delete;

    static StatusOr<WritableFile> create_exclusive(const std::filesystem::path& path) noexcept;

    Status write_at(uint64_t offset, std::span<const uint8_t> data) noexcept;
    Status append(std::span<const uint8_t> data) noexcept;
    Status preallocate(uint64_t total_bytes) noexcept;
    Status flush() noexcept;
    Status close() noexcept;

    bool is_open() const noexcept;

  private:
    intptr_t handle_ = -1;
    uint64_t write_offset_ = 0;
};

Status sync_directory(const std::filesystem::path& dir_path) noexcept;

std::filesystem::path staging_path_for(const std::filesystem::path& target);
Status cleanup_orphaned_tmp_files(const std::filesystem::path& dir_path) noexcept;
Status atomic_replace(const std::filesystem::path& src_tmp,
                      const std::filesystem::path& dst_target) noexcept;

} // namespace vdb::internals::platform