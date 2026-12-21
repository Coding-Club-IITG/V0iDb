#include "internals/mapped_file.h"

#include <memory>
#include <utility>

namespace vdb::internals {

MappedFile::~MappedFile() noexcept {
    close();
}

MappedFile::MappedFile(MappedFile&& other) noexcept
    : handle_(std::exchange(other.handle_, platform::PlatformMapHandle{})) {}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        close();
        handle_ = std::exchange(other.handle_, platform::PlatformMapHandle{});
    }
    return *this;
}

void MappedFile::close() noexcept {
    if (handle_.data != nullptr) {
        platform::unmap(handle_);
        handle_ = platform::PlatformMapHandle{};
    }
}

StatusOr<MappedFile> MappedFile::open(const std::filesystem::path& path) {
    auto handle_or = platform::map_readonly(path);
    if (!handle_or.ok()) {
        return handle_or.status();
    }
    return MappedFile(handle_or.value());
}

Blob MappedFile::bytes() const noexcept {
    if (!is_open()) {
        return {};
    }
    return std::as_bytes(std::span<const uint8_t>(handle_.data, handle_.size));
}

StatusOr<std::span<std::byte>> MappedFile::writable_bytes() {
    return Status(StatusCode::failed_precondition, "MappedFile is read-only");
}

Status MappedFile::grow(std::size_t /*bytes*/) {
    return Status(StatusCode::failed_precondition, "Read-only MappedFile cannot grow");
}

Status MappedFile::flush() {
    return Status{}; // No-op for read-only mapping
}

StatusOr<std::span<const uint8_t>> MappedFile::slice(std::size_t offset, std::size_t length) const {
    if (!is_open()) {
        return Status(StatusCode::failed_precondition, "MappedFile is not open");
    }
    // Overflow-safe bounds check
    if (offset > handle_.size || length > handle_.size - offset) {
        return Status(StatusCode::invalid_argument, "MappedFile::slice out of bounds");
    }
    return std::span<const uint8_t>(handle_.data + offset, length);
}

Status MappedFile::advise(std::size_t offset, std::size_t length,
                          platform::PageAdvice advice) const {
    if (!is_open()) {
        return Status(StatusCode::failed_precondition, "MappedFile is not open");
    }
    if (offset > handle_.size || length > handle_.size - offset) {
        return Status(StatusCode::invalid_argument, "MappedFile::advise out of bounds");
    }
    return platform::advise(handle_, offset, length, advice);
}

} // namespace vdb::internals

namespace vdb {

StatusOr<std::unique_ptr<MappedFile>> MappedFile::open_readonly(const std::filesystem::path& path) {
    auto mapped_or = internals::MappedFile::open(path);
    if (!mapped_or.ok()) {
        return mapped_or.status();
    }
    return std::unique_ptr<MappedFile>(new internals::MappedFile(std::move(mapped_or.value())));
}

} // namespace vdb
