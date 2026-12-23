#ifndef _WIN32

#include "platform.h"
#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>

namespace vdb::internals::platform {

namespace {
Status make_io_error(const std::string& prefix) {
    return {StatusCode::io_error, prefix + ": " + std::strerror(errno)};
}
} // namespace

StatusOr<PlatformMapHandle> map_readonly(const std::filesystem::path& path) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return make_io_error("Failed to open file for mapping");
    }

    struct stat st;
    if (::fstat(fd, &st) < 0) {
        ::close(fd);
        return make_io_error("Failed to stat file");
    }

    if (st.st_size == 0) {
        ::close(fd);
        return Status{StatusCode::invalid_argument, "Cannot map a zero-byte file"};
    }

    void* mapped = ::mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);

    if (mapped == MAP_FAILED) {
        return make_io_error("mmap failed");
    }

    return PlatformMapHandle{.data = static_cast<const uint8_t*>(mapped),
                             .size = static_cast<size_t>(st.st_size)};
}

void unmap(PlatformMapHandle& handle) noexcept {
    if (handle.data != nullptr && handle.size > 0) {
        ::munmap(const_cast<void*>(static_cast<const void*>(handle.data)), handle.size);
        handle.data = nullptr;
        handle.size = 0;
    }
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
Status advise(const PlatformMapHandle& handle, size_t offset, size_t length, PageAdvice advice) {
    if (!handle.data)
        return {StatusCode::invalid_argument, "Cannot advise null mapping"};

    int advice_flag = POSIX_MADV_NORMAL;
    switch (advice) {
    case PageAdvice::Sequential:
        advice_flag = POSIX_MADV_SEQUENTIAL;
        break;
    case PageAdvice::Random:
        advice_flag = POSIX_MADV_RANDOM;
        break;
    case PageAdvice::WillNeed:
        advice_flag = POSIX_MADV_WILLNEED;
        break;
    default:
        advice_flag = POSIX_MADV_NORMAL;
        break;
    }

    void* addr = const_cast<void*>(static_cast<const void*>(handle.data + offset));
    if (::posix_madvise(addr, length, advice_flag) != 0) {
        return make_io_error("posix_madvise failed");
    }
    return {};
}

WritableFile::~WritableFile() noexcept {
    if (is_open()) {
        ::close(static_cast<int>(handle_));
        handle_ = -1;
    }
}

WritableFile::WritableFile(WritableFile&& other) noexcept
    : handle_(other.handle_), write_offset_(other.write_offset_) {
    other.handle_ = -1;
    other.write_offset_ = 0;
}

WritableFile& WritableFile::operator=(WritableFile&& other) noexcept {
    if (this != &other) {
        if (is_open()) {
            ::close(static_cast<int>(handle_));
            handle_ = -1;
        }
        handle_ = other.handle_;
        write_offset_ = other.write_offset_;
        other.handle_ = -1;
        other.write_offset_ = 0;
    }
    return *this;
}
StatusOr<WritableFile> WritableFile::create_exclusive(const std::filesystem::path& path) {
    int fd = ::open(path.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0644);
    if (fd < 0) {
        return make_io_error("Failed to create exclusive file " + path.string());
    }
    WritableFile file;
    file.handle_ = fd;
    return file;
}

Status WritableFile::write_at(uint64_t offset, std::span<const uint8_t> data) {
    if (!is_open())
        return {StatusCode::failed_precondition, "File is not open"};

    size_t remaining = data.size();
    const uint8_t* ptr = data.data();
    off_t current_offset = static_cast<off_t>(offset);

    while (remaining > 0) {
        ssize_t written = ::pwrite(static_cast<int>(handle_), ptr, remaining, current_offset);
        if (written < 0) {
            if (errno == EINTR)
                continue;
            return make_io_error("pwrite failed");
        }
        remaining -= written;
        ptr += written;
        current_offset += written;
    }
    return {};
}

Status WritableFile::append(std::span<const uint8_t> data) {
    Status status = write_at(write_offset_, data);
    if (status.ok()) {
        write_offset_ += data.size();
    }
    return status;
}

Status WritableFile::preallocate(uint64_t total_bytes) {
    if (!is_open())
        return {StatusCode::failed_precondition, "File is not open"};
#if defined(__APPLE__)
    if (total_bytes > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
        return {StatusCode::invalid_argument, "Preallocation size exceeds the platform file limit"};
    }
    if (total_bytes == 0) {
        return {};
    }

    fstore_t store{};
    store.fst_flags = F_ALLOCATECONTIG;
    store.fst_posmode = F_PEOFPOSMODE;
    store.fst_offset = 0;
    store.fst_length = static_cast<off_t>(total_bytes);
    store.fst_bytesalloc = 0;
    if (::fcntl(static_cast<int>(handle_), F_PREALLOCATE, &store) < 0) {
        store.fst_flags = F_ALLOCATEALL;
        if (::fcntl(static_cast<int>(handle_), F_PREALLOCATE, &store) < 0) {
            return make_io_error("F_PREALLOCATE failed");
        }
    }
    if (::ftruncate(static_cast<int>(handle_), static_cast<off_t>(total_bytes)) < 0) {
        return make_io_error("ftruncate after F_PREALLOCATE failed");
    }
    return {};
#else
    if (::posix_fallocate(static_cast<int>(handle_), 0, static_cast<off_t>(total_bytes)) != 0) {
        return make_io_error("posix_fallocate failed");
    }
    return {};
#endif
}

Status WritableFile::flush() {
    if (!is_open())
        return {StatusCode::failed_precondition, "File is not open"};
    if (::fsync(static_cast<int>(handle_)) < 0) {
        return make_io_error("fsync failed");
    }
    return {};
}

Status WritableFile::close() {
    if (is_open()) {
        if (::close(static_cast<int>(handle_)) < 0) {
            handle_ = -1;
            return make_io_error("close failed");
        }
        handle_ = -1;
    }
    return {};
}

bool WritableFile::is_open() const noexcept {
    return handle_ != -1;
}

Status sync_directory(const std::filesystem::path& dir_path) {
    int fd = ::open(dir_path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0)
        return make_io_error("Failed to open directory for sync");

    Status status;
    if (::fsync(fd) < 0) {
        status = make_io_error("Failed to sync directory");
    }
    ::close(fd);
    return status;
}

std::filesystem::path staging_path_for(const std::filesystem::path& target) {
    static std::atomic<uint64_t> counter{0};
    std::string tmp_name = target.filename().string() + ".tmp." + std::to_string(::getpid()) + "." +
                           std::to_string(counter.fetch_add(1, std::memory_order_relaxed));
    return target.parent_path() / tmp_name;
}

Status cleanup_orphaned_tmp_files(const std::filesystem::path& dir_path) {
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(dir_path, ec)) {
        if (entry.is_regular_file()) {
            std::string name = entry.path().filename().string();
            if (name.find(".tmp.") != std::string::npos) {
                std::filesystem::remove(entry.path(), ec);
            }
        }
    }
    if (ec)
        return {StatusCode::internal, "Error cleaning up temp files: " + ec.message()};
    return {};
}

Status atomic_replace(const std::filesystem::path& src_tmp,
                      const std::filesystem::path& dst_target) {
    if (::rename(src_tmp.c_str(), dst_target.c_str()) < 0) {
        return make_io_error("Failed to atomic_replace via rename");
    }
    return {};
}

} // namespace vdb::internals::platform

#endif
