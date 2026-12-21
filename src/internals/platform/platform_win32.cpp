#ifdef _WIN32

#include "platform.h"
#include <algorithm>
#define NOMINMAX
#include <atomic>
#include <chrono>
#include <string>
#include <system_error>
#include <thread>
#include <windows.h>

namespace vdb::internals::platform {

namespace {
Status make_win32_error(const std::string& prefix, DWORD error_code = ::GetLastError()) {
    std::system_error sys_err(error_code, std::system_category());
    return {StatusCode::io_error, prefix + ": " + sys_err.what()};
}
} // namespace

StatusOr<PlatformMapHandle> map_readonly(const std::filesystem::path& path) {
    HANDLE hFile = ::CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                                 nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);

    if (hFile == INVALID_HANDLE_VALUE) {
        return make_win32_error("Failed to open file for mapping");
    }

    LARGE_INTEGER size;
    if (!::GetFileSizeEx(hFile, &size)) {
        ::CloseHandle(hFile);
        return make_win32_error("Failed to get file size");
    }

    if (size.QuadPart == 0) {
        ::CloseHandle(hFile);
        return Status{StatusCode::invalid_argument, "Cannot map a zero-byte file"};
    }

    HANDLE hMap = ::CreateFileMappingW(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) {
        ::CloseHandle(hFile);
        return make_win32_error("CreateFileMappingW failed");
    }

    void* mapped = ::MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);

    ::CloseHandle(hMap);
    ::CloseHandle(hFile);

    if (!mapped) {
        return make_win32_error("MapViewOfFile failed");
    }

    return PlatformMapHandle{.data = static_cast<const uint8_t*>(mapped),
                             .size = static_cast<size_t>(size.QuadPart)};
}

void unmap(PlatformMapHandle& handle) noexcept {
    if (handle.data != nullptr) {
        ::UnmapViewOfFile(handle.data);
        handle.data = nullptr;
        handle.size = 0;
    }
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
Status advise(const PlatformMapHandle& handle, size_t offset, size_t length, PageAdvice advice) {
    if (!handle.data)
        return {StatusCode::invalid_argument, "Cannot advise null mapping"};

    if (advice == PageAdvice::WillNeed) {
        WIN32_MEMORY_RANGE_ENTRY range;
        range.VirtualAddress = const_cast<void*>(static_cast<const void*>(handle.data + offset));
        range.NumberOfBytes = length;

        HMODULE hKernel32 = ::GetModuleHandleW(L"kernel32.dll");
        if (hKernel32) {
            using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
            auto pPrefetch =
                reinterpret_cast<PrefetchFn>(::GetProcAddress(hKernel32, "PrefetchVirtualMemory"));
            if (pPrefetch) {
                pPrefetch(::GetCurrentProcess(), 1, &range, 0);
            }
        }
    }
    return {};
}

WritableFile::~WritableFile() noexcept {
    if (is_open()) {
        ::CloseHandle(reinterpret_cast<HANDLE>(handle_));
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
            ::CloseHandle(reinterpret_cast<HANDLE>(handle_));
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
    HANDLE hFile = ::CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                                 FILE_ATTRIBUTE_NORMAL, nullptr);

    if (hFile == INVALID_HANDLE_VALUE) {
        return make_win32_error("Failed to create exclusive file " + path.string());
    }
    WritableFile file;
    file.handle_ = reinterpret_cast<intptr_t>(hFile);
    return file;
}

Status WritableFile::write_at(uint64_t offset, std::span<const uint8_t> data) {
    if (!is_open())
        return {StatusCode::failed_precondition, "File is not open"};

    size_t remaining = data.size();
    const uint8_t* ptr = data.data();
    uint64_t current_offset = offset;

    while (remaining > 0) {
        OVERLAPPED overlapped = {};
        overlapped.Offset = static_cast<DWORD>(current_offset & 0xFFFFFFFF);
        overlapped.OffsetHigh = static_cast<DWORD>(current_offset >> 32);

        DWORD written = 0;
        DWORD to_write = static_cast<DWORD>(std::min<size_t>(remaining, 0xFFFFFFFF));

        if (!::WriteFile(reinterpret_cast<HANDLE>(handle_), ptr, to_write, &written, &overlapped)) {
            return make_win32_error("WriteFile failed");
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

    FILE_END_OF_FILE_INFO info;
    info.EndOfFile.QuadPart = total_bytes;
    if (!::SetFileInformationByHandle(reinterpret_cast<HANDLE>(handle_), FileEndOfFileInfo, &info,
                                      sizeof(info))) {
        return make_win32_error("SetFileInformationByHandle (preallocate) failed");
    }
    return {};
}

Status WritableFile::flush() {
    if (!is_open())
        return {StatusCode::failed_precondition, "File is not open"};
    if (!::FlushFileBuffers(reinterpret_cast<HANDLE>(handle_))) {
        return make_win32_error("FlushFileBuffers failed");
    }
    return {};
}

Status WritableFile::close() {
    if (is_open()) {
        if (!::CloseHandle(reinterpret_cast<HANDLE>(handle_))) {
            handle_ = -1;
            return make_win32_error("CloseHandle failed");
        }
        handle_ = -1;
    }
    return {};
}

bool WritableFile::is_open() const noexcept {
    return handle_ != -1;
}

Status sync_directory(const std::filesystem::path& dir_path) {
    HANDLE hDir = ::CreateFileW(dir_path.c_str(), GENERIC_READ | GENERIC_WRITE,
                                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);

    if (hDir == INVALID_HANDLE_VALUE) {
        return make_win32_error("Failed to open directory for sync");
    }

    Status status;
    if (!::FlushFileBuffers(hDir)) {
        status = make_win32_error("Failed to sync directory");
    }
    ::CloseHandle(hDir);
    return status;
}

std::filesystem::path staging_path_for(const std::filesystem::path& target) {
    static std::atomic<uint64_t> counter{0};
    std::string tmp_name = target.filename().string() + ".tmp." +
                           std::to_string(::GetCurrentProcessId()) + "." +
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
    int max_retries = 5;
    int backoff_ms = 10;

    for (int attempt = 0; attempt < max_retries; ++attempt) {
        bool success = false;

        if (std::filesystem::exists(dst_target)) {
            // ReplaceFileW requires the destination to exist.
            success = ::ReplaceFileW(dst_target.c_str(), src_tmp.c_str(), nullptr,
                                     REPLACEFILE_IGNORE_MERGE_ERRORS, nullptr, nullptr) != 0;
        } else {
            success = ::MoveFileExW(src_tmp.c_str(), dst_target.c_str(),
                                    MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
        }

        if (success) {
            return {};
        }

        DWORD error = ::GetLastError();
        if (error != ERROR_ACCESS_DENIED && error != ERROR_SHARING_VIOLATION) {
            return make_win32_error("Failed to atomic_replace", error);
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(backoff_ms));
        backoff_ms *= 2;
    }

    return make_win32_error("Failed to atomic_replace after bounded retries");
}

} // namespace vdb::internals::platform

#endif
