#if defined(VDB_FORMATS_PLATFORM_WRITER)

#include "platform/platform.h"
#include "vdb/storage.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <utility>

namespace vdb {
namespace {

// Owns the concrete platform file through its move-only RAII handle.
class PlatformWritableFile final : public WritableFile {
    internals::platform::WritableFile file_;

  public:
    explicit PlatformWritableFile(internals::platform::WritableFile file)
        : file_(std::move(file)) {}

    Status append(Blob bytes) override {
        if (bytes.empty()) {
            return file_.append({});
        }
        // Borrow the same bytes through the platform API; do not copy the payload.
        return file_.append({reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()});
    }
    Status sync() override { return file_.flush(); }
    Status close() override { return file_.close(); }
};

} // namespace

StatusOr<std::unique_ptr<WritableFile>>
WritableFile::create_new(const std::filesystem::path& path) {
    auto file = internals::platform::WritableFile::create_exclusive(path);
    if (!file.ok()) {
        return file.status();
    }
    return std::unique_ptr<WritableFile>(new PlatformWritableFile(std::move(file).value()));
}

} // namespace vdb

#endif // VDB_FORMATS_PLATFORM_WRITER
