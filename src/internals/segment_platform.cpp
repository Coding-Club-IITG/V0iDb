#include "segment_store.hpp"

namespace vdb::segment_io {
namespace {
class PlatformFiles final : public FileAccess {
    StatusOr<std::unique_ptr<WritableFile>> create_new(const std::filesystem::path& path) override {
        return WritableFile::create_new(path);
    }
    StatusOr<std::unique_ptr<MappedFile>>
    open_readonly(const std::filesystem::path& path) override {
        return MappedFile::open_readonly(path);
    }
};
} // namespace

Status write_segment(const std::filesystem::path& directory, const SegmentWriteInput& input,
                     const SegmentWriteOptions& options) {
    PlatformFiles files;
    return write_segment(directory, input, options, files);
}

StatusOr<std::shared_ptr<const Segment>> open_segment(const std::filesystem::path& directory) {
    PlatformFiles files;
    return open_segment(directory, files);
}
} // namespace vdb::segment_io
