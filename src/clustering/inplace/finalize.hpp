#pragma once

#include "vdb/config.hpp"
#include "vdb/segment.hpp"
#include "vdb/status.hpp"
#include "vdb/types.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>

namespace vdb::segment_io {
class FileAccess;
}

namespace vdb::inplace {

struct FinalizeOptions {
    SegmentId segment_id = 0; // Must match the sealed segment's ID.
    std::uint32_t level = 0;  // Only level 0 preserves insertion order.
    Config config;
    std::filesystem::path staging_directory;
    segment_io::FileAccess* files = nullptr; // Borrowed, or nullptr for platform files.
};

// The caller must pass an already sealed segment. A const Segment& alone cannot
// enforce this because MutableSegment also implements Segment.
// Writes to unpublished staging and reopens the files read-only. LSM owns the
// staging directory, publication and cleanup. Failure leaves the source sealed.
[[nodiscard]] StatusOr<std::shared_ptr<const Segment>>
persist_segment(const Segment& segment, const FinalizeOptions& options);

} // namespace vdb::inplace
