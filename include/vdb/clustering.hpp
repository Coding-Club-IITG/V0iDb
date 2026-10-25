#pragma once

#include "vdb/config.hpp"
#include "vdb/counters.hpp"
#include "vdb/segment.hpp"
#include "vdb/status.hpp"
#include "vdb/storage.hpp"
#include "vdb/threading.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>

namespace vdb {

struct SegmentBuildOptions {
    Config config;
    SegmentId id = 0;
    std::uint32_t level = 0;
    // Unpublished staging directory on the same filesystem as the index.
    std::filesystem::path directory;
};

// Builds from read-only inputs with row-aligned metadata.
// LSM handles manifest publication.
class SegmentBuilder {
  public:
    virtual ~SegmentBuilder() = default;
    virtual StatusOr<std::shared_ptr<const Segment>> build(const VectorStore& vectors,
                                                           const MetadataStore& metadata,
                                                           const SegmentBuildOptions& options,
                                                           ExecutionContext& execution,
                                                           BuildCounters& counters) = 0;
};

} // namespace vdb
