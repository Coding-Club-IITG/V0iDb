#pragma once

#include "vdb/clustering.hpp"

namespace vdb::clustering {

// Writes to an existing staging directory and returns the reopened sealed segment.
// Its caller owns the directory and handles publication and cleanup.
class StaticSegmentBuilder final : public SegmentBuilder {
  public:
    [[nodiscard]] StatusOr<std::shared_ptr<const Segment>> build(const VectorStore& vectors,
                                                                 const MetadataStore& metadata,
                                                                 const SegmentBuildOptions& options,
                                                                 ExecutionContext& execution,
                                                                 BuildCounters& counters) override;
};

} // namespace vdb::clustering
