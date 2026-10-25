#pragma once

#include "vdb/config.hpp"
#include "vdb/counters.hpp"
#include "vdb/status.hpp"
#include "vdb/types.hpp"

#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace vdb {

// Single writer, concurrent readers. Moving or destroying an Index requires exclusive access.
class Index {
  public:
    // Opens an existing index or creates one with the given configuration.
    // Existing manifests must match the persistent configuration.
    static StatusOr<Index> open(const Config& config, const std::filesystem::path& directory);
    ~Index();
    Index(Index&&) noexcept;
    Index& operator=(Index&&) noexcept;
    Index(const Index&) = delete;
    Index& operator=(const Index&) = delete;

    // Unpadded input, copied before return. Existing or tombstoned IDs return already_exists.
    Status insert(VectorView vector, VecId id, Blob metadata = {});
    // Expects row-major vectors and either no metadata or one blob per ID.
    // Validates the batch before mutation. An I/O failure may leave a committed prefix.
    Status insert_batch(std::span<const std::uint8_t> vectors, std::span<const VecId> ids,
                        std::span<const Blob> metadata = {});
    // Removing an unknown ID returns not_found. Repeated removal succeeds.
    Status remove(VecId id);

    // Returns up to k live, unique results ordered by (squared distance, id).
    StatusOr<std::vector<Result>> search(VectorView query, int k, const SearchParams& params) const;
    // The blob expires at the next metadata() call on any Index in this thread, or thread exit.
    // Returns an empty blob for a live ID without metadata.
    // Missing or deleted IDs return not_found.
    StatusOr<Blob> metadata(VecId id) const;

    Counters counters() const;
    // Makes all acknowledged mutations durable, including deletes, without sealing or compaction.
    Status flush();

  private:
    struct Impl;
    explicit Index(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace vdb
