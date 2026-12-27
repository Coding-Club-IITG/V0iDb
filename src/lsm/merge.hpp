#pragma once

// Zero-copy composite merge adapters and durable merge/vacuum backend
// (Rishabh's merge execution module).

#include "lsm_index.hpp"
#include "manifest.hpp"

#include "vdb/clustering.hpp"
#include "vdb/config.hpp"
#include "vdb/counters.hpp"
#include "vdb/segment.hpp"
#include "vdb/status.hpp"
#include "vdb/storage.hpp"
#include "vdb/threading.hpp"
#include "vdb/types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vdb::lsm {

struct SurvivingRowRef {
    std::uint32_t guard_index = 0;
    RowId local_row = 0;
    VecId external_id = 0;
};

// Zero-copy VectorStore view over pinned SegmentRead guards for surviving rows.
// Non-contiguous/cross-segment block() spans are assembled into a stable,
// non-evicting pool of 64-byte-aligned buffers so returned VectorBlock views
// remain valid for the store's lifetime. Requests that would exceed
// max_scratch_bytes fail cleanly with StatusCode::resource_exhausted before
// publication instead of evicting backing memory.
class CompositeVectorStore final : public VectorStore {
  public:
    static constexpr std::size_t kDefaultMaxScratchBytes = 32ULL * 1024ULL * 1024ULL;

    struct Layout {
        std::uint32_t dimension;
        std::uint32_t stride;
    };

    CompositeVectorStore(Layout layout,
                         std::shared_ptr<const std::vector<std::unique_ptr<SegmentRead>>> guards,
                         std::shared_ptr<const std::vector<SurvivingRowRef>> rows,
                         std::size_t max_scratch_bytes = kDefaultMaxScratchBytes);

    [[nodiscard]] std::uint64_t size() const noexcept override;
    [[nodiscard]] std::uint32_t dimension() const noexcept override;
    [[nodiscard]] std::uint32_t stride() const noexcept override;
    [[nodiscard]] StatusOr<VectorView> at(RowId row) const override;
    [[nodiscard]] StatusOr<VectorBlock> block(RowId first, std::size_t count) const override;
    [[nodiscard]] StatusOr<VecId> id(RowId row) const override;

    [[nodiscard]] std::size_t cached_block_count() const;
    [[nodiscard]] std::size_t cached_scratch_bytes() const;

  private:
    struct BlockKey {
        RowId first = 0;
        std::size_t count = 0;
        bool operator==(const BlockKey& other) const noexcept = default;
    };

    struct BlockKeyHash {
        std::size_t operator()(const BlockKey& k) const noexcept {
            const std::size_t h1 = std::hash<RowId>{}(k.first);
            const std::size_t h2 = std::hash<std::size_t>{}(k.count);
            return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6U) + (h1 >> 2U));
        }
    };

    struct AlignedBlockBuffer {
        BlockKey key;
        std::vector<std::uint8_t> storage;
        std::span<const std::uint8_t> aligned_view;
    };

    std::uint32_t dimension_;
    std::uint32_t stride_;
    std::size_t max_scratch_bytes_;
    std::shared_ptr<const std::vector<std::unique_ptr<SegmentRead>>> guards_;
    std::shared_ptr<const std::vector<SurvivingRowRef>> rows_;
    mutable std::mutex scratch_mu_;
    mutable std::vector<std::unique_ptr<AlignedBlockBuffer>> scratch_blocks_;
    mutable std::unordered_map<BlockKey, const AlignedBlockBuffer*, BlockKeyHash> scratch_index_;
    mutable std::size_t current_scratch_bytes_ = 0;
    mutable std::size_t reserved_scratch_bytes_ = 0;
};

// Zero-copy MetadataStore view borrowing bytes directly from pinned SegmentRead guards.
class CompositeMetadataStore final : public MetadataStore {
  public:
    CompositeMetadataStore(MetadataEncoding encoding,
                           std::shared_ptr<const std::vector<std::unique_ptr<SegmentRead>>> guards,
                           std::shared_ptr<const std::vector<SurvivingRowRef>> rows);

    [[nodiscard]] MetadataEncoding encoding() const noexcept override;
    [[nodiscard]] StatusOr<Blob> at(RowId row) const override;

  private:
    MetadataEncoding encoding_;
    std::shared_ptr<const std::vector<std::unique_ptr<SegmentRead>>> guards_;
    std::shared_ptr<const std::vector<SurvivingRowRef>> rows_;
};

// Holds pinned SegmentRead guards and surviving row mappings for a merge/vacuum build.
struct CompositeMergeView {
    std::unique_ptr<CompositeVectorStore> vectors;
    std::unique_ptr<CompositeMetadataStore> metadata;
    std::vector<VecId> reclaimed_ids;
    std::uint64_t surviving_count = 0;

    static StatusOr<CompositeMergeView> create(std::span<const MergeInputSegment> inputs,
                                               const Tombstones* tombstones,
                                               std::uint32_t expected_dimension);
};

struct PersistentMergeBackendOptions {
    Config config;
    std::shared_ptr<SegmentBuilder> builder;
    ThreadPool* foreground_pool = nullptr;
    ThreadPool* background_pool = nullptr;
    std::shared_ptr<PersistenceCoordinator> coordinator;
    bool verify_on_disk_output = true;
    // Production mode rejects non-empty merges unless builder emits valid on-disk files.
    bool require_on_disk_segments = true;
};

// Production MergeBackend:
// 1. Pins SegmentRead guards and constructs zero-copy CompositeVectorStore/MetadataStore.
// 2. Builds replacement into an unpublished staging directory via SegmentBuilder::build().
// 3. Verifies on-disk segment integrity (when written via segment_io), promotes directory,
//    and commits atomic GlobalManifest update via PersistenceCoordinator.
// 4. Cleans up unpublished staging artifacts on pre-commit failure without altering inputs.
class PersistentMergeBackend final : public MergeBackend {
  public:
    static StatusOr<std::shared_ptr<PersistentMergeBackend>>
    create(PersistentMergeBackendOptions options);

    MergeTaskResult execute(const MergeTaskSpec& spec) override;

    [[nodiscard]] BuildCounters cumulative_build_counters() const;
    [[nodiscard]] std::uint64_t completed_builds() const;

  private:
    explicit PersistentMergeBackend(PersistentMergeBackendOptions options);

    PersistentMergeBackendOptions options_;
    std::atomic<std::uint64_t> staging_attempt_{1};
    mutable std::mutex stats_mu_;
    BuildCounters cumulative_counters_;
    std::uint64_t completed_builds_ = 0;
};

} // namespace vdb::lsm
