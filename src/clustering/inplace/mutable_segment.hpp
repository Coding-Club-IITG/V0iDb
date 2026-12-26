#pragma once

#include "active_state.hpp"
#include "router.hpp"
#include "vdb/segment.hpp"
#include "vdb/threading.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <unordered_set>
#include <vector>

namespace vdb::inplace {

// The foreground pool must outlive the mutable handle. Read guards and the
// sealed handle only pin SegmentData and have no dependency on either pool.
// Release active guards on the acquiring thread. That thread must not wait
// for a writer (including calling writer methods) while holding a guard:
// a writer can already be waiting for exclusive access to the same data.
// A separate writer can seal while readers retain their guards.
// LSM partitions batches at seal_threshold. Operational failures can leave a
// committed prefix, but a rejected input batch never publishes a row.
[[nodiscard]] StatusOr<std::shared_ptr<MutableSegment>>
create_mutable_segment(SegmentId id, const Config& config, ExecutionContext& execution);

class VectorStoreImpl final : public VectorStore {
  public:
    explicit VectorStoreImpl(const ActiveState& state);
    std::uint64_t size() const noexcept override;
    std::uint32_t dimension() const noexcept override;
    std::uint32_t stride() const noexcept override;
    StatusOr<VectorView> at(RowId row) const override;
    StatusOr<VectorBlock> block(RowId first, std::size_t count) const override;
    StatusOr<VecId> id(RowId row) const override;

  private:
    const ActiveState& state_;
};

class MetadataStoreImpl final : public MetadataStore {
  public:
    explicit MetadataStoreImpl(const ActiveState& state);
    MetadataEncoding encoding() const noexcept override;
    StatusOr<Blob> at(RowId row) const override;

  private:
    friend class MutableSegmentImpl;
    // Reserve before mutation. Append exactly once after each committed row.
    Status prepare_append(std::size_t rows, std::span<const Blob> metadata);
    void append_prepared(Blob blob);

    const ActiveState& state_;
    std::vector<std::byte> bytes_;
    std::vector<std::uint64_t> offsets_; // Empty until the first nonempty blob.
};

// Stores reference state_ for their entire lifetime. Never relocate this object.
struct SegmentData {
    SegmentData(SegmentId id, const Params& params);
    SegmentData(const SegmentData&) = delete;
    SegmentData& operator=(const SegmentData&) = delete;
    SegmentData(SegmentData&&) = delete;
    SegmentData& operator=(SegmentData&&) = delete;

    const SegmentId id_;
    mutable std::shared_mutex mutex_;
    ActiveState state_;
    VectorStoreImpl vectors_;
    MetadataStoreImpl metadata_;
};

class SegmentReadImpl final : public SegmentRead {
  public:
    enum class Access { active, sealed };
    SegmentReadImpl(std::shared_ptr<const SegmentData> data, Access access);
    const VectorStore& vectors() const noexcept override;
    const MetadataStore& metadata() const noexcept override;
    routing::HierarchyView hierarchy() const noexcept override;
    std::size_t posting_count() const noexcept override;
    StatusOr<PostingView> posting(PostingId id) const override;

  private:
    // Destroy the shared lock before releasing the last possible mutex owner.
    const std::shared_ptr<const SegmentData> data_;
    std::shared_lock<std::shared_mutex> lock_;
};

class SealedSegmentImpl final : public Segment {
  public:
    SegmentId id() const noexcept override;
    StatusOr<std::unique_ptr<SegmentRead>> read() const override;

  private:
    friend class MutableSegmentImpl;
    explicit SealedSegmentImpl(std::shared_ptr<const SegmentData> data);
    std::shared_ptr<const SegmentData> data_;
};

class MutableSegmentImpl final : public MutableSegment {
  public:
    SegmentId id() const noexcept override;
    StatusOr<std::unique_ptr<SegmentRead>> read() const override;
    Status insert(VectorView vector, VecId id, Blob metadata, Counters& counters) override;
    Status insert_batch(std::span<const std::uint8_t> vectors, std::span<const VecId> ids,
                        std::span<const Blob> metadata, Counters& counters) override;
    StatusOr<std::shared_ptr<const Segment>> finalize() override;

  private:
    friend StatusOr<std::shared_ptr<MutableSegment>>
    create_mutable_segment(SegmentId id, const Config& config, ExecutionContext& execution);
    MutableSegmentImpl(SegmentId id, const Params& params, const Config& config,
                       ThreadPool& foreground);

    Status validate_batch(VectorView vectors, std::span<const VecId> ids,
                          std::span<const Blob> metadata) const;
    void reserve_rows(std::size_t required);
    Status route_one(VectorView input, RouteResult& result, Counters& counters);
    Status commit_row(VectorView input, VecId id, Blob metadata, const RouteResult* route,
                      Counters& counters);

    std::shared_ptr<SegmentData> data_;
    // Writers acquire this before data_->mutex_. Sealing needs only this mutex.
    std::mutex writer_mutex_;
    bool sealed_ = false;
    std::unordered_set<VecId> existing_ids_;
    std::size_t row_capacity_ = 0;
    const std::uint64_t seal_threshold_;
    const std::size_t metadata_size_cap_;
    ThreadPool& foreground_pool_;
    std::vector<RoutingScratch> scratch_;
    std::vector<RouteResult> routes_;
    std::uint64_t hierarchy_version_ = 0;
};

} // namespace vdb::inplace
