#pragma once

// Dependency-injected core LSM lifecycle slice (Priyangshu's module).
//
// Status: mock-backed vertical slice for testing and team seam alignment.
// Production factories for MutableSegment, SegmentBuilder, Wal, ThreadPool,
// and global Manifest are not yet present on main. Tombstones use vdb::lsm::TombstoneSet.
// This class does NOT ship default fake durability or claim production readiness.

#include "cascade.hpp"

#include "vdb/config.hpp"
#include "vdb/counters.hpp"
#include "vdb/lsm.hpp"
#include "vdb/segment.hpp"
#include "vdb/status.hpp"
#include "vdb/threading.hpp"
#include "vdb/types.hpp"
#include "vdb/wal.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace vdb::lsm {

// Factory allocating an empty MutableSegment with the core-assigned SegmentId.
using MutableSegmentFactory =
    std::function<StatusOr<std::shared_ptr<MutableSegment>>(SegmentId id)>;

struct SealCommit {
    SegmentId segment_id = 0;
    std::shared_ptr<const Segment> segment;
    Lsn sealed_through_lsn = 0; // WAL LSN covering all active ops and prior deletes.
    std::uint64_t live_vectors = 0;
    std::shared_ptr<const Tombstones> tombstones;
};

// Optional persistence seam invoked after finalize() and WAL flush.
// Returning OK confirms the sealed segment and all covered tombstones up to
// sealed_through_lsn are durably recorded elsewhere, making WAL truncation safe.
using SealPersistence = std::function<Status(const SealCommit&)>;

struct MergeInputSegment {
    std::shared_ptr<const Segment> segment;
    SegmentId id = 0;
    std::uint32_t level = 0;
};

struct MergeTaskSpec {
    MergeJobId job_id = 0;
    JobKind kind = JobKind::merge;
    std::vector<MergeInputSegment> inputs;
    SegmentId output_id = 0;
    std::uint32_t output_level = 0;
    std::shared_ptr<const Tombstones> tombstones;
};

enum class MergeOutcomeState : std::uint8_t {
    succeeded_committed,
    failed_before_commit,
    failed_after_commit,
};

struct MergeTaskResult {
    MergeOutcomeState state = MergeOutcomeState::failed_before_commit;
    Status status;
    // Non-null when state == succeeded_committed && !empty_replacement.
    std::shared_ptr<const Segment> replacement;
    bool empty_replacement = false;
    // External IDs physically dropped from inputs (must be currently tombstoned).
    std::vector<VecId> reclaimed_ids;
};

// Seam implemented in production by Rishabh's merge/manifest module, and in tests
// by deterministic doubles. Runs outside CoreLsmIndex's state mutex.
class MergeBackend {
  public:
    virtual ~MergeBackend() = default;
    virtual MergeTaskResult execute(const MergeTaskSpec& spec) = 0;
};

struct CoreLsmDependencies {
    Config config;
    MutableSegmentFactory active_factory;
    std::shared_ptr<Wal> wal;
    // Must outlive CoreLsmIndex (or call shutdown(true) before destroying it).
    ThreadPool* background_pool = nullptr;
    std::shared_ptr<MergeBackend> merge_backend;
    // Optional: if empty, WAL is never truncated on seal.
    SealPersistence seal_persistence;
};

class CoreLsmIndex final : public LsmIndex {
  public:
    static StatusOr<std::unique_ptr<CoreLsmIndex>> create(CoreLsmDependencies dependencies);

    CoreLsmIndex(const CoreLsmIndex&) = delete;
    CoreLsmIndex& operator=(const CoreLsmIndex&) = delete;
    CoreLsmIndex(CoreLsmIndex&&) = delete;
    CoreLsmIndex& operator=(CoreLsmIndex&&) = delete;
    ~CoreLsmIndex() override;

    // LsmIndex public contract.
    Status insert(VectorView vector, VecId id, Blob metadata = {}) override;
    Status insert_batch(std::span<const std::uint8_t> vectors, std::span<const VecId> ids,
                        std::span<const Blob> metadata = {}) override;
    Status remove(VecId id) override;
    StatusOr<LsmSnapshot> snapshot() const override;
    StatusOr<std::vector<std::byte>> metadata_copy(VecId id) const override;
    Counters counters() const override;
    Status flush() override;

    // Marks the index shutting down and wakes blocked inserts. When wait_for_pending
    // is true, waits on accepted background futures outside the state lock.
    Status shutdown(bool wait_for_pending = true);

    // Retries scheduling eligible merges if the cascade has unreserved groups.
    Status schedule_merges();

    // Inspection helpers for tests and teammate integration.
    [[nodiscard]] std::size_t pending_merge_count() const;
    [[nodiscard]] std::vector<CascadeEntry> cascade_entries() const;
    [[nodiscard]] CascadeMetrics cascade_metrics() const;
    [[nodiscard]] Status last_merge_status() const;
    [[nodiscard]] bool is_poisoned() const;

  private:
    struct CoreState;
    explicit CoreLsmIndex(std::shared_ptr<CoreState> state);

    void begin_shutdown_noexcept() noexcept;
    Status insert_validated_one(VectorView vector, VecId id, Blob metadata);
    Status seal_active_segment();
    Status wait_or_reject_backpressure();

    static Status schedule_ready_merges(const std::shared_ptr<CoreState>& state);
    [[nodiscard]] static Status apply_merge_result(const std::shared_ptr<CoreState>& state,
                                                   const MergeTaskSpec& spec,
                                                   const MergeTaskResult& result);

    std::shared_ptr<CoreState> state_;
};

} // namespace vdb::lsm
