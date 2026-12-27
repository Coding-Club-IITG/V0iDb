#include "lsm_index.hpp"
#include "tombstones.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <future>
#include <limits>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace vdb::lsm {
namespace {

// Validates Config without linking vdb_api, keeping the library DAG acyclic
// (vdb_api -> vdb_lsm -> clustering -> vdb_internals -> vdb_contracts).
Status validate_config_local(const Config& config) {
    if (config.dimension == 0 || config.dimension > max_dimension) {
        return {StatusCode::invalid_argument, "dimension must be in [1, 33024]"};
    }
    if (config.seal_threshold == 0) {
        return {StatusCode::invalid_argument, "seal_threshold must be selected explicitly"};
    }
    if (config.durability != Durability::sync_on_write &&
        config.durability != Durability::explicit_flush) {
        return {StatusCode::invalid_argument, "select sync_on_write or explicit_flush durability"};
    }
    if (config.backpressure != Backpressure::block_inserts &&
        config.backpressure != Backpressure::reject_inserts) {
        return {StatusCode::invalid_argument,
                "select block_inserts or reject_inserts backpressure"};
    }
    if (config.branching_factor < 2 || config.merge_factor < 2) {
        return {StatusCode::invalid_argument, "branching_factor and merge_factor must be >= 2"};
    }
    if (config.foreground_threads == 0 || config.background_threads == 0) {
        return {StatusCode::invalid_argument, "both pools need at least one worker"};
    }
    if (config.max_pending_merges == 0) {
        return {StatusCode::invalid_argument, "max_pending_merges must be positive"};
    }
    return {};
}

struct SealedSegmentRecord {
    std::shared_ptr<const Segment> segment;
    std::uint32_t level = 0;
    std::uint64_t live_vectors = 0;
    std::vector<VecId> physical_ids;
};

Status consume_future(std::future<Status>& fut) {
    if (!fut.valid()) {
        return {};
    }
    try {
        return fut.get();
    } catch (const std::bad_alloc&) {
        return {StatusCode::resource_exhausted, "merge future oom"};
    } catch (const std::exception& ex) {
        try {
            return {StatusCode::internal, ex.what()};
        } catch (...) {
            return {StatusCode::internal, "merge threw"};
        }
    } catch (...) {
        return {StatusCode::internal, "merge threw"};
    }
}

std::vector<std::future<Status>> take_ready_futures(std::vector<std::future<Status>>& futures) {
    std::vector<std::future<Status>> ready;
    auto it = futures.begin();
    while (it != futures.end()) {
        if (!it->valid()) {
            it = futures.erase(it);
            continue;
        }
        if (it->wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            ready.push_back(std::move(*it));
            it = futures.erase(it);
            continue;
        }
        ++it;
    }
    return ready;
}

// Tracks CoreState pointers currently inside schedule_ready_merges() on this thread
// so inline ThreadPool::submit() implementations never recurse back into scheduling.
thread_local std::vector<const void*> g_active_schedule_states;

class ScheduleScopeGuard {
  public:
    explicit ScheduleScopeGuard(const void* state_ptr) : state_ptr_(state_ptr) {
        g_active_schedule_states.push_back(state_ptr_);
    }
    ScheduleScopeGuard(const ScheduleScopeGuard&) = delete;
    ScheduleScopeGuard& operator=(const ScheduleScopeGuard&) = delete;
    ~ScheduleScopeGuard() {
        if (!g_active_schedule_states.empty() && g_active_schedule_states.back() == state_ptr_) {
            g_active_schedule_states.pop_back();
        }
    }

  private:
    const void* state_ptr_;
};

bool is_scheduling_on_this_thread(const void* state_ptr) noexcept {
    return std::find(g_active_schedule_states.begin(), g_active_schedule_states.end(), state_ptr) !=
           g_active_schedule_states.end();
}

} // namespace

struct CoreLsmIndex::CoreState {
    CoreState(Config cfg, Cascade cascade_init, MutableSegmentFactory factory,
              std::shared_ptr<Wal> wal_handle, ThreadPool* pool,
              std::shared_ptr<MergeBackend> backend, SealPersistence on_seal,
              CoreLsmPersistenceHooks hooks_in)
        : config(cfg), active_factory(std::move(factory)), wal(std::move(wal_handle)),
          background_pool(pool), merge_backend(std::move(backend)),
          seal_persistence(std::move(on_seal)), hooks(std::move(hooks_in)),
          cascade(std::move(cascade_init)) {}

    const Config config;
    MutableSegmentFactory active_factory;
    std::shared_ptr<Wal> wal;
    ThreadPool* background_pool;
    std::shared_ptr<MergeBackend> merge_backend;
    SealPersistence seal_persistence;
    CoreLsmPersistenceHooks hooks;

    mutable std::mutex mu;
    std::condition_variable cv;

    Cascade cascade;
    Counters counters;

    SegmentId next_segment_id = 1;
    std::shared_ptr<MutableSegment> active_segment;
    SegmentId active_id = 0;
    std::uint64_t active_live_vectors = 0;
    std::vector<VecId> active_physical_ids;

    std::unordered_map<SegmentId, SealedSegmentRecord> sealed_segments;
    // Maps every physically present external ID (including tombstoned IDs) to its segment.
    std::unordered_map<VecId, SegmentId> id_owner;
    // Tracks delete LSN watermarks for IDs already reclaimed by durable merge/vacuum
    // above durable_wal_lsn so WAL replay skips already-incorporated deletes cleanly.
    std::unordered_map<VecId, Lsn> reclaimed_watermarks;
    // Lock order: CoreState::mu -> TombstoneSet::writer_mutex_ -> TombstoneSet::publish_mutex_.
    // current_tombstones caches the latest coherent published generation under CoreState::mu.
    TombstoneSet tombstones;
    std::shared_ptr<const TombstoneSnapshot> current_tombstones;

    Lsn last_wal_lsn = 0;
    Lsn last_flushed_lsn = 0;
    Lsn durable_wal_lsn = 0;

    bool poisoned = false;
    Status poison_status;
    bool shutting_down = false;
    Status last_merge_status;
    Status unreported_async_merge_error;
    // Counts threads between reserving a job under mu and either aborting a failed submit
    // or completing future registration/inline execution, preventing premature shutdown().
    std::size_t active_submissions = 0;
    std::vector<std::future<Status>> in_flight_futures;

    void poison_locked(const Status& status) {
        if (!poisoned) {
            poisoned = true;
            poison_status = status.ok()
                                ? Status{StatusCode::failed_precondition, "index state poisoned"}
                                : status;
        }
    }
};

CoreLsmIndex::CoreLsmIndex(std::shared_ptr<CoreState> state) : state_(std::move(state)) {}

void CoreLsmIndex::begin_shutdown_noexcept() noexcept {
    try {
        std::lock_guard<std::mutex> lock(state_->mu);
        state_->shutting_down = true;
        state_->cv.notify_all();
    } catch (...) { // NOLINT(bugprone-empty-catch)
        // Destructor must not throw; captured shared_ptrs still keep callbacks safe.
    }
}

CoreLsmIndex::~CoreLsmIndex() {
    // Do not block-wait inside the destructor: a unit test using a manual-completion
    // executor may destroy the index before running queued tasks. Captured shared_ptrs
    // keep callbacks memory-safe if they fire later. Call shutdown(true) explicitly to drain.
    begin_shutdown_noexcept();
}

StatusOr<std::unique_ptr<CoreLsmIndex>> CoreLsmIndex::create(CoreLsmDependencies dependencies,
                                                             CoreLsmPersistenceHooks hooks) {
    if (auto status = validate_config_local(dependencies.config); !status.ok()) {
        return status;
    }
    if (!dependencies.active_factory) {
        return Status{StatusCode::invalid_argument, "active_factory is required"};
    }
    if (!dependencies.wal) {
        return Status{StatusCode::invalid_argument, "wal is required"};
    }
    if (dependencies.background_pool == nullptr) {
        return Status{StatusCode::invalid_argument, "background_pool is required"};
    }
    if (!dependencies.merge_backend) {
        return Status{StatusCode::invalid_argument, "merge_backend is required"};
    }

    CascadeOptions cascade_options;
    cascade_options.merge_factor = dependencies.config.merge_factor;
    cascade_options.max_pending_jobs = dependencies.config.max_pending_merges;
    auto cascade_or = Cascade::create(cascade_options);
    if (!cascade_or.ok()) {
        return cascade_or.status();
    }

    auto state = std::make_shared<CoreState>(
        dependencies.config, std::move(cascade_or).value(), std::move(dependencies.active_factory),
        std::move(dependencies.wal), dependencies.background_pool,
        std::move(dependencies.merge_backend), std::move(dependencies.seal_persistence),
        std::move(hooks));

    auto initial_tombstones_or = state->tombstones.snapshot();
    if (!initial_tombstones_or.ok()) {
        return initial_tombstones_or.status();
    }
    state->current_tombstones = std::move(initial_tombstones_or).value();
    if (!state->current_tombstones) {
        return Status{StatusCode::internal, "tombstone set returned null snapshot"};
    }

    const SegmentId initial_id = state->next_segment_id++;
    auto active_or = state->active_factory(initial_id);
    if (!active_or.ok()) {
        return active_or.status();
    }
    if (!active_or.value()) {
        return Status{StatusCode::internal, "active_factory returned null segment"};
    }
    if (active_or.value()->id() != initial_id) {
        return Status{StatusCode::internal, "active_factory returned unexpected segment id"};
    }
    state->active_segment = std::move(active_or).value();
    state->active_id = initial_id;

    return std::unique_ptr<CoreLsmIndex>(new CoreLsmIndex(std::move(state)));
}

StatusOr<std::unique_ptr<CoreLsmIndex>> CoreLsmIndex::restore(CoreLsmDependencies dependencies,
                                                              CoreLsmRestoreState recovered,
                                                              CoreLsmPersistenceHooks hooks) {
    if (auto status = validate_config_local(dependencies.config); !status.ok()) {
        return status;
    }
    if (!dependencies.active_factory) {
        return Status{StatusCode::invalid_argument, "active_factory is required"};
    }
    if (!dependencies.wal) {
        return Status{StatusCode::invalid_argument, "wal is required"};
    }
    if (dependencies.background_pool == nullptr) {
        return Status{StatusCode::invalid_argument, "background_pool is required"};
    }
    if (!dependencies.merge_backend) {
        return Status{StatusCode::invalid_argument, "merge_backend is required"};
    }
    if (recovered.next_segment_id == 0U) {
        return Status{StatusCode::invalid_argument, "recovered next_segment_id must be positive"};
    }

    CascadeOptions cascade_options;
    cascade_options.merge_factor = dependencies.config.merge_factor;
    cascade_options.max_pending_jobs = dependencies.config.max_pending_merges;
    auto cascade_or = Cascade::create(cascade_options);
    if (!cascade_or.ok()) {
        return cascade_or.status();
    }

    auto state = std::make_shared<CoreState>(
        dependencies.config, std::move(cascade_or).value(), std::move(dependencies.active_factory),
        std::move(dependencies.wal), dependencies.background_pool,
        std::move(dependencies.merge_backend), std::move(dependencies.seal_persistence),
        std::move(hooks));

    if (!recovered.tombstone_ids.empty()) {
        if (auto st = state->tombstones.add_batch(recovered.tombstone_ids); !st.ok()) {
            return st;
        }
    }
    auto snap_or = state->tombstones.snapshot();
    if (!snap_or.ok() || !snap_or.value()) {
        return !snap_or.ok() ? snap_or.status()
                             : Status{StatusCode::internal, "tombstone set returned null snapshot"};
    }
    state->current_tombstones = std::move(snap_or).value();

    SegmentId max_restored_id = 0;
    for (auto& seg : recovered.sealed_segments) {
        if (seg.id == 0U || seg.id >= recovered.next_segment_id) {
            return Status{StatusCode::invalid_argument,
                          "restored segment id out of bounds relative to next_segment_id"};
        }
        if (!seg.segment || seg.segment->id() != seg.id) {
            return Status{StatusCode::invalid_argument,
                          "restored segment handle is null or id mismatch"};
        }
        if (auto st = state->cascade.restore_segment(seg.id, seg.level, seg.physical_ids.size());
            !st.ok()) {
            return st;
        }

        std::uint64_t live = 0;
        for (const VecId ext_id : seg.physical_ids) {
            if (!state->id_owner.emplace(ext_id, seg.id).second) {
                return Status{StatusCode::corrupt_data,
                              "duplicate physical vector id across restored segments"};
            }
            if (!state->current_tombstones->contains(ext_id)) {
                ++live;
            }
        }
        max_restored_id = std::max(max_restored_id, seg.id);

        SealedSegmentRecord rec;
        rec.segment = std::move(seg.segment);
        rec.level = seg.level;
        rec.live_vectors = live;
        rec.physical_ids = std::move(seg.physical_ids);
        state->sealed_segments.emplace(seg.id, std::move(rec));
    }

    state->next_segment_id = std::max(recovered.next_segment_id, max_restored_id + 1U);
    state->durable_wal_lsn = recovered.wal_checkpoint_lsn;
    for (const auto& wm : recovered.reclaimed_watermarks) {
        if (wm.wal_lsn > state->durable_wal_lsn) {
            state->reclaimed_watermarks[wm.id] =
                std::max(state->reclaimed_watermarks[wm.id], wm.wal_lsn);
        }
    }

    if (recovered.active_segment) {
        if (recovered.active_id == 0U || recovered.active_segment->id() != recovered.active_id ||
            state->sealed_segments.contains(recovered.active_id)) {
            return Status{StatusCode::invalid_argument,
                          "restored active segment id invalid or collides with sealed segment"};
        }
        std::uint64_t active_live = 0;
        for (const VecId ext_id : recovered.active_physical_ids) {
            if (!state->id_owner.emplace(ext_id, recovered.active_id).second) {
                return Status{StatusCode::corrupt_data,
                              "duplicate physical vector id in restored active segment"};
            }
            if (!state->current_tombstones->contains(ext_id)) {
                ++active_live;
            }
        }
        state->next_segment_id = std::max(state->next_segment_id, recovered.active_id + 1U);
        state->active_segment = std::move(recovered.active_segment);
        state->active_id = recovered.active_id;
        state->active_physical_ids = std::move(recovered.active_physical_ids);
        state->active_live_vectors = active_live;
    } else {
        const SegmentId fresh_active_id = state->next_segment_id++;
        auto active_or = state->active_factory(fresh_active_id);
        if (!active_or.ok()) {
            return active_or.status();
        }
        if (!active_or.value() || active_or.value()->id() != fresh_active_id) {
            return Status{StatusCode::internal,
                          "active_factory returned null or unexpected segment id"};
        }
        state->active_segment = std::move(active_or).value();
        state->active_id = fresh_active_id;
    }

    state->last_wal_lsn = std::max(recovered.wal_checkpoint_lsn, recovered.last_wal_lsn);
    state->last_flushed_lsn = std::max(recovered.wal_flushed_lsn, state->last_wal_lsn);

    return std::unique_ptr<CoreLsmIndex>(new CoreLsmIndex(std::move(state)));
}

Status CoreLsmIndex::wait_or_reject_backpressure() {
    std::unique_lock<std::mutex> lock(state_->mu);
    if (state_->shutting_down) {
        return {StatusCode::unavailable, "index is shutting down"};
    }
    if (state_->poisoned) {
        return state_->poison_status;
    }
    if (state_->cascade.pending_count() < state_->config.max_pending_merges) {
        return {};
    }
    if (state_->config.backpressure == Backpressure::reject_inserts) {
        return {StatusCode::unavailable, "pending merge limit reached"};
    }
    state_->cv.wait(lock, [this]() {
        return state_->shutting_down || state_->poisoned ||
               state_->cascade.pending_count() < state_->config.max_pending_merges;
    });
    if (state_->shutting_down) {
        return {StatusCode::unavailable, "index is shutting down"};
    }
    if (state_->poisoned) {
        return state_->poison_status;
    }
    return {};
}

Status CoreLsmIndex::insert_validated_one(VectorView vector, VecId id, Blob metadata) {
    if (auto status = wait_or_reject_backpressure(); !status.ok()) {
        return status;
    }

    std::shared_ptr<MutableSegment> active;
    SegmentId active_id = 0;
    {
        std::lock_guard<std::mutex> lock(state_->mu);
        if (state_->shutting_down) {
            return {StatusCode::unavailable, "index is shutting down"};
        }
        if (state_->poisoned) {
            return state_->poison_status;
        }
        if (!state_->active_segment) {
            return {StatusCode::failed_precondition, "no active segment available"};
        }
        if (state_->id_owner.contains(id)) {
            return {StatusCode::already_exists, "vector id already present: " + std::to_string(id)};
        }
        active = state_->active_segment;
        active_id = state_->active_id;
    }

    WalRecordView record;
    record.sequence = 0;
    record.operation = WalOperation::insert;
    record.id = id;
    record.vector = vector;
    record.metadata = metadata;

    // Failed WAL append does not poison because nothing was logged or applied.
    const auto lsn_or = state_->wal->append(record);
    if (!lsn_or.ok()) {
        return lsn_or.status();
    }
    const Lsn lsn = lsn_or.value();
    {
        std::lock_guard<std::mutex> lock(state_->mu);
        state_->last_wal_lsn = std::max(state_->last_wal_lsn, lsn);
    }

    if (state_->config.durability == Durability::sync_on_write) {
        if (auto status = state_->wal->flush(lsn); !status.ok()) {
            std::lock_guard<std::mutex> lock(state_->mu);
            state_->poison_locked(status);
            state_->cv.notify_all();
            return status;
        }
        std::lock_guard<std::mutex> lock(state_->mu);
        state_->last_flushed_lsn = std::max(state_->last_flushed_lsn, lsn);
    }

    Counters local_counters;
    if (auto status = active->insert(vector, id, metadata, local_counters); !status.ok()) {
        // WAL already contains this record; require recovery rather than diverging silently.
        std::lock_guard<std::mutex> lock(state_->mu);
        state_->poison_locked(status);
        state_->cv.notify_all();
        return status;
    }

    bool should_seal = false;
    {
        std::lock_guard<std::mutex> lock(state_->mu);
        state_->counters.scan_distances += local_counters.scan_distances;
        state_->counters.centroid_distances += local_counters.centroid_distances;
        state_->counters.pages_touched += local_counters.pages_touched;
        state_->counters.vectors_scanned += local_counters.vectors_scanned;
        state_->counters.postings_scanned += local_counters.postings_scanned;
        state_->counters.displaced_vectors += local_counters.displaced_vectors;
        state_->counters.splits += local_counters.splits;
        state_->counters.repair_candidates += local_counters.repair_candidates;
        state_->counters.boundary_checks += local_counters.boundary_checks;
        state_->counters.boundary_misses += local_counters.boundary_misses;
        state_->counters.retained_candidates_exhausted +=
            local_counters.retained_candidates_exhausted;

        state_->id_owner.emplace(id, active_id);
        state_->active_physical_ids.push_back(id);
        ++state_->active_live_vectors;
        should_seal = state_->active_physical_ids.size() >= state_->config.seal_threshold;
    }

    if (should_seal) {
        return seal_active_segment();
    }
    return {};
}

Status CoreLsmIndex::apply_insert_to_active(VectorView vector, VecId id, Blob metadata, Lsn wal_lsn,
                                            bool from_replay) {
    (void)from_replay;
    std::shared_ptr<MutableSegment> active;
    {
        std::lock_guard<std::mutex> lock(state_->mu);
        if (state_->shutting_down) {
            return {StatusCode::unavailable, "index is shutting down"};
        }
        if (state_->poisoned) {
            return state_->poison_status;
        }
        if (!state_->active_segment) {
            return {StatusCode::failed_precondition, "no active segment available"};
        }
        if (state_->id_owner.contains(id)) {
            return {StatusCode::already_exists, "vector id already present: " + std::to_string(id)};
        }
        active = state_->active_segment;
    }
    Counters local_counters;
    if (auto status = active->insert(vector, id, metadata, local_counters); !status.ok()) {
        std::lock_guard<std::mutex> lock(state_->mu);
        state_->poison_locked(status);
        state_->cv.notify_all();
        return status;
    }
    bool should_seal = false;
    {
        std::lock_guard<std::mutex> lock(state_->mu);
        state_->counters.scan_distances += local_counters.scan_distances;
        state_->counters.centroid_distances += local_counters.centroid_distances;
        state_->counters.pages_touched += local_counters.pages_touched;
        state_->counters.vectors_scanned += local_counters.vectors_scanned;
        state_->counters.postings_scanned += local_counters.postings_scanned;
        state_->counters.displaced_vectors += local_counters.displaced_vectors;
        state_->counters.splits += local_counters.splits;
        state_->counters.repair_candidates += local_counters.repair_candidates;
        state_->counters.boundary_checks += local_counters.boundary_checks;
        state_->counters.boundary_misses += local_counters.boundary_misses;
        state_->counters.retained_candidates_exhausted +=
            local_counters.retained_candidates_exhausted;
        state_->last_wal_lsn = std::max(state_->last_wal_lsn, wal_lsn);
        state_->last_flushed_lsn = std::max(state_->last_flushed_lsn, wal_lsn);
        state_->id_owner.emplace(id, state_->active_id);
        state_->active_physical_ids.push_back(id);
        ++state_->active_live_vectors;
        should_seal = state_->active_physical_ids.size() >= state_->config.seal_threshold;
    }
    if (should_seal) {
        return seal_active_segment();
    }
    return {};
}

Status CoreLsmIndex::seal_active_segment() {
    std::shared_ptr<MutableSegment> old_active;
    SegmentId old_id = 0;
    Lsn sealed_through_lsn = 0;
    std::uint64_t live_vectors = 0;
    std::shared_ptr<const Tombstones> tombstones;
    std::uint64_t seal_token = 0;
    bool has_seal_token = false;
    {
        std::lock_guard<std::mutex> lock(state_->mu);
        if (state_->shutting_down) {
            return {StatusCode::unavailable, "index is shutting down"};
        }
        if (state_->poisoned) {
            return state_->poison_status;
        }
        if (!state_->active_segment) {
            return {StatusCode::failed_precondition, "no active segment available"};
        }
        old_active = state_->active_segment;
        old_id = state_->active_id;
        sealed_through_lsn = state_->last_wal_lsn;
        live_vectors = state_->active_live_vectors;
        tombstones = state_->current_tombstones;
        if (state_->hooks.begin_seal_token) {
            seal_token = state_->hooks.begin_seal_token();
            has_seal_token = true;
        }
    }

    auto sealed_or = old_active->finalize();
    if (!sealed_or.ok()) {
        // finalize() may have left the active segment partially sealed or immutable;
        // poison so subsequent writes cannot proceed against it.
        const Status& err = sealed_or.status();
        std::lock_guard<std::mutex> lock(state_->mu);
        state_->poison_locked(err);
        state_->cv.notify_all();
        return err;
    }
    auto sealed = std::move(sealed_or).value();
    if (!sealed || sealed->id() != old_id) {
        const Status err{StatusCode::internal, "finalize() returned invalid segment"};
        std::lock_guard<std::mutex> lock(state_->mu);
        state_->poison_locked(err);
        state_->cv.notify_all();
        return err;
    }

    const bool has_seal_persist = static_cast<bool>(state_->hooks.seal_persistence_with_token) ||
                                  static_cast<bool>(state_->seal_persistence);
    bool truncate_safe = false;
    if (has_seal_persist) {
        if (sealed_through_lsn > 0) {
            if (auto status = state_->wal->flush(sealed_through_lsn); !status.ok()) {
                std::lock_guard<std::mutex> lock(state_->mu);
                state_->poison_locked(status);
                state_->cv.notify_all();
                return status;
            }
            std::lock_guard<std::mutex> lock(state_->mu);
            state_->last_flushed_lsn = std::max(state_->last_flushed_lsn, sealed_through_lsn);
        }
        const SealCommit commit{old_id, sealed, sealed_through_lsn, live_vectors, tombstones};
        const Status persist_status =
            (has_seal_token && state_->hooks.seal_persistence_with_token)
                ? state_->hooks.seal_persistence_with_token(commit, seal_token)
                : state_->seal_persistence(commit);
        if (!persist_status.ok()) {
            // old_active is already finalized (immutable); keep it readable and poison writes.
            std::lock_guard<std::mutex> lock(state_->mu);
            state_->poison_locked(persist_status);
            state_->cv.notify_all();
            return persist_status;
        }
        truncate_safe = sealed_through_lsn > 0;
    }

    if (state_->hooks.seal_segment_tracker) {
        auto tracked_or = state_->hooks.seal_segment_tracker(old_id, std::move(sealed));
        if (!tracked_or.ok() || !tracked_or.value()) {
            const Status err =
                !tracked_or.ok()
                    ? tracked_or.status()
                    : Status{StatusCode::internal, "seal_segment_tracker returned null segment"};
            std::lock_guard<std::mutex> lock(state_->mu);
            state_->poison_locked(err);
            state_->cv.notify_all();
            return err;
        }
        sealed = std::move(tracked_or).value();
    }

    SegmentId new_active_id = 0;
    {
        std::lock_guard<std::mutex> lock(state_->mu);
        const Status register_status =
            state_->cascade.register_sealed(old_id, state_->active_physical_ids.size());
        if (!register_status.ok()) {
            // Keep old_active visible for reads while blocking further writes.
            state_->poison_locked(register_status);
            state_->cv.notify_all();
            return register_status;
        }

        if (has_seal_persist) {
            state_->durable_wal_lsn = std::max(state_->durable_wal_lsn, sealed_through_lsn);
            std::erase_if(state_->reclaimed_watermarks,
                          [&](const auto& kv) { return kv.second <= state_->durable_wal_lsn; });
        }

        SealedSegmentRecord rec;
        rec.segment = std::move(sealed);
        rec.level = 0;
        rec.live_vectors = state_->active_live_vectors;
        rec.physical_ids = std::move(state_->active_physical_ids);
        state_->active_physical_ids.clear();
        state_->active_live_vectors = 0;
        state_->active_segment.reset();
        state_->active_id = 0;
        state_->sealed_segments.emplace(old_id, std::move(rec));
        new_active_id = state_->next_segment_id++;
    }

    if (truncate_safe) {
        // Persist the conservative truncation boundary BEFORE reclaiming WAL bytes so a
        // failure during boundary commit never drops WAL history, and a failure during
        // truncate leaves the boundary conservatively advanced (never falsely claiming
        // older checkpoints remain restorable).
        if (state_->hooks.prepare_wal_truncation) {
            if (auto rec_st = state_->hooks.prepare_wal_truncation(sealed_through_lsn);
                !rec_st.ok()) {
                std::lock_guard<std::mutex> lock(state_->mu);
                state_->poison_locked(rec_st);
                state_->cv.notify_all();
                return rec_st;
            }
        }
        if (auto truncate_status = state_->wal->truncate(sealed_through_lsn);
            !truncate_status.ok()) {
            // old_id is safely recorded in sealed_segments and cascade, and active_segment
            // is null. Poison rather than continuing writes against a failing WAL.
            std::lock_guard<std::mutex> lock(state_->mu);
            state_->poison_locked(truncate_status);
            state_->cv.notify_all();
            return truncate_status;
        }
    }

    auto next_active_or = state_->active_factory(new_active_id);
    if (!next_active_or.ok() || !next_active_or.value() ||
        next_active_or.value()->id() != new_active_id) {
        const Status err = !next_active_or.ok()
                               ? next_active_or.status()
                               : Status{StatusCode::internal,
                                        "active_factory returned invalid replacement segment"};
        std::lock_guard<std::mutex> lock(state_->mu);
        state_->poison_locked(err);
        state_->cv.notify_all();
        return err;
    }

    {
        std::lock_guard<std::mutex> lock(state_->mu);
        state_->active_segment = std::move(next_active_or).value();
        state_->active_id = new_active_id;
    }

    // Background scheduling/pre-commit failure must not fail an already-committed insert/seal;
    // callers observe merge failures through last_merge_status() and can retry via
    // schedule_merges().
    (void)schedule_ready_merges(state_);
    return {};
}

Status CoreLsmIndex::insert(VectorView vector, VecId id, Blob metadata) {
    if (vector.size() != state_->config.dimension) {
        return {StatusCode::invalid_argument, "vector dimension mismatch"};
    }
    if (metadata.size() > state_->config.metadata_size_cap) {
        return {StatusCode::invalid_argument, "metadata exceeds metadata_size_cap"};
    }
    return insert_validated_one(vector, id, metadata);
}

Status CoreLsmIndex::insert_batch(std::span<const std::uint8_t> vectors, std::span<const VecId> ids,
                                  std::span<const Blob> metadata) {
    if (ids.empty()) {
        if (!vectors.empty() || !metadata.empty()) {
            return {StatusCode::invalid_argument,
                    "empty batch must have empty vectors and metadata"};
        }
        return {};
    }

    const std::size_t dim = state_->config.dimension;
    if (ids.size() > std::numeric_limits<std::size_t>::max() / dim ||
        vectors.size() != ids.size() * dim) {
        return {StatusCode::invalid_argument, "vectors size must equal ids.size() * dimension"};
    }
    if (!metadata.empty() && metadata.size() != ids.size()) {
        return {StatusCode::invalid_argument, "metadata must be empty or match ids.size()"};
    }

    std::unordered_set<VecId> seen;
    seen.reserve(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (!seen.insert(ids[i]).second) {
            return {StatusCode::invalid_argument, "duplicate id in batch"};
        }
        if (!metadata.empty() && metadata[i].size() > state_->config.metadata_size_cap) {
            return {StatusCode::invalid_argument, "metadata exceeds metadata_size_cap"};
        }
    }

    {
        std::lock_guard<std::mutex> lock(state_->mu);
        if (state_->shutting_down) {
            return {StatusCode::unavailable, "index is shutting down"};
        }
        if (state_->poisoned) {
            return state_->poison_status;
        }
        for (const VecId id : ids) {
            if (state_->id_owner.contains(id)) {
                return {StatusCode::already_exists,
                        "vector id already present: " + std::to_string(id)};
            }
        }
    }

    // Applies item-by-item after prevalidation so crossing seal thresholds and operational
    // failures preserve exact valid-prefix semantics.
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const VectorView vec = vectors.subspan(i * dim, dim);
        const Blob meta = metadata.empty() ? Blob{} : metadata[i];
        if (auto status = insert_validated_one(vec, ids[i], meta); !status.ok()) {
            return status;
        }
    }
    return {};
}

Status CoreLsmIndex::remove(VecId id) {
    {
        std::lock_guard<std::mutex> lock(state_->mu);
        if (state_->shutting_down) {
            return {StatusCode::unavailable, "index is shutting down"};
        }
        if (state_->poisoned) {
            return state_->poison_status;
        }
        if (!state_->id_owner.contains(id)) {
            return {StatusCode::not_found, "vector id not found: " + std::to_string(id)};
        }
        if (state_->current_tombstones->contains(id)) {
            return {};
        }
    }

    WalRecordView record;
    record.sequence = 0;
    record.operation = WalOperation::remove;
    record.id = id;
    const auto lsn_or = state_->wal->append(record);
    if (!lsn_or.ok()) {
        return lsn_or.status();
    }
    const Lsn lsn = lsn_or.value();
    {
        std::lock_guard<std::mutex> lock(state_->mu);
        state_->last_wal_lsn = std::max(state_->last_wal_lsn, lsn);
    }

    if (state_->config.durability == Durability::sync_on_write) {
        if (auto status = state_->wal->flush(lsn); !status.ok()) {
            std::lock_guard<std::mutex> lock(state_->mu);
            state_->poison_locked(status);
            state_->cv.notify_all();
            return status;
        }
        std::lock_guard<std::mutex> lock(state_->mu);
        state_->last_flushed_lsn = std::max(state_->last_flushed_lsn, lsn);
    }

    std::lock_guard<std::mutex> lock(state_->mu);
    if (state_->poisoned) {
        return state_->poison_status;
    }
    return apply_remove_to_state(id, lsn);
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
Status CoreLsmIndex::apply_remove_to_state(VecId id, Lsn wal_lsn) {
    state_->last_wal_lsn = std::max(state_->last_wal_lsn, wal_lsn);
    if (state_->current_tombstones->contains(id)) {
        return {};
    }
    // Re-resolve ownership in case a concurrent merge moved this ID while WAL ran.
    const auto owner_it = state_->id_owner.find(id);
    if (owner_it == state_->id_owner.end()) {
        const Status err{StatusCode::internal,
                         "vector vanished before tombstone could be recorded"};
        state_->poison_locked(err);
        state_->cv.notify_all();
        return err;
    }
    const SegmentId owner_id = owner_it->second;
    std::uint64_t* live_count = nullptr;
    if (owner_id == state_->active_id && state_->active_segment) {
        live_count = &state_->active_live_vectors;
    } else if (const auto seg_it = state_->sealed_segments.find(owner_id);
               seg_it != state_->sealed_segments.end()) {
        live_count = &seg_it->second.live_vectors;
    }
    if (live_count == nullptr || *live_count == 0) {
        const Status err{StatusCode::internal,
                         "owning segment live count missing or already zero during remove"};
        state_->poison_locked(err);
        state_->cv.notify_all();
        return err;
    }

    if (auto add_status = state_->tombstones.add(id); !add_status.ok()) {
        state_->poison_locked(add_status);
        state_->cv.notify_all();
        return add_status;
    }
    auto next_snap_or = state_->tombstones.snapshot();
    if (!next_snap_or.ok() || !next_snap_or.value()) {
        // TombstoneSet advanced, while current_tombstones and live_count remain
        // mutually coherent at the prior generation. Poison so no future mutation
        // observes the diverged owner.
        const Status err = !next_snap_or.ok() ? next_snap_or.status()
                                              : Status{StatusCode::internal,
                                                       "tombstone set returned null snapshot"};
        state_->poison_locked(err);
        state_->cv.notify_all();
        return err;
    }

    state_->current_tombstones = std::move(next_snap_or).value();
    --(*live_count);
    return {};
}

Status CoreLsmIndex::replay_record(const WalRecordView& record) {
    if (record.operation == WalOperation::insert) {
        if (record.vector.size() != state_->config.dimension) {
            return {StatusCode::corrupt_data, "replayed WAL insert has wrong dimension"};
        }
        if (record.metadata.size() > state_->config.metadata_size_cap) {
            return {StatusCode::corrupt_data, "replayed WAL insert metadata exceeds cap"};
        }
        return apply_insert_to_active(record.vector, record.id, record.metadata, record.sequence,
                                      /*from_replay=*/true);
    }
    if (record.operation == WalOperation::remove) {
        if (!record.vector.empty() || !record.metadata.empty()) {
            return {StatusCode::corrupt_data,
                    "replayed WAL remove must not carry vector or metadata"};
        }
        std::lock_guard<std::mutex> lock(state_->mu);
        if (state_->shutting_down) {
            return {StatusCode::unavailable, "index is shutting down"};
        }
        if (state_->poisoned) {
            return state_->poison_status;
        }
        if (!state_->id_owner.contains(record.id)) {
            const auto wm_it = state_->reclaimed_watermarks.find(record.id);
            if (wm_it != state_->reclaimed_watermarks.end() && record.sequence <= wm_it->second) {
                state_->last_wal_lsn = std::max(state_->last_wal_lsn, record.sequence);
                state_->last_flushed_lsn = std::max(state_->last_flushed_lsn, record.sequence);
                return {};
            }
            return {StatusCode::not_found, "replayed remove references unknown vector id"};
        }
        state_->last_flushed_lsn = std::max(state_->last_flushed_lsn, record.sequence);
        return apply_remove_to_state(record.id, record.sequence);
    }
    return {StatusCode::corrupt_data, "unknown WAL operation during replay"};
}

StatusOr<LsmSnapshot> CoreLsmIndex::snapshot() const {
    std::lock_guard<std::mutex> lock(state_->mu);
    LsmSnapshot snap;
    snap.tombstones = state_->current_tombstones;
    snap.units.reserve(state_->sealed_segments.size() + (state_->active_segment ? 1 : 0));

    for (const auto& entry : state_->cascade.live_entries()) {
        const auto seg_it = state_->sealed_segments.find(entry.id);
        if (seg_it == state_->sealed_segments.end()) {
            return Status{StatusCode::internal, "cascade references missing sealed segment"};
        }
        LiveUnit unit;
        unit.segment = seg_it->second.segment;
        unit.live_vectors = seg_it->second.live_vectors;
        unit.level = entry.level;
        unit.active = false;
        snap.units.push_back(std::move(unit));
    }

    if (state_->active_segment) {
        LiveUnit active_unit;
        active_unit.segment = state_->active_segment;
        active_unit.live_vectors = state_->active_live_vectors;
        active_unit.level = 0;
        active_unit.active = true;
        snap.units.push_back(std::move(active_unit));
    }

    return snap;
}

StatusOr<std::vector<std::byte>> CoreLsmIndex::metadata_copy(VecId id) const {
    std::shared_ptr<const Segment> segment;
    {
        std::lock_guard<std::mutex> lock(state_->mu);
        if (state_->current_tombstones->contains(id)) {
            return Status{StatusCode::not_found, "vector id is deleted"};
        }
        const auto owner_it = state_->id_owner.find(id);
        if (owner_it == state_->id_owner.end()) {
            return Status{StatusCode::not_found, "vector id not found"};
        }
        if (owner_it->second == state_->active_id && state_->active_segment) {
            segment = state_->active_segment;
        } else if (const auto seg_it = state_->sealed_segments.find(owner_it->second);
                   seg_it != state_->sealed_segments.end()) {
            segment = seg_it->second.segment;
        } else {
            return Status{StatusCode::internal, "owning segment handle missing"};
        }
    }

    auto read_or = segment->read();
    if (!read_or.ok()) {
        return read_or.status();
    }
    const auto& guard = read_or.value();
    const VectorStore& vectors = guard->vectors();
    const std::uint64_t count = vectors.size();
    for (std::uint64_t row = 0; row < count; ++row) {
        if (row > std::numeric_limits<RowId>::max()) {
            return Status{StatusCode::internal, "segment row count exceeds RowId"};
        }
        const auto row_id_or = vectors.id(static_cast<RowId>(row));
        if (!row_id_or.ok()) {
            return row_id_or.status();
        }
        if (row_id_or.value() == id) {
            const auto blob_or = guard->metadata().at(static_cast<RowId>(row));
            if (!blob_or.ok()) {
                return blob_or.status();
            }
            const Blob blob = blob_or.value();
            return std::vector<std::byte>(blob.begin(), blob.end());
        }
    }
    return Status{StatusCode::not_found, "vector id missing from owning segment"};
}

Counters CoreLsmIndex::counters() const {
    std::lock_guard<std::mutex> lock(state_->mu);
    return state_->counters;
}

Status CoreLsmIndex::flush() {
    Lsn target = 0;
    {
        std::lock_guard<std::mutex> lock(state_->mu);
        if (state_->shutting_down) {
            return {StatusCode::unavailable, "index is shutting down"};
        }
        if (state_->poisoned) {
            return state_->poison_status;
        }
        if (state_->last_wal_lsn <= state_->last_flushed_lsn) {
            return {};
        }
        target = state_->last_wal_lsn;
    }

    if (auto status = state_->wal->flush(target); !status.ok()) {
        return status;
    }

    std::lock_guard<std::mutex> lock(state_->mu);
    state_->last_flushed_lsn = std::max(state_->last_flushed_lsn, target);
    return {};
}

Status CoreLsmIndex::shutdown(bool wait_for_pending) {
    Status first_error;
    std::unique_lock<std::mutex> lock(state_->mu);
    state_->shutting_down = true;
    state_->cv.notify_all();
    if (!wait_for_pending) {
        return {};
    }

    while (true) {
        if (!state_->in_flight_futures.empty()) {
            std::vector<std::future<Status>> futures = std::move(state_->in_flight_futures);
            state_->in_flight_futures.clear();
            lock.unlock();
            for (auto& fut : futures) {
                const Status task_status = consume_future(fut);
                if (!task_status.ok() && first_error.ok()) {
                    first_error = task_status;
                }
            }
            lock.lock();
            continue;
        }
        if (state_->active_submissions > 0) {
            state_->cv.wait(lock, [this]() {
                return !state_->in_flight_futures.empty() || state_->active_submissions == 0;
            });
            continue;
        }
        break;
    }
    if (first_error.ok() && !state_->unreported_async_merge_error.ok()) {
        first_error = state_->unreported_async_merge_error;
    }
    state_->unreported_async_merge_error = {};
    return first_error;
}

Status CoreLsmIndex::schedule_merges() {
    return schedule_ready_merges(state_);
}

Status CoreLsmIndex::schedule_vacuum(SegmentId segment_id) {
    // Consume any already-completed async futures outside state_->mu before reserving so
    // task failures and exceptions are never silently discarded.
    {
        std::vector<std::future<Status>> ready;
        {
            std::lock_guard<std::mutex> lock(state_->mu);
            ready = take_ready_futures(state_->in_flight_futures);
        }
        Status first_drained_err;
        for (auto& fut : ready) {
            const Status st = consume_future(fut);
            if (!st.ok() && first_drained_err.ok()) {
                first_drained_err = st;
            }
        }
        if (!first_drained_err.ok()) {
            std::lock_guard<std::mutex> lock(state_->mu);
            if (!state_->poisoned) {
                state_->last_merge_status = first_drained_err;
            }
            if (state_->unreported_async_merge_error.ok()) {
                state_->unreported_async_merge_error = first_drained_err;
            }
        }
    }

    MergeTaskSpec spec;
    {
        std::lock_guard<std::mutex> lock(state_->mu);
        if (state_->shutting_down) {
            return {StatusCode::unavailable, "index is shutting down"};
        }
        if (state_->poisoned) {
            return state_->poison_status;
        }
        auto job_or = state_->cascade.reserve_single(segment_id);
        if (!job_or.ok()) {
            return job_or.status();
        }
        const MergeJob job = std::move(job_or).value();
        const auto seg_it = state_->sealed_segments.find(segment_id);
        if (seg_it == state_->sealed_segments.end()) {
            const Status err{StatusCode::internal, "reserved vacuum segment missing"};
            (void)state_->cascade.abort_job(job.job_id);
            state_->poison_locked(err);
            state_->cv.notify_all();
            return err;
        }
        spec.job_id = job.job_id;
        spec.kind = job.kind;
        spec.output_id = state_->next_segment_id++;
        spec.output_level = job.output_level;
        spec.tombstones = state_->current_tombstones;
        spec.snapshot_wal_lsn = state_->last_wal_lsn;
        spec.inputs.push_back(
            MergeInputSegment{seg_it->second.segment, segment_id, job.input_level});
        ++state_->active_submissions;
    }

    auto inline_or = submit_reserved_job(state_, std::move(spec));
    if (!inline_or.ok()) {
        return inline_or.status();
    }
    return {};
}

StatusOr<bool> CoreLsmIndex::submit_reserved_job(const std::shared_ptr<CoreState>& state,
                                                 MergeTaskSpec spec) {
    // Ensures active_submissions and the reservation are cleaned up if submit() throws.
    struct SubmissionCleanup {
        const std::shared_ptr<CoreState>& state;
        MergeJobId job_id;
        bool committed = false;
        ~SubmissionCleanup() {
            if (committed) {
                return;
            }
            try {
                std::lock_guard<std::mutex> lock(state->mu);
                (void)state->cascade.abort_job(job_id);
                if (state->active_submissions > 0) {
                    --state->active_submissions;
                }
                state->cv.notify_all();
            } catch (...) { // NOLINT(bugprone-empty-catch)
                // Unwinding cleanup must not terminate.
            }
        }
    } cleanup{state, spec.job_id, false};

    // Capture weak_ptr so in_flight_futures -> packaged_task -> lambda never forms a
    // reference cycle with CoreState (preventing leaks if shutdown(true) is omitted).
    const std::weak_ptr<CoreState> weak_state = state;
    // Submit WITHOUT holding state->mu so inline executors cannot deadlock.
    auto fut_or = state->background_pool->submit([weak_state, spec = std::move(spec)]() -> Status {
        std::shared_ptr<CoreState> task_state = weak_state.lock();
        if (!task_state) {
            return {StatusCode::unavailable, "index destroyed"};
        }
        {
            std::lock_guard<std::mutex> lock(task_state->mu);
            if (task_state->shutting_down || task_state->poisoned) {
                (void)task_state->cascade.abort_job(spec.job_id);
                const Status err = task_state->poisoned
                                       ? task_state->poison_status
                                       : Status{StatusCode::unavailable, "index shutting down"};
                task_state->last_merge_status = err;
                task_state->cv.notify_all();
                return err;
            }
        }

        MergeTaskResult result;
        try {
            result = task_state->merge_backend->execute(spec);
        } catch (const std::bad_alloc&) {
            const Status err{StatusCode::resource_exhausted, "merge backend oom"};
            std::lock_guard<std::mutex> lock(task_state->mu);
            task_state->last_merge_status = err;
            task_state->poison_locked(err);
            task_state->cv.notify_all();
            return err;
        } catch (...) {
            // An uncaught exception from execute() has an uncertain durable commit outcome;
            // poison rather than blindly releasing/rescheduling the reservation.
            const Status err{StatusCode::internal, "merge threw"};
            std::lock_guard<std::mutex> lock(task_state->mu);
            task_state->last_merge_status = err;
            task_state->poison_locked(err);
            task_state->cv.notify_all();
            return err;
        }
        Status apply_status = apply_merge_result(task_state, spec, result);
        if (!apply_status.ok()) {
            return apply_status;
        }

        // Inline executors return into the caller's iterative loop instead of recursing;
        // async worker threads drain newly eligible carries here.
        if (!is_scheduling_on_this_thread(task_state.get())) {
            // Follow-up scheduling failure is recorded in state->last_merge_status;
            // this job itself committed cleanly.
            (void)schedule_ready_merges(task_state);
        }
        return {};
    });

    if (!fut_or.ok()) {
        cleanup.committed = true;
        std::lock_guard<std::mutex> lock(state->mu);
        (void)state->cascade.abort_job(cleanup.job_id);
        state->last_merge_status = fut_or.status();
        --state->active_submissions;
        state->cv.notify_all();
        // Stop scheduling in this pass to avoid tight infinite retry loops.
        return fut_or.status();
    }

    std::future<Status> fut = std::move(fut_or).value();
    const bool already_ready =
        fut.valid() && fut.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
    if (already_ready) {
        // Drain outside state->mu while active_submissions still holds shutdown(true).
        const Status task_status = consume_future(fut);
        cleanup.committed = true;
        {
            std::lock_guard<std::mutex> lock(state->mu);
            if (!task_status.ok() && !state->poisoned) {
                state->last_merge_status = task_status;
            }
            --state->active_submissions;
            state->cv.notify_all();
        }
        if (!task_status.ok()) {
            // Inline task failed and released reservations or poisoned; avoid tight retry.
            return task_status;
        }
        return true;
    }

    cleanup.committed = true;
    std::lock_guard<std::mutex> lock(state->mu);
    state->in_flight_futures.push_back(std::move(fut));
    --state->active_submissions;
    state->cv.notify_all();
    return false;
}

Status CoreLsmIndex::schedule_ready_merges(const std::shared_ptr<CoreState>& state) {
    if (is_scheduling_on_this_thread(state.get())) {
        return {};
    }
    ScheduleScopeGuard schedule_guard(state.get());

    bool first_iteration = true;
    while (true) {
        // Drain completed async futures outside state->mu so errors/exceptions are preserved.
        Status drained_error;
        {
            std::vector<std::future<Status>> ready;
            {
                std::lock_guard<std::mutex> lock(state->mu);
                ready = take_ready_futures(state->in_flight_futures);
            }
            for (auto& fut : ready) {
                const Status st = consume_future(fut);
                if (!st.ok() && drained_error.ok()) {
                    drained_error = st;
                }
            }
            if (!drained_error.ok()) {
                bool poisoned_now = false;
                {
                    std::lock_guard<std::mutex> lock(state->mu);
                    poisoned_now = state->poisoned;
                    if (!state->poisoned) {
                        state->last_merge_status = drained_error;
                    }
                    if (state->unreported_async_merge_error.ok()) {
                        state->unreported_async_merge_error = drained_error;
                    }
                }
                // Stop immediately if poisoned or if a failure completed mid-pass (prevents tight
                // retry loops). A fresh explicit schedule_merges() while healthy may retry after
                // preserving the drained error in last_merge_status and for shutdown(true).
                if (!first_iteration || poisoned_now) {
                    return drained_error;
                }
            }
        }
        first_iteration = false;

        MergeTaskSpec spec;
        {
            std::lock_guard<std::mutex> lock(state->mu);
            if (state->shutting_down || state->poisoned) {
                return {};
            }
            auto job_or = state->cascade.reserve_next_merge();
            if (!job_or.ok()) {
                state->last_merge_status = job_or.status();
                return job_or.status();
            }
            std::optional<MergeJob> maybe_job = std::move(job_or).value();
            if (!maybe_job.has_value()) {
                return {};
            }
            const MergeJob job = std::move(*maybe_job);
            spec.job_id = job.job_id;
            spec.kind = job.kind;
            spec.output_id = state->next_segment_id++;
            spec.output_level = job.output_level;
            spec.tombstones = state->current_tombstones;
            spec.snapshot_wal_lsn = state->last_wal_lsn;
            spec.inputs.reserve(job.input_ids.size());
            for (const SegmentId input_id : job.input_ids) {
                const auto seg_it = state->sealed_segments.find(input_id);
                if (seg_it == state->sealed_segments.end()) {
                    const Status err{StatusCode::internal, "reserved merge input missing"};
                    (void)state->cascade.abort_job(job.job_id);
                    state->last_merge_status = err;
                    state->poison_locked(err);
                    state->cv.notify_all();
                    return err;
                }
                spec.inputs.push_back(
                    MergeInputSegment{seg_it->second.segment, input_id, job.input_level});
            }
            ++state->active_submissions;
        }

        auto submitted_or = submit_reserved_job(state, std::move(spec));
        if (!submitted_or.ok()) {
            return submitted_or.status();
        }
    }
}

Status CoreLsmIndex::apply_merge_result(const std::shared_ptr<CoreState>& state,
                                        const MergeTaskSpec& spec, const MergeTaskResult& result) {
    std::lock_guard<std::mutex> lock(state->mu);

    if (state->poisoned) {
        if (result.state == MergeOutcomeState::failed_before_commit) {
            (void)state->cascade.abort_job(spec.job_id);
        }
        state->cv.notify_all();
        return state->poison_status;
    }

    if (result.state == MergeOutcomeState::failed_before_commit) {
        (void)state->cascade.abort_job(spec.job_id);
        const Status err = result.status.ok()
                               ? Status{StatusCode::internal, "merge failed before commit"}
                               : result.status;
        state->last_merge_status = err;
        state->cv.notify_all();
        return err;
    }

    if (result.state == MergeOutcomeState::failed_after_commit) {
        // Durable manifest already swapped; cannot pretend rollback succeeded.
        const Status err = result.status.ok()
                               ? Status{StatusCode::internal, "merge failed after durable commit"}
                               : result.status;
        state->last_merge_status = err;
        state->poison_locked(err);
        state->cv.notify_all();
        return err;
    }

    if (result.state != MergeOutcomeState::succeeded_committed) {
        const Status err{StatusCode::internal, "unknown merge outcome state"};
        state->last_merge_status = err;
        state->poison_locked(err);
        state->cv.notify_all();
        return err;
    }

    // Validate replacement before mutating cascade or live segment ownership.
    if (!result.empty_replacement) {
        if (!result.replacement || result.replacement->id() != spec.output_id) {
            const Status err{StatusCode::internal, "merge returned invalid replacement segment"};
            state->last_merge_status = err;
            state->poison_locked(err);
            state->cv.notify_all();
            return err;
        }
    } else if (result.replacement) {
        const Status err{StatusCode::internal, "empty replacement must not carry a segment"};
        state->last_merge_status = err;
        state->poison_locked(err);
        state->cv.notify_all();
        return err;
    }

    // Everything below runs after durable commit (succeeded_committed); any exception must poison
    // the core rather than escaping with an apparently healthy state.
    try {
        if (spec.inputs.empty()) {
            const Status err{StatusCode::internal, "merge spec has no inputs"};
            state->last_merge_status = err;
            state->poison_locked(err);
            state->cv.notify_all();
            return err;
        }
        if (!result.empty_replacement && state->sealed_segments.contains(spec.output_id)) {
            const Status err{StatusCode::internal, "merge output segment id already exists"};
            state->last_merge_status = err;
            state->poison_locked(err);
            state->cv.notify_all();
            return err;
        }

        std::unordered_set<SegmentId> input_id_set;
        input_id_set.reserve(spec.inputs.size());
        for (const auto& input : spec.inputs) {
            input_id_set.insert(input.id);
        }

        // Every reclaimed ID must belong to this job's inputs and be currently tombstoned.
        std::unordered_set<VecId> reclaimed_set;
        std::vector<VecId> reclaimed_vec;
        reclaimed_set.reserve(result.reclaimed_ids.size());
        reclaimed_vec.reserve(result.reclaimed_ids.size());
        for (const VecId id : result.reclaimed_ids) {
            const auto owner_it = state->id_owner.find(id);
            if (owner_it == state->id_owner.end() || !input_id_set.contains(owner_it->second) ||
                !state->current_tombstones->contains(id)) {
                const Status err{StatusCode::internal,
                                 "merge attempted to reclaim live or foreign id"};
                state->last_merge_status = err;
                state->poison_locked(err);
                state->cv.notify_all();
                return err;
            }
            if (reclaimed_set.insert(id).second) {
                reclaimed_vec.push_back(id);
            }
        }

        std::vector<VecId> surviving_ids;
        std::uint64_t surviving_live = 0;
        for (const auto& input : spec.inputs) {
            const auto seg_it = state->sealed_segments.find(input.id);
            if (seg_it == state->sealed_segments.end()) {
                const Status err{StatusCode::internal, "merge input disappeared before commit"};
                state->last_merge_status = err;
                state->poison_locked(err);
                state->cv.notify_all();
                return err;
            }
            for (const VecId id : seg_it->second.physical_ids) {
                if (!reclaimed_set.contains(id)) {
                    if (!state->id_owner.contains(id)) {
                        const Status err{StatusCode::internal,
                                         "surviving merge id missing from owner map"};
                        state->last_merge_status = err;
                        state->poison_locked(err);
                        state->cv.notify_all();
                        return err;
                    }
                    surviving_ids.push_back(id);
                    if (!state->current_tombstones->contains(id)) {
                        ++surviving_live;
                    }
                }
            }
        }

        if (result.empty_replacement && !surviving_ids.empty()) {
            const Status err{StatusCode::internal,
                             "empty replacement dropped un-reclaimed physical ids"};
            state->last_merge_status = err;
            state->poison_locked(err);
            state->cv.notify_all();
            return err;
        }

        std::shared_ptr<const TombstoneSnapshot> next_tombstones;
        if (!reclaimed_vec.empty()) {
            // Retire once via the mutable owner; TombstoneSnapshot::without() does not update
            // TombstoneSet and would allow later add() calls to revive retired markers.
            if (auto retire_status = state->tombstones.retire_batch(reclaimed_vec);
                !retire_status.ok()) {
                state->last_merge_status = retire_status;
                state->poison_locked(retire_status);
                state->cv.notify_all();
                return retire_status;
            }
            auto next_snap_or = state->tombstones.snapshot();
            if (!next_snap_or.ok() || !next_snap_or.value()) {
                const Status err =
                    !next_snap_or.ok()
                        ? next_snap_or.status()
                        : Status{StatusCode::internal, "tombstone set returned null snapshot"};
                state->last_merge_status = err;
                state->poison_locked(err);
                state->cv.notify_all();
                return err;
            }
            next_tombstones = std::move(next_snap_or).value();
        }

        Status commit_status;
        if (result.empty_replacement) {
            commit_status = state->cascade.commit_empty_replacement(spec.job_id);
        } else {
            commit_status = state->cascade.commit_job(CommitRequest{
                spec.job_id, spec.output_id, spec.output_level, surviving_ids.size()});
        }
        if (!commit_status.ok()) {
            state->last_merge_status = commit_status;
            state->poison_locked(commit_status);
            state->cv.notify_all();
            return commit_status;
        }

        // Publish in-memory state. For non-empty replacements, reuse an existing input node via
        // extract()/insert() instead of reserve()+emplace() so no new map node is allocated and
        // size stays <= old size (avoiding rehashing). C++20 does not declare unordered_map::find,
        // erase(key), or insert(node_type&&) unconditionally noexcept because generic hash/equal
        // functors can throw; SegmentId/VecId use std::hash/std::equal_to on std::uint64_t, and
        // the enclosing catch still poisons the core on any unexpected throw.
        if (result.empty_replacement) {
            for (const auto& input : spec.inputs) {
                state->sealed_segments.erase(input.id);
            }
            for (const VecId id : reclaimed_vec) {
                state->id_owner.erase(id);
            }
            if (next_tombstones) {
                state->current_tombstones = std::move(next_tombstones);
            }
        } else {
            const auto first_seg_it = state->sealed_segments.find(spec.inputs.front().id);
            if (first_seg_it == state->sealed_segments.end()) {
                const Status err{StatusCode::internal, "merge input disappeared during publish"};
                state->last_merge_status = err;
                state->poison_locked(err);
                state->cv.notify_all();
                return err;
            }
            auto reused_seg_node = state->sealed_segments.extract(first_seg_it);
            for (std::size_t i = 1; i < spec.inputs.size(); ++i) {
                state->sealed_segments.erase(spec.inputs[i].id);
            }
            for (const VecId id : reclaimed_vec) {
                state->id_owner.erase(id);
            }
            for (const VecId id : surviving_ids) {
                if (const auto owner_it = state->id_owner.find(id);
                    owner_it != state->id_owner.end()) {
                    owner_it->second = spec.output_id;
                }
            }
            SealedSegmentRecord out;
            out.segment = result.replacement;
            out.level = spec.output_level;
            out.live_vectors = surviving_live;
            out.physical_ids = std::move(surviving_ids);
            reused_seg_node.key() = spec.output_id;
            reused_seg_node.mapped() = std::move(out);
            if (const auto ins = state->sealed_segments.insert(std::move(reused_seg_node));
                !ins.inserted) {
                const Status err{StatusCode::internal, "failed to publish replacement segment"};
                state->last_merge_status = err;
                state->poison_locked(err);
                state->cv.notify_all();
                return err;
            }
            if (next_tombstones) {
                state->current_tombstones = std::move(next_tombstones);
            }
        }

        if (result.reclaimed_through_lsn > state->durable_wal_lsn) {
            for (const VecId rec_id : reclaimed_vec) {
                auto& entry = state->reclaimed_watermarks[rec_id];
                entry = std::max(entry, result.reclaimed_through_lsn);
            }
        }
        if (state->hooks.on_merge_published) {
            state->hooks.on_merge_published(spec.job_id);
        }

        state->last_merge_status = {};
        state->cv.notify_all();
        return {};
    } catch (const std::bad_alloc&) {
        const Status err{StatusCode::resource_exhausted, "merge oom"};
        state->last_merge_status = err;
        state->poison_locked(err);
        state->cv.notify_all();
        return err;
    } catch (...) {
        const Status err{StatusCode::internal, "merge threw"};
        state->last_merge_status = err;
        state->poison_locked(err);
        state->cv.notify_all();
        return err;
    }
}

std::size_t CoreLsmIndex::pending_merge_count() const {
    std::lock_guard<std::mutex> lock(state_->mu);
    return state_->cascade.pending_count();
}

std::vector<CascadeEntry> CoreLsmIndex::cascade_entries() const {
    std::lock_guard<std::mutex> lock(state_->mu);
    return state_->cascade.live_entries();
}

std::vector<SealedSegmentSummary> CoreLsmIndex::sealed_segment_summaries() const {
    std::lock_guard<std::mutex> lock(state_->mu);
    const std::vector<CascadeEntry> entries = state_->cascade.live_entries();
    std::vector<SealedSegmentSummary> out;
    out.reserve(entries.size());
    for (const auto& entry : entries) {
        const auto seg_it = state_->sealed_segments.find(entry.id);
        if (seg_it == state_->sealed_segments.end()) {
            continue;
        }
        out.push_back(SealedSegmentSummary{
            .id = entry.id,
            .level = entry.level,
            .live_vectors = seg_it->second.live_vectors,
            .reserved = (entry.reserved_by != 0U),
            .physical_ids = seg_it->second.physical_ids,
        });
    }
    return out;
}

CascadeMetrics CoreLsmIndex::cascade_metrics() const {
    std::lock_guard<std::mutex> lock(state_->mu);
    return state_->cascade.metrics();
}

Status CoreLsmIndex::last_merge_status() const {
    std::lock_guard<std::mutex> lock(state_->mu);
    return state_->last_merge_status;
}

Lsn CoreLsmIndex::last_wal_lsn() const {
    std::lock_guard<std::mutex> lock(state_->mu);
    return state_->last_wal_lsn;
}

Lsn CoreLsmIndex::last_flushed_lsn() const {
    std::lock_guard<std::mutex> lock(state_->mu);
    return state_->last_flushed_lsn;
}

Lsn CoreLsmIndex::durable_wal_lsn() const {
    std::lock_guard<std::mutex> lock(state_->mu);
    return state_->durable_wal_lsn;
}

bool CoreLsmIndex::is_poisoned() const {
    std::lock_guard<std::mutex> lock(state_->mu);
    return state_->poisoned;
}

} // namespace vdb::lsm
