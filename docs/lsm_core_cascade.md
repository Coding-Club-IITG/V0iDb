# LSM Core and Tiered Cascade Design Note

**Owner:** Priyangshu Mandal  
**Branch:** `feat/lsm-core-cascade` (base `eda8423`)  
**Status:** Draft for team review (pending review by Rishabh, Rudrajeet, Jay, and Interfacing; no changes to `include/vdb/`)

## 1. Scope and non-goals

This branch implements:

1. **Tiered cascade state machine** (`src/lsm/cascade.{hpp,cpp}`): segment level tracking, atomic job reservations, completion/failure handling, level-overflow checks, optional vacuum reservation seam, and rewrite-amplification accounting.
2. **Mock-backed LSM core vertical slice** (`src/lsm/lsm_index.{hpp,cpp}`): `CoreLsmIndex` implementing `vdb::LsmIndex` against injected abstract dependencies (`MutableSegment`, `Wal`, `ThreadPool`, `SealPersistence`, and `MergeBackend`).

Out of scope for this branch (owned by teammates):

- Merge execution, global manifest format, atomic rename, WAL recovery, and vacuum policy (Rishabh).
- Immutable tombstone snapshots, serialization, and density helpers (Rudrajeet).
- `QueryPlan::allocate` and permanent shared test doubles (Jay).
- Production `MutableSegment`, `SegmentBuilder`, `Wal`, and `ThreadPool` factories.
- Changes to shared public headers in `include/vdb/`.

The core slice is test-backed only. It does **not** ship default fake durability or claim production readiness.

## 2. Cascade state machine (`vdb::lsm::Cascade`)

### Data model and synchronization

`Cascade` is **not internally synchronized**; callers must serialize all calls externally (in `CoreLsmIndex`, under `CoreState::mu`). `Cascade` never spawns threads, never performs I/O, and never invokes a builder.

Levels are stored in `std::map<std::uint32_t, std::vector<CascadeEntry>>` so empty intermediate levels (for example during recovery or at high levels) take no memory and `std::numeric_limits<std::uint32_t>::max()` never causes allocation blowup. Empty level buckets are erased when emptied. An `id_to_level_` hash map enforces global ID uniqueness in O(1) and supports exact lookups.

`Cascade` stores only topology, reservation ownership (`reserved_by`), registration sequence (`registration_seq`), and the `vector_count` captured at registration/commit for rewrite accounting. `CoreLsmIndex` remains the single owner of `std::shared_ptr<const Segment>` handles and tombstone-adjusted live vector counts.

### Invariants

1. `merge_factor` `T >= 2` and `max_pending_jobs >= 1` are validated at construction.
2. Every live `SegmentId` is unique across all levels. Duplicate live IDs are rejected without mutation.
3. Normal seals enter at level 0 via `register_sealed`. Restoring an arbitrary level is allowed only via the distinct `restore_segment` recovery path.
4. `reserve_next_merge` scans non-empty levels in ascending order and selects the lowest level with **at least `T` unreserved** entries (never `size == T`). It picks the oldest `T` unreserved entries by strictly monotonic `registration_seq` and marks them atomically with a unique positive `MergeJobId`.
5. `reserve_single` reserves one unreserved entry for a same-level `JobKind::vacuum` job, sharing the exact same exclusion mechanism so merges and vacuums cannot double-reserve a segment.
6. Reserved entries remain live and searchable until commit.
7. `level == UINT32_MAX` with `>= T` unreserved entries returns `StatusCode::resource_exhausted` instead of wrapping `level + 1`.
8. `commit_job` validates that `job_id` is currently pending, `output_level` matches `job.output_level`, `replacement_id` does not match any live ID (including the job's own inputs), and rewrite counters will not overflow `uint64_t`. On failure, state is unchanged. On success, inputs are removed and the replacement is inserted in one step so no view ever exposes both old inputs and replacement.
9. `abort_job` validates that `job_id` is currently pending, clears `reserved_by` on its inputs, retains originals, and increments `aborted_merges`. Stale or duplicate job tokens return `StatusCode::not_found`.
10. Rewrite metrics remain private (`CascadeMetrics`) because `vdb::Counters` has no write-amplification fields.

### Proposed empty-replacement policy (needs Rishabh sign-off)

If all rows in a merge/vacuum group are tombstoned, `SegmentIO` forbids writing an empty physical segment. `Cascade::commit_empty_replacement(job_id)` drops the reserved inputs without inserting a replacement, keeping this case explicit and separate from `commit_job` so an accidental zero-ID replacement cannot silently drop data. Production use requires sign-off with the persistence owner.

### Option A vs running-mean discrepancy

`docs/inplace_split_repair.md` and `src/clustering/inplace/active_state.hpp` implement Option A (frozen centroids between restructures), whereas `docs/architecture.md` and the architecture PDF describe running-mean updates. LSM does not take a position on this discrepancy; it delegates active insertion and finalization strictly through `vdb::MutableSegment`.

## 3. Core lifecycle slice (`vdb::lsm::CoreLsmIndex`)

### Injected seams

- `MutableSegmentFactory`: constructs an empty `vdb::MutableSegment` for a core-allocated `SegmentId`.
- `Wal` (`vdb::Wal`): required non-null handle. Append precedes mutable insertion; `sync_on_write` flushes immediately before acknowledging, while `explicit_flush` defers durability to `flush()`.
- `ThreadPool& background` (`vdb::ThreadPool`): runs merge tasks without holding `CoreState::mu`. Handles inline synchronous execution, asynchronous execution, and direct submission failures.
- `SealPersistence` (optional callback): invoked after `finalize()` and `wal.flush(last_wal_lsn)` to durably record the sealed segment and covered tombstones before `wal.truncate(sealed_through_lsn)`. If omitted (pure in-memory test mode), WAL is **not** truncated, preserving the contract that truncation requires covered operations to be durable elsewhere.
- `MergeBackend`: executes a reserved merge/vacuum job outside `CoreState::mu` using pinned input `Segment` handles and a pinned `Tombstones` snapshot. Returns one of:
  - `succeeded_committed`: manifest already swapped durably; safe to publish atomically in memory.
  - `failed_before_commit`: safe to retain originals and release reservations.
  - `failed_after_commit`: durable state already advanced; core poisons itself (`failed_precondition` on further mutations) rather than pretending rollback succeeded.

### Lifetime, snapshots, and backpressure

- `CoreLsmIndex` stores mutable state inside `std::shared_ptr<CoreState>`. Background tasks capture `std::weak_ptr<CoreState>` (locking a local `shared_ptr` only while running), preventing both use-after-free and `CoreState -> in_flight_futures -> lambda -> CoreState` reference-cycle leaks if `shutdown(true)` is omitted.
- `LsmSnapshot` pins `shared_ptr<const Segment>` handles for every live unit plus a non-null immutable `shared_ptr<const Tombstones>` copy (minimal internal adapter inside `lsm_index.cpp` until Rudrajeet's `tombstones.{hpp,cpp}` lands). Readers keep valid views across concurrent seals, deletes, and merge publications.
- Deletes occurring while a merge is in flight stay in the tombstone set and transfer ownership to the replacement segment; only IDs both in `reclaimed_ids` and currently tombstoned are retired from `id_owner_` and `tombstone_set_`.
- Pending-merge backpressure triggers when `cascade_.pending_count() >= config_.max_pending_merges`: `reject_inserts` returns `StatusCode::unavailable`; `block_inserts` waits on `CoreState::cv` with `mu` released until completion, failure, poison, or shutdown.
- `shutdown(bool wait_for_pending = true)` sets `shutting_down_`, wakes blocked waiters, and (when `wait_for_pending` is true) waits until both `in_flight_futures` and `active_submissions` (covering the window between reserving a job under `mu` and registering its future or completing an inline run) reach zero, always waiting **outside** `CoreState::mu`.
- `schedule_ready_merges()` uses a thread-local scope guard so inline `ThreadPool::submit()` implementations return into the caller's iterative loop instead of recursing, while async worker threads drain newly eligible carries on completion.
- `apply_merge_result()` returns `Status`; any validation or commit error that poisons the core propagates through the task future (and out of `shutdown(true)` or inline `schedule_merges()`).
- Failures in `MutableSegment::finalize()`, `SealPersistence`, `Wal::truncate()`, `Cascade::register_sealed()`, or fresh active-segment creation poison the core so subsequent writes cannot proceed against an invalid or already-finalized active segment, while preserving acknowledged vectors for snapshot reads.
- On submission or pre-commit failure, the scheduler stops retrying immediately inside that scheduling pass to avoid tight retry loops; callers can inspect `last_merge_status()` and retry on the next seal or explicit scheduling call.
- `metadata_copy` locates the owning segment's row via `VectorStore::id(row)` (O(segment size) stand-in until a per-segment ID lookup exists) and copies bytes while the `SegmentRead` guard is alive.
