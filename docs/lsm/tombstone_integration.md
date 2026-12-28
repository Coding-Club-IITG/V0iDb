# LSM Core–Tombstone Integration Design Note

**Owner:** Priyangshu Mandal
**Branch:** `feat/lsm-tombstone-integration` (branched from `feat/lsm-core-cascade` at `750bd0d`)
**Status:** Draft for team review (no changes to `include/vdb/`, `src/lsm/tombstones.{hpp,cpp}`, or macOS preset commits)

## 1. Goal

Replace the temporary `SetTombstones` / `std::unordered_set<VecId>` implementation inside `src/lsm/lsm_index.cpp` with Rudrajeet's `vdb::lsm::TombstoneSet` and immutable `vdb::lsm::TombstoneSnapshot` generations (PR #13), while keeping `CoreLsmIndex`'s ownership, snapshot, WAL-ordering, merge-retirement, and poison-on-error contracts intact.

## 2. Ownership and initialization

- `CoreState` owns one noncopyable/nonmovable `TombstoneSet tombstones` directly by value (constructed in place) and one cached published pointer `std::shared_ptr<const TombstoneSnapshot> current_tombstones`.
- There is no second mutable tombstone set (`unordered_set` removed) and no per-lookup snapshot allocation. Membership checks inside `CoreState` use `current_tombstones->contains(id)` (lock-free binary search over the sorted immutable vector).
- Because `TombstoneSet::snapshot()` returns `StatusOr<std::shared_ptr<const TombstoneSnapshot>>`, `CoreLsmIndex::create()` initializes `current_tombstones` after constructing `CoreState` and propagates any `StatusOr` failure (or unexpected null pointer) before returning the index.
- Existing `SealCommit::tombstones`, `MergeTaskSpec::tombstones`, and `LsmSnapshot::tombstones` keep their `std::shared_ptr<const Tombstones>` type via implicit upcast from `std::shared_ptr<const TombstoneSnapshot>`.

## 3. Synchronization and lock order

- `CoreState::mu` is the single coherence boundary across `id_owner`, `active_live_vectors`, `sealed_segments[...].live_vectors`, `cascade`, `tombstones` mutations, and `current_tombstones`.
- Strict lock order: `CoreState::mu` -> `TombstoneSet::writer_mutex_` -> `TombstoneSet::publish_mutex_`. `TombstoneSet` makes no callbacks and never acquires `CoreState::mu`.
- `CoreState::mu` is still never held across WAL I/O, `MutableSegment::finalize()`, `SealPersistence`, `ThreadPool::submit()`, `MergeBackend::execute()`, `SegmentRead`, or `future::get()`.
- Previously returned `LsmSnapshot` and `MergeTaskSpec` objects keep their immutable `TombstoneSnapshot` and segment `shared_ptr` lifetimes unchanged across later deletes, seals, and merges.

## 4. Delete (`remove`) and failure semantics

1. Under `mu`: reject `shutting_down` (`unavailable`), `poisoned` (`poison_status`), or unknown `id` (`not_found`); return OK without WAL append if `current_tombstones->contains(id)`.
2. Outside `mu`: append `WalOperation::remove` (append failure leaves index healthy) and, for `sync_on_write`, flush WAL (flush failure poisons the index).
3. Under `mu`: reject if `poisoned`; return OK if already in `current_tombstones`; re-resolve `id_owner.find(id)` in case a concurrent merge moved `id` during WAL work (missing owner or missing/zero live-count slot poisons the index because WAL already logged the delete).
4. Call `tombstones.add(id)` then `tombstones.snapshot()` while holding `mu`.
   - If `add(id)` fails (`resource_exhausted`): `tombstones`, `current_tombstones`, and `live_vectors` remain at the prior coherent generation; poison and return the error.
   - If `add(id)` succeeds and `snapshot()` fails (`resource_exhausted`): `tombstones` advanced, but `current_tombstones` and `live_vectors` stay mutually coherent at the prior generation; poison and return the error so no subsequent mutation uses the diverged owner.
   - If both succeed: swap `current_tombstones` and decrement the owning unit's `live_vectors` exactly once.

## 5. Merge completion and tombstone retirement

- `schedule_ready_merges()` still pins `spec.tombstones = state->current_tombstones` at scheduling time for `MergeBackend::execute()`.
- `apply_merge_result()` checks `state->poisoned` first (returning `poison_status` if already poisoned so a late task cannot mutate a diverged `TombstoneSet`).
- All validation (`result.state`, `empty_replacement`, `replacement`, `reclaimed_ids` belonging to `spec.inputs` and present in the **latest** `current_tombstones`, `surviving_ids`, `surviving_live`) runs before mutating state.
- Deletions made while a merge is in flight are absent from `reclaimed_ids`, so they stay in `tombstones`/`current_tombstones`, transfer ownership to `spec.output_id`, and are excluded from `surviving_live`.
- When `reclaimed_vec` is non-empty, `apply_merge_result()` calls `tombstones.retire_batch(reclaimed_vec)` **once** and fetches `tombstones.snapshot()`. `TombstoneSnapshot::without()` is **not** used to substitute for retirement because `without()` only produces a detached derived snapshot and does not update the mutable `TombstoneSet` owner (a later `add()` would revive retired markers).
- `Cascade::commit_job()` prepares the destination level bucket (`try_emplace()` + `reserve()`, removing a newly created empty bucket if `reserve()` throws) and reuses an existing `id_to_level_` node via `extract()`/`insert()` rather than allocating a new map node. `Cascade::erase_inputs_locked()` scans `job.input_ids` directly without allocating a temporary `std::unordered_set`.
- `apply_merge_result()` validates `spec.inputs` non-empty and `spec.output_id` absent from `sealed_segments` before mutating tombstones or cascade, and does not rely on `sealed_segments.reserve()` to suppress node allocation in `emplace()`. Instead, for non-empty replacements it reuses an existing input node from `sealed_segments` via `extract()`/`insert()` (avoiding new map-node allocation and rehashing since size does not grow), and wraps the entire `succeeded_committed` validation and publish path in `try`/`catch` so `std::bad_alloc` or any other exception poisons the core and returns a non-OK `Status` rather than escaping unpoisoned.
- **Exception-safety caveat:** This is not a formal unconditional `noexcept` guarantee. C++20 does not declare `std::unordered_map::find`, `erase(key)`, or `insert(node_type&&)` unconditionally `noexcept` (generic hash/equal functors may throw, though `SegmentId`/`VecId` use `std::hash`/`std::equal_to` on `std::uint64_t`), and `retire_batch()`, `snapshot()`, and `cascade.commit_*()` remain separate steps that can fail after durable commit — in which case poisoning prevents further use of diverged state and requires recovery.
- When `reclaimed_vec` is empty, `retire_batch()` and `snapshot()` are skipped and the existing `current_tombstones` pointer is reused.

## 6. Deferred seams and teammate boundaries

- **Persistence (Rishabh):** Pairing serialized `TombstoneSet::serialize()` generations with segment publication, global manifest swap, and WAL checkpoint/truncation remains Rishabh's responsibility. This integration does not serialize tombstones to disk or claim crash durability.
- **Tombstone API (Rudrajeet):** No changes to `src/lsm/tombstones.{hpp,cpp}`. A future optional improvement worth discussing is a single-step `retire_batch_and_snapshot()` (or `add_and_snapshot()`) so mutating and obtaining the published `TombstoneSnapshot` cannot fail independently between two allocations.
- **Future pruning:** Unrelated `prune_ready_futures()` follow-up is left unchanged.
