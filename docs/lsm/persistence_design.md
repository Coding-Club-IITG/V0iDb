# Global LSM Manifest, Merge, Recovery, and Vacuum Design Specification

**Owner:** Rishabh Thakur  
**Status:** Production specification (`src/lsm/manifest.{hpp,cpp}`, `src/lsm/merge.{hpp,cpp}`, `src/lsm/recovery.{hpp,cpp}`, `src/lsm/vacuum.{hpp,cpp}`)  
**Scope:** Persistence, merge execution, durable publication, crash recovery, checkpoints, and vacuum lifecycle for `vdb::lsm` without altering `include/vdb/` public headers.

---

## 1. Design Goals & Senior Maintainer Invariants

1. **Zero-copy merge input adaptation (`CompositeVectorStore`, `CompositeMetadataStore`):**
   - Never materialize the full surviving dataset in RAM when invoking `SegmentBuilder::build()`.
   - Pin `SegmentRead` guards across the entire build, filter out tombstoned external IDs using the pinned `Tombstones` snapshot, validate uniform `dimension` and 32-element `stride`, enforce `< 2^32` total surviving rows, preserve exact row-aligned metadata (`none` / `sparse` / `dense`), and materialize non-contiguous scratch blocks into a stable, non-evicting bounded pool (returning `resource_exhausted` before publication if `max_scratch_bytes` would be exceeded, never invalidating returned `VectorBlock` spans).
2. **Serialized, crash-atomic manifest publication (`PersistenceCoordinator`):**
   - A single coordinator mutex serializes all durable manifest transitions (`seal`, `merge`, `vacuum`, `checkpoint`, `mark_wal_truncated`) so concurrent writer-thread seals and background-pool merges never clobber one another.
   - Tombstone state inside the coordinator is monotonic per publication epoch: a concurrent `SealCommit` whose snapshot was taken before a committed merge finished publishing into `CoreLsmIndex` (including the commit-to-publication window) **must not** resurrect tombstones already retired by that merge.
   - Production persistence (`require_on_disk_segments = true`) verifies on-disk `segment_io` files before publishing any sealed or merged segment entry to `MANIFEST`. Mock/virtual segment doubles require explicit opt-in (`allow_virtual_segments_for_testing = true`).
   - Failures after `atomic_replace()` return an explicit `DurableWritePhase::replaced_on_disk` / `MergeOutcomeState::failed_after_commit` outcome and poison `PersistenceCoordinator` so stale in-memory state can never overwrite an advanced manifest on disk.
3. **Safe deferred segment retirement:**
   - Obsolete segment directories replaced by merge/vacuum (whether newly sealed, merged, or recovered) are never unlinked while any `LsmSnapshot` (`Segment`) or `SegmentRead` guard stays alive, nor while any retained checkpoint still references them.
4. **WAL truncation & checkpoint safety:**
   - Checkpoints and `Wal::truncate(lsn)` may never advance past `manifest.wal_checkpoint_lsn` (`index.durable_wal_lsn()`), preventing unsealed inserts or deletes from being skipped during recovery.
   - `GlobalManifest` records `ReclaimedWatermark{id, wal_lsn}` entries (pruned once `wal_checkpoint_lsn` advances past them) so WAL replay skips deletes already incorporated into durable vacuum/merges while still supporting reinsertion and rejecting unknown corrupted deletes.
5. **Non-destructive recovery & WAL replay without re-logging:**
   - Failed recovery or checkpoint restoration rejects missing segments, config mismatches, truncated WAL history, or corrupt WAL records *before* deleting any committed segments or modifying `MANIFEST`.

---

## 2. Global LSM Manifest Binary Format (Version 1)

File names in index directory:
- Active global manifest: `MANIFEST`
- Checkpoint manifests: `checkpoints/ckpt_<id>_<generation>.vdbm`
- Segment directories: `segments/seg_<segment_id>/` (relative paths stored in manifest)
- Staging directories during builds: `staging/seg_<segment_id>_<attempt>/`

All multi-byte integers are little-endian encoded via `vdb::binary` (`src/internals/binary_encoding.{hpp,cpp}`), checksummed with trailing Castagnoli CRC-32C (`0x82F63B78`).

### Layout (`V0IDLMNF` v1)

| Offset | Width | Field | Notes |
| ---: | ---: | --- | --- |
| 0 | 8 | Magic | ASCII `V0IDLMNF` |
| 8 | 4 | Version | `1` (unsupported versions return `failed_precondition`) |
| 12 | 4 | Header size | `128` |
| 16 | 8 | Manifest generation | Strictly positive monotonic counter (`1, 2, ...`) |
| 24 | 4 | `config.dimension` | Persistent |
| 28 | 8 | `config.seal_threshold` | Persistent |
| 36 | 1 | `config.durability` | `1 = sync_on_write`, `2 = explicit_flush` |
| 37 | 1 | `config.backpressure` | `1 = block_inserts`, `2 = reject_inserts` |
| 38 | 2 | Reserved flags | Must be `0` |
| 40 | 4 | `config.branching_factor` | Persistent (`>= 2`) |
| 44 | 4 | `config.merge_factor` | Persistent (`>= 2`) |
| 48 | 4 | `config.foreground_threads` | Positive |
| 52 | 4 | `config.background_threads` | Positive |
| 56 | 4 | `config.max_pending_merges` | Positive |
| 60 | 4 | Reserved pad | Must be `0` |
| 64 | 8 | `config.metadata_size_cap` | Persistent |
| 72 | 8 | `config.seed` | Persistent |
| 80 | 8 | `next_segment_id` | Strictly greater than all live segment IDs |
| 88 | 8 | `wal_checkpoint_lsn` | Durable WAL LSN reflected in manifest state |
| 96 | 8 | `wal_truncated_through` | Conservative WAL truncation boundary persisted *before* `Wal::truncate()` (history `<=` this LSN may be unavailable even if truncation fails; does not retroactively prove pre-existing WAL files are intact) |
| 104 | 4 | `segment_count` | Number of sealed segment records |
| 108 | 4 | `tombstone_blob_size` | Byte length of embedded `V0IDBTMB` record (`>= 28`) |
| 112 | 4 | `checkpoint_count` | Number of retained checkpoint metadata entries |
| 116 | 4 | `obsolete_count` | Pending obsolete relative paths awaiting safe cleanup |
| 120 | 4 | `reclaim_watermark_count` | Reclaimed delete LSN watermarks above `wal_checkpoint_lsn` |
| 124 | 4 | Reserved header pad | Must be `0` |

Followed immediately by:
1. `segment_count` **Segment Records**:
   - `u64 segment_id`, `u32 level`, `u64 vector_count`, `u64 live_vectors`, `u32 dir_len`, `char[dir_len]` (canonical relative path, e.g. `segments/seg_1`, no `..`, no leading `/`).
2. `tombstone_blob_size` bytes:
   - Canonical serialized `TombstoneSnapshot` (`V0IDBTMB` v1 record, independently CRC-verified via `TombstoneSet::deserialize`).
3. `checkpoint_count` **Checkpoint Records**:
   - `u64 checkpoint_id`, `u64 manifest_generation`, `u64 wal_lsn`, `u32 path_len`, `char[path_len]`.
4. `obsolete_count` **Obsolete Path Records**:
   - `u32 path_len`, `char[path_len]` (paths retired in manifest but pending snapshot-guard release).
5. `reclaim_watermark_count` **Reclaimed Watermark Records**:
   - `u64 id`, `u64 wal_lsn` (sorted by `id`; `wal_lsn > wal_checkpoint_lsn`).
6. Trailing `u32 crc32c` over bytes `[0, size - 4)`.

### Validation Rules on Decode

- Reject `< 120` bytes, bad magic, bad header size, truncated payload, trailing bytes, or CRC mismatch with `StatusCode::corrupt_data`.
- Reject unsupported version with `StatusCode::failed_precondition`.
- Reject invalid `Config`, duplicate `SegmentId`s, `next_segment_id <= max(segment_id)`, or unsafe relative paths (`empty`, absolute, containing `..` or `\\`) with `StatusCode::corrupt_data`.
- Reject corrupt or mismatched `V0IDBTMB` tombstone payload via `TombstoneSet::deserialize()`.

---

## 3. Durable Publication Protocol

1. **Merge/Vacuum build:**
   - Build replacement segment into `staging/seg_<id>_<attempt>/` (unpublished).
   - Flush and verify segment files (`vdb::segment_io::verify_segment_files` when on-disk).
   - Atomically move/publish staged directory to `segments/seg_<id>/` and call `platform::sync_directory(segments_dir)`.
2. **Manifest commit (under `PersistenceCoordinator` mutex):**
   - Update in-memory manifest state (`sealed_segments`, `tombstones`, `next_segment_id`, `wal_checkpoint_lsn`, `obsolete_dirs`).
   - Encode full manifest bytes, create temp file `platform::staging_path_for(manifest_path)` via `platform::WritableFile::create_exclusive`, `append`, `flush`, `close`.
   - `platform::atomic_replace(tmp_path, manifest_path)` followed by `platform::sync_directory(index_dir)`.
   - On failure *before* `atomic_replace`: remove `tmp_path` + staged replacement dir; return `failed_before_commit` (manifest untouched).
   - On failure *after* `atomic_replace`: mark `failed_after_commit` so core poisons and requires recovery.
3. **Directory retirement:**
   - After `atomic_replace` succeeds, schedule obsolete input segment directories for deletion only once every `std::shared_ptr<const Segment>` pin is released.

---

## 4. Crash Recovery & Checkpoints

On startup (`recover_lsm_index`):
1. Call `platform::cleanup_orphaned_tmp_files()` on index dir and `checkpoints/`.
2. Read & decode `MANIFEST` (or initialize fresh manifest if `MANIFEST` does not exist and directory is uninitialized).
3. Validate `Config` persistent fields against the loaded manifest (`dimension`, `seal_threshold`, `branching_factor`, `merge_factor`, `metadata_size_cap`, `seed`).
4. Clean any directories in `staging/` or unreferenced directories in `segments/` (including `manifest.obsolete_dirs`) not present in `manifest.segments`.
5. Open each sealed segment via `SegmentOpener` (`vdb::segment_io::open_segment` in production), verify integrity if enabled, extract physical IDs, restore `TombstoneSet`, restore `Cascade` via `Cascade::restore_segment()`, and restore `CoreLsmIndex` state.
6. Open `Wal::replay(manifest.wal_checkpoint_lsn)` and apply each `WalRecordView` (`insert`, `remove`) through `CoreLsmIndex`'s non-WAL replay path (including sealing and durable seal persistence if `seal_threshold` is reached during replay).
7. Checkpoints snapshot the manifest into `checkpoints/ckpt_<id>_<gen>.vdbm` with bounded retention (`max_retained_checkpoints`), pruning oldest checkpoint files atomically after manifest update.

---

## 5. Vacuum Policy & Merge Exclusion

- `VacuumController` scans unreserved sealed segments in `CoreLsmIndex`, computes `deletion_stats(tombstones, segment_physical_ids)` and checks `deletion_threshold_reached(stats, policy.deletion_threshold)`.
- Eligible segments are ranked by `(deleted_fraction DESC, level ASC, segment_id ASC)`.
- `CoreLsmIndex::schedule_vacuum(SegmentId)` reserves the segment using `Cascade::reserve_single(SegmentId)` under `CoreState::mu`, guaranteeing mutual exclusion with `Cascade::reserve_next_merge()` and honoring `max_pending_merges`.
- Execution reuses `PersistentMergeBackend` with `JobKind::vacuum`; concurrent deletes arriving during execution remain in `TombstoneSet` and transfer to the rebuilt segment while older tombstoned IDs in `reclaimed_ids` are retired.
