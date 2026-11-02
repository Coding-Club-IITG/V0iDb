# Interface contracts

The public API is declared in `include/vdb/api.hpp`. Internal interfaces use
abstract classes; distance kernels and routing use free functions with
caller-owned buffers.

## Vector layout and distances

`VecId` is a caller-supplied 64-bit ID. `RowId` is a dense, segment-local 32-bit
row. Segments with 2^32 or more rows are rejected. Posting lists store rows,
which `VectorStore::id` resolves to external IDs.
Posting and node IDs are 32-bit; `invalid_posting` reserves the maximum posting ID.

API vectors contain exactly `dimension` unpadded `uint8_t` values. Internal rows
have a stride rounded up to 32 elements and a zero-filled tail. Allocation blocks
start at 64-byte alignment; a sliced row may have only 32-byte alignment.
`MatrixView::data` contains `rows * stride` elements, with `dimension <= stride`.
Views borrow their storage and cannot outlive its owner.

`CsrView` has `row_count + 1` nondecreasing offsets. The first is zero and the
last equals `entries.size()`. Offsets and strides count elements, not bytes.
Matrix and CSR views describe memory; disk formats require explicit packing,
byte order, versioning, and checksums.

Scan distances are exact signed 32-bit squared L2. The maximum dimension is
33,024, which keeps `65025 * padded_dimension` within range. Centroid comparisons
use floating-point squared L2. Posting radii are unsquared Euclidean distances.
The overlap condition `d <= (1 + delta) * d1` therefore becomes
`d_squared <= (1 + delta)^2 * d1_squared` for stored distances.

Distance kernels require matching logical dimensions, strides, and zero padding.
One-to-many output contains one distance per row; many-to-many output is row-major
with `vectors.rows * centroids.rows` elements. Invalid shapes leave output
unchanged. Kernels apply no normalization.

## Configuration

The baseline fixes the target posting size at 300, the split threshold at 450,
capacity weight at 0.25, overlap tolerance at 0.2, and assignment probes at 16.
Splitting occurs when the count exceeds the threshold.

Configuration requires a valid dimension, a positive seal threshold, and explicit
durability and backpressure policies. Branching and merge factors must be at
least two. Both thread pools and the pending-merge limit must be positive.
The default metadata size cap is 64 KiB; zero disables nonempty metadata.

`sync_on_write` acknowledges mutations after WAL durability. `explicit_flush`
requires a successful `flush()` and may lose unflushed writes on power loss.
Backpressure either blocks inserts or rejects them with `unavailable` when the
pending-merge limit is reached.

## Public operations

`Index::open` validates configuration before creating or opening an index.
An existing manifest must match the persistent configuration. The index supports
one writer and concurrent searches; moving or destroying it requires exclusive
access.

Insert calls copy input before returning. An ID that remains physically present,
including a tombstoned ID, returns `already_exists`. Batch vectors are unpadded
and row-major: `vectors.size() == ids.size() * dimension`. Metadata is empty or
contains one blob per ID. Validation checks sizes without multiplication overflow
and rejects duplicate IDs within a batch before mutation. Empty batches succeed
without changes. An operational failure may commit a prefix of a valid batch.

Removing an unknown ID returns `not_found`; removing an already tombstoned ID
succeeds. Search requires `k > 0`, a positive posting budget, and a query of the
configured dimension. Results contain at most `k` live, unique IDs sorted by
`(squared distance, id)`.

Metadata lookup returns `not_found` for missing or deleted IDs and an empty blob
for a live vector without metadata. The returned bytes use thread-local storage
and expire at the next `metadata()` call on any index in that thread, or at thread
exit. Retaining metadata beyond that point requires a copy.

`Index::flush` makes all previously acknowledged mutations durable, including
deletes. It does not seal, compact, or compute distances. `counters()` returns a
synchronized snapshot.

## Storage and segment lifetime

`SegmentRead` pins mappings and holds the active segment's shared read lock.
All references and views it returns expire with the guard. An LSM snapshot pins
a coherent segment set and tombstone view, including segments replaced by a
concurrent merge. Active contents still require a read guard.

`VectorStore::at` includes padding; `block` returns contiguous padded rows.
`MetadataStore::at` borrows bytes until the segment read guard is released.
A segment with no metadata uses `MetadataEncoding::none` and writes no metadata
files. Sparse and dense encodings store metadata separately from vectors.

Growing a mapped file invalidates existing spans; shrinking is unsupported.
Durability requires an explicit flush. Destruction releases resources.
Segment reads use `MappedFile::open_readonly`. Segment writes use sequential
`WritableFile::create_new`, `append`, `sync`, and `close`, rather than writable
mappings. LSM owns directory flushing and atomic replacement.
Posting overlap uses equal-length parallel `overlap_rows` and
`overlap_distances` spans, allowing scans to read rows without distances.
`Arena` is a bump allocator whose `reset()` invalidates every allocation.

Mutable insertion runs after LSM appends to the WAL. Batch insertion routes
before applying changes and reroutes vectors whose target posting split.
`finalize()` seals once, rejects further inserts, and preserves existing read
guards. It reads no vectors and computes no distances.

`SegmentBuilder` reads a live vector union with row-aligned metadata. It writes
to an unpublished staging directory on the index's filesystem; LSM publishes
the global manifest.

## Routing and top-k

`HierarchyView` borrows an array of levels, each containing centroids and separate
owned-child and overlap-child CSRs. Level 0 reuses the posting centroids, and its
node IDs are posting IDs. Upper-level child IDs index the preceding level.
Routing overlap allows multiple parents. There is no `leaf_postings` array or
explicit `root` field.

`routing::descend` is read-only and allocation-free on valid input. It requires a
padded query, a positive beam, output capacity of at least `beam`, and 64-byte-aligned
scratch of at least `scratch_bytes()` bytes, including deduplication space.
It returns up to `beam` unique leaf candidates sorted by `(distance, posting)`.
An empty hierarchy returns zero. Undersized buffers return `invalid_argument`
without partial output.

Query planning skips empty units and raises the effective budget to at least
the number of nonempty units. Each receives one posting; remaining budget is
proportional to live vector count. Largest remainders receive rounding allocations,
with ties broken by segment ID. Allocations retain input-unit order. Beam width
is `ceil(5 * postings / 4)`, computed without overflow.

Each query has its own `TopK`, reserved before scanning. Push and merge operations
retain the smallest distance for each external ID. Sorted output requires space
for `k` results and returns the number written. Tombstones are checked before
bounded top-k admission to avoid discarding live alternatives.

## WAL and threading

WAL sequence numbers are positive, monotonic, and never reused after truncation.
Append copies record data, ignores the supplied sequence number, and assigns an
LSN. Insert records contain unpadded vectors and optional metadata; remove records
contain neither. Append alone does not guarantee durability.

`flush(through)` makes every record through that LSN durable. Replay snapshots
`(after, current tail]`; record views expire at the next iterator call or its
destruction. `nullopt` means clean EOF, while corruption returns an error.
Truncation requires all covered operations, including deletes of sealed vectors,
to be durable elsewhere.

All parallel work uses the configured foreground and background pools.
`parallel_for` uses chunks `[i*grain, min((i+1)*grain, count))`, with positive grain.
It joins all started work, including on failure, and returns the lowest-index
failure. Reductions follow chunk order; nested calls must make progress.

`submit` returns scheduling errors directly and task status through a future.
Captures must remain valid until completion. Pool destruction drains accepted
work. Scheduling may allocate; kernels do not. Counters are task-local and are
aggregated in chunk order after joining. `pages_touched` counts logical page
touches, not physical disk reads.

## Errors

Expected failures return `Status` or `StatusOr<T>`. Accessing a failed result as
a value throws `std::logic_error`; constructing a result from an OK status without
a value throws `std::invalid_argument`. Allocation may throw `std::bad_alloc`.
`StatusOr` supports construction, copying, and moving when `T` permits. Assignment
is disabled because a throwing variant assignment could leave it valueless.
