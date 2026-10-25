# Architecture

V0iDB uses a tiered LSM index with one mutable segment and a set of sealed
segments. Each segment contains its own vectors, postings, centroids, and routing
hierarchy. Segments hold disjoint vector sets.

## Writes and merges

An insert appends to the WAL before changing the active segment. Routing finds
candidate postings, and a capacity-penalized score selects the owner. A posting's
centroid is the mean of its owned vectors. Overlap entries list nearby vectors
in additional postings without duplicating the raw vector data.

A posting splits when its owned count exceeds 450. The split updates the routing
hierarchy and repairs affected overlap lists. Each overlap entry stores its
centroid distance so repair can reuse it.

The active segment seals at its configured threshold. Sealing changes metadata
without reading vectors or computing distances. When a level accumulates `T`
sealed segments, a static build replaces them with a segment over their live
union at the next level. The default merge factor is two.

A merge writes to a staging directory on the same filesystem as the index,
flushes its output, and atomically replaces the manifest. Readers retain the
segment set they started with until their queries finish.

## Queries and deletion

The posting budget is divided among nonempty segments. Beam descent selects
postings within each segment, and an exact squared-L2 scan evaluates their
vectors. Top-k processing deduplicates overlap hits and breaks distance ties by ID.

Deletes add tombstones. Queries exclude tombstoned IDs before bounded top-k
admission so deleted candidates cannot displace live results. Merges remove the
corresponding vectors from storage.

Sealed segments are immutable. Reads of the active segment hold a shared lock.
Foreground and background thread pools separate query and insertion work from
merges.

## Module boundaries

| Area                                     | Responsibility                                                    |
| ---------------------------------------- | ----------------------------------------------------------------- |
| `include/vdb/`                           | Shared interfaces                                                 |
| `src/internals/`                         | Storage, distance kernels, top-k, thread pools, WAL               |
| `src/routing/`, `src/clustering/static/` | Routing and static segment builds                                 |
| `src/clustering/inplace/`                | Active segment insertion, splitting, and repair                   |
| `src/lsm/`                               | Segment lifecycle, manifests, recovery, tombstones, query budgets |
| `src/api/`, `tools/`                     | Public API and command-line tools                                 |

Dependencies run from API to LSM, clustering, and Internals. In-place clustering
also calls the shared read-only routing code. Shared header changes belong to
Interfacing; implementations belong to their respective modules.
