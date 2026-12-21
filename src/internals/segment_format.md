# Proposed version 1 segment format

This records the implemented draft. The mentor's row widths, overlap layout,
centroid/radius alignment, hierarchy levels, metadata density rules, validation,
and durability boundaries are requirements. Header fields, directory records,
metadata filenames and JSON schema below are implementation choices pending
team review. This is not a statement that a golden format has been approved.

## Common binary envelope

All numbers are little-endian. Floats use IEEE-754 binary32. Never dump C++ structs.
Every binary file begins with the following 64-byte header:

| Offset | Width | Meaning |
| --- | --- | --- |
| 0 | 8 | ASCII V0IDBSEG |
| 8 | 4 | Version, currently 1 |
| 12 | 4 | File kind, numbered below |
| 16 | 8 | Header size, 64 |
| 24 | 8 | Payload size, excluding header |
| 32 | 8 | Count |
| 40 | 8 | Auxiliary count |
| 48 | 8 | Reserved, zero |
| 56 | 4 | Header CRC-32C |
| 60 | 4 | Reserved, zero |

CRC-32C uses reflected Castagnoli polynomial 0x82F63B78, initial register
0xFFFFFFFF and final XOR 0xFFFFFFFF. Header CRC covers all 64 header bytes with
bytes 56 through 59 zeroed. The manifest's whole-file CRC includes the completed
header, every payload byte, and padding. The CRC of ASCII 123456789 is E3069283.

Every numeric section starts at a multiple of 64 bytes. Alignment padding is zero.
Payload offsets below are relative to byte 64 of the file, not the file start.
There is no trailing padding after the final section unless needed to locate an
empty aligned section. Readers reject unexpected trailing bytes.

## Core files

| Kind | Name | Count | Auxiliary count | Payload |
| --- | --- | --- | --- | --- |
| 1 | base.vecs | n | padded_dim | n times padded_dim uint8 components |
| 2 | base.ids | n | 0 | n uint64 external IDs |
| 3 | postings.offsets | K | n | K+1 uint64 offsets |
| 4 | postings.owned | n | 0 | n uint32 row IDs |
| 5 | postings.overlap | K | replica count | K+1 uint64 offsets; aligned uint32 rows; aligned float32 squared distances |
| 6 | centroids.bin | K | padded_dim | K times padded_dim float32 centroids; aligned K unsquared float32 radii |

Vector dimensions are padded to a multiple of 32 components; padded vector bytes
and centroid components are zero. Owned postings are nonempty, sorted by row,
with every row owned exactly once. Overlap rows are sorted, unique, and exclude
their posting's owned rows. Empty overlap lists are valid. Empty segments are not.
External IDs are unique. SegmentIO never changes the supplied row order.

## Hierarchy

Kind 7 is hierarchy.bin. Count is the number of levels including level 0;
auxiliary count is K. Level 0 reuses centroids.bin, has no children, and has no
payload record. Leaf child views are empty. Levels run from leaves to one root.
Child IDs are local to the preceding level.

The payload begins with one 64-byte directory record for each upper level.
Each record contains eight uint64 values: node count, owned entry count, overlap
entry count, centroid section offset, owned-offset section offset, owned-row
section offset, overlap-offset section offset, overlap-row section offset.
After the directory, sections appear in that exact order for each level, each
64-byte aligned. Centroids have node_count times padded_dim float32 values;
both offset arrays have node_count+1 uint64 values. Child arrays use uint32.
Owned children cover the preceding level exactly once; owned lists are nonempty.
Child lists are ascending and duplicate-free; overlap excludes owned children.
No upper centroid means or geometric invariants are recomputed by serialization.

## Metadata

Length zero means absent metadata; a nonempty zero-filled value is real metadata.
NONE emits no files. SPARSE applies below 50% populated; DENSE at 50% and above.
The configured cap defaults to 64 KiB and zero disables nonempty metadata.

| Kind | Name | Count | Auxiliary count | Payload |
| --- | --- | --- | --- | --- |
| 8 | metadata.bin | n | populated | Concatenated raw blob bytes |
| 9 | metadata.offsets | n for DENSE, populated for SPARSE | Blob byte count | count+1 uint64 byte offsets |
| 10 | metadata.rows, SPARSE only | populated | n | Sorted populated uint32 row IDs |

Offsets start at zero and end at the blob byte count. Sparse blob ranges are
nonempty. Dense repeated offsets represent absent metadata.

## Manifest

manifest.json is UTF-8 ASCII-compatible JSON, with no binary envelope or
self-referential checksum. Its schema is implemented by segment_manifest.cpp.
The writer emits a fixed key order, decimal integers without floating conversion,
shortest round-trip float values, no insignificant spaces, and one final newline.
Files appear in ascending kind order, with name, size, and whole-file CRC-32C.
Readers reject duplicate JSON keys, unsafe or unknown filenames, duplicate file
records, missing required files, invalid dimensions/counts/metadata modes and
unsupported versions. Only the named files are opened; orphan cleanup is LSM's job.

Manifest fields record format_version, segment_id, level, n, K, dim, padded_dim,
seal_threshold, seed, branching_factor, T, thread-pool settings, pending-merge
limit, metadata_size_cap, metadata_populated, L, delta, lambda, alpha_cap,
distance, rows_clustered, metadata_mode, durability, backpressure,
hierarchy_nodes, and files. Level-0 rows are insertion order (rows_clustered=false);
merged levels are clustered (rows_clustered=true). Distances use squared_l2;
radii remain unsquared.

## Lifetime, validation and publication

Writer validation precedes file creation. Each binary file is appended
sequentially, synced, closed, reopened read-only, and checked against its full CRC.
The manifest is synced and closed last. Failures return Status and leave all
cleanup to the caller. SegmentIO does not flush directories, atomically publish,
delete files, or implement recovery.

Open checks headers, header CRCs, exact sizes, manifest values, CSR offsets and
metadata indexes, without scanning vector/centroid/posting payloads or full CRCs.
Numerical means, exact radii and overlap-distance correctness belong to vdb_audit.
verify_segment_files performs the separate full-file integrity scan.

The mapped reader requires little-endian IEEE-754 machines and aligned platform
mappings suitable for typed scalar access. Read guards share ownership of mappings,
including the hierarchy descriptor array. They remain valid after the Segment
handle is released. Metadata is borrowed for the guard lifetime.

Platform supplies MappedFile::open_readonly and WritableFile::create_new.
FileAccess is the narrow test seam for these factories. In-memory tests exercise
the complete format path but do not establish actual OS durability or Windows
compatibility. Cross-platform golden samples and filesystem integration remain
required before acceptance.

## Ingest-only intermediate format (`.vdbvec`)

The `.vdbvec` (`VDBVEC01`) format implemented by `sift1m_io` and
`vdb::internals::VectorStore` is an ingest-only intermediate for offline
conversion of raw SIFT `.bvecs`/`.fvecs` datasets (stripping the 4-byte
per-record dimension prefix into 32-byte padded, 64-byte aligned rows). Sealed
segments on disk always use the `V0IDBSEG` files (`base.vecs`, `base.ids`,
etc.) defined above.
