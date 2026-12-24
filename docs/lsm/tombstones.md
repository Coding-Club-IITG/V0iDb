# Tombstone Set

## Scope

`vdb::lsm::TombstoneSet` stores deleted external `VecId` values. It is a module
local building block for immutable query views, atomic batch updates, canonical
serialization, and deletion-density calculations. It does not own segment rows
or perform WAL, file, manifest, merge, vacuum, or query-filtering work. The
public `vdb::Tombstones::contains()` interface remains unchanged.

The mutable owner keeps one sorted, unique, immutable ID generation. A snapshot
copies a shared pointer to that generation while holding the publication mutex;
later writes publish a different generation, so existing snapshots retain their
membership and enumeration results. Snapshot membership uses binary search and
does not allocate or take a lock. Writers serialize through a writer mutex,
prepare the full replacement before publication, and hold the publication mutex
only while reading or swapping the generation pointer. Batch add and retire
publish once, or make no change when their normalized input has no effect.

Retiring an ID removes its deletion marker after physical deletion is durable.
It does not restore a vector. The owner of persistence must coordinate a
derived tombstone generation with the segment and WAL checkpoint publication.

## API semantics

- IDs are `VecId` external identifiers; segment-local `RowId` values are not
  accepted.
- Add and retire are idempotent. Batch input can be unsorted and contain
  duplicates. Unknown IDs in a retirement are ignored.
- Snapshot enumeration is ascending by unsigned ID. `without()` returns a new
  immutable snapshot and leaves its source unchanged.
- `deletion_stats()` counts matching collection entries. Repeated IDs in the
  input span each count as an entry. Empty input yields `{matched=0,total=0}`,
  with `live()==0` and `fraction()==0.0`.
- Thresholds must be finite and in `[0,1]`. The inclusive comparison is
  `matched > 0 && fraction() >= threshold`; thus zero means at least one
  tombstone and an empty collection never reaches a threshold.
- Allocation and length failures in operations returning `Status` or
  `StatusOr` are reported as `resource_exhausted`. Mutations keep the old
  generation if preparation fails.

## Serialized format, version 1

All multi-byte integers use little-endian encoding. A record contains exactly
one 24-byte header, `count` 8-byte IDs in strictly ascending order, and a
4-byte checksum. There are no trailing bytes.

| Offset | Width | Field | Value or validation |
| ---: | ---: | --- | --- |
| 0 | 8 | Magic | ASCII `V0IDBTMB` |
| 8 | 4 | Version | `1`; other versions return `failed_precondition` |
| 12 | 4 | Header size | `24` |
| 16 | 8 | ID count | Must equal payload bytes divided by 8 |
| 24 | `8 * count` | IDs | Strictly ascending unsigned `VecId` values |
| `24 + 8 * count` | 4 | CRC-32C | Checksum over header and IDs |

The exact record size is `28 + 8 * count`. The empty set is a valid 28-byte
record. CRC-32C uses the repository's reflected Castagnoli polynomial
`0x82F63B78`, initial register `0xFFFFFFFF`, and final XOR `0xFFFFFFFF`; it is
stored as a little-endian `u32`. The existing implementation in
`src/internals/binary_encoding.{hpp,cpp}` is reused.

Deserialization checks the minimum size, magic, version, header size, payload
divisibility, count, and checksum before allocating IDs. It checks strict
ascending order before constructing the mutable owner. Truncated data, trailing
data, count mismatch, checksum mismatch, duplicate IDs, and unsorted IDs return
`corrupt_data`.

Canonical golden records:

- Empty set: `5630494442544D4201000000180000000000000000000000F6EE6828`.
- IDs `{1, 5, UINT64_MAX}`:
  `5630494442544D420100000018000000030000000000000001000000000000000500000000000000FFFFFFFFFFFFFFFF70EF8058`.

This encoding describes the set only; it contains no mutation history and does
not perform filesystem writes or durability operations.

## Integration boundary

The `CoreLsmIndex` currently has its own private tombstone owner and publishes
`shared_ptr<const vdb::Tombstones>` in `LsmSnapshot`. This module is available
through `vdb::lsm::TombstoneSet` and its snapshots can be converted to that base
pointer. Replacing the core's private state and pairing serialized snapshots
with manifest/WAL publication remains a separate integration change. In
particular, a physically removed ID must not retain a stale marker across a
later valid reinsertion.
