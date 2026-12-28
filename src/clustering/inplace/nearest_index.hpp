#pragma once

// Reverse index R[p] -> sorted RowIds whose nearest centroid is posting p.
//
// OWNERSHIP: insert side (Shridhar), operating over ActiveState's shared
// per-posting `nearest_of` lists so both halves stay in sync without breaking
// the existing ActiveState layout.
//
// Why this exists: under capacity displacement (~11% of vectors), a vector's
// `nearest` centroid may differ from its `owner`. When posting s splits, repair
// needs set D = R[s] \ owned(s) directly in O(|R[s]|) instead of scanning all
// N vectors.
//
// Invariants maintained by every mutating function in this module:
//   - Every R[p] is strictly sorted ascending with no duplicate RowIds.
//   - R[p] mirrors VectorState::nearest: r is in R[p] iff state.rows[r].nearest == p.
//   - Missing removals or duplicate insertions return StatusCode::internal; a
//     broken mirror is reported loudly, never silently patched.

#include "active_state.hpp"

#include "vdb/status.hpp"
#include "vdb/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace vdb::inplace {

// One reverse-index mutation produced during repair or reassignment.
// add == false (remove) sorts before add == true (insert) for the same (posting, row).
struct NearestDelta {
    PostingId posting = invalid_posting;
    RowId row = 0;
    bool add = false;
};

// Monotonic insertion only. The caller has checked the tail and reserved a slot.
inline void nearest_index_append_prepared(Posting& posting, RowId row) noexcept {
    posting.nearest_of.push_back(row);
}

// Registers `row` in R[nearest]. Uses an O(1) append fast path when `row` is
// strictly greater than the current tail (the normal monotonic insert path),
// and falls back to a sorted insert otherwise.
// Rejects out-of-range posting IDs (invalid_argument) and duplicates (internal).
[[nodiscard]] Status nearest_index_add(ActiveState& state, PostingId nearest, RowId row);

// Removes `row` from R[nearest] (e.g., on insert rollback or single-row update).
// Rejects out-of-range posting IDs (invalid_argument) and missing rows (internal).
[[nodiscard]] Status nearest_index_remove(ActiveState& state, PostingId nearest, RowId row);

// Moves `row` from R[old_nearest] to R[new_nearest]. Validates both posting IDs
// before mutating so a bad argument never leaves R partially updated.
[[nodiscard]] Status nearest_index_move(ActiveState& state, PostingId old_nearest,
                                        PostingId new_nearest, RowId row);

// Returns a read-only view of R[posting] (sorted ascending), or an empty span if
// `posting` is out of range.
[[nodiscard]] std::span<const RowId> nearest_index_rows(const ActiveState& state,
                                                        PostingId posting) noexcept;

// Returns true when `posting` is in range and R[posting] is empty. Used by
// repair preconditions to verify newly installed split children start clean.
[[nodiscard]] bool nearest_index_is_empty(const ActiveState& state, PostingId posting) noexcept;

// Atomically extracts R[posting] (to populate SplitEvent::old_nearest_of) and
// leaves R[posting] empty so child `a` reusing the slot starts clean.
[[nodiscard]] StatusOr<std::vector<RowId>> nearest_index_take(ActiveState& state,
                                                              PostingId posting);

// Sorts `deltas` by (posting, row, add) and applies them to every touched R[p]
// in one deterministic linear merge pass. Validates all posting IDs before
// mutating. Returns StatusCode::internal on any missing removal or duplicate add.
[[nodiscard]] Status nearest_index_apply_deltas(ActiveState& state,
                                                std::vector<NearestDelta>& deltas);

// Reconstructs every R[p] from scratch using state.rows[r].nearest (used by
// bulk load, recovery, or test fixtures).
[[nodiscard]] Status nearest_index_rebuild(ActiveState& state);

// Structural audit: checks that every R[p] is strictly sorted, every entry is in
// range and mirrors state.rows[r].nearest, and total indexed rows == row_count().
[[nodiscard]] Status nearest_index_check(const ActiveState& state);

} // namespace vdb::inplace
