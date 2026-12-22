#pragma once

// Bounded membership repair after a split (design note sections 4-6).
//
// A split replaces posting s by children a (reusing s's slot) and b. Every vector whose
// state can change is in exactly one of four sets:
//   S  owned(s)                          new owner a or b      full rescore
//   D  R[s] \ S   (nearest was s)        owner unchanged       full rescore (d1 may grow)
//   V  s's overlap list \ (S u D)        owner unchanged       drop s, 2 distances, decrease rule
//   C  owned(p) \ (S u D u V) for every posting p passing the filter
//                                         owner unchanged       2 distances, decrease rule
// Posting filter: admit p when ||c_p - c'||^2 <= (2+delta)^2 * rho_p^2 for c' = c_a or c_b
// (with slack). With frozen centroids (Option A) the result is exactly equal to a full
// recomputation in exhaustive routing mode; the gate test checks this bit for bit.
//
// Threading: per-row results are computed in parallel (fixed grain, one task per candidate
// posting); every shared list (posting-side overlap, reverse index) is written in one serial
// pass afterwards, from deltas sorted by (posting, row). Output is identical at any thread
// count.

#include "active_state.hpp"
#include "router.hpp"

#include "vdb/counters.hpp"
#include "vdb/status.hpp"
#include "vdb/threading.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace vdb::inplace {

// Admit at the boundary: a false admit costs work, a false prune silently costs recall.
// Slack is applied to the squared bound.
inline constexpr float kFilterRelativeSlack = 1e-4F;
inline constexpr float kFilterAbsoluteSlack = 1e-6F;

struct SplitEvent {
    PostingId removed = invalid_posting;   // s. Treated as removed even though a reuses it.
    PostingId child_a = invalid_posting;   // usually == removed (slot reuse)
    PostingId child_b = invalid_posting;   // new posting
    std::vector<RowId> old_owned;          // owned(s) before the split, sorted
    std::vector<RowId> old_nearest_of;     // R[s] before the split, sorted
    std::vector<OverlapEntry> old_overlap; // s's posting-side overlap list, sorted by row
};

struct RepairOptions {
    RoutingOptions routing;          // exhaustive for the gate; beam in production
    ThreadPool* pool = nullptr;      // nullptr runs serially
    std::size_t row_grain = 64;      // rows per task for S, D and V
    std::size_t posting_grain = 256; // postings per task for the filter
    bool trace = false;              // keep S, D, V and the candidate list (tests)
};

struct RepairStats {
    std::size_t s_rows = 0;
    std::size_t d_rows = 0;
    std::size_t v_rows = 0;
    std::size_t c_rows = 0;
    std::size_t postings_tested = 0;    // postings the filter looked at
    std::size_t candidate_postings = 0; // postings the filter admitted
    std::uint64_t distances_filter = 0;
    std::uint64_t distances_rescore = 0;
    std::uint64_t distances_checks = 0;
    std::size_t rows_changed = 0;
    std::size_t nearest_changed = 0; // briefing 11.9: vectors whose nearest moved
    std::size_t posting_deltas = 0;
    // Filled only when RepairOptions::trace is set.
    std::vector<RowId> s_set;
    std::vector<RowId> d_set;
    std::vector<RowId> v_set;
    std::vector<PostingId> candidates;
};

// Requires: split already installed a and b (centroids, owned lists, exact radii, empty
// overlap and reverse-index lists) and patched the hierarchy. Per-vector state of every row
// is still the pre-split state. On return every invariant (I4, I5, nearest/d1, the
// posting-side mirror and R) holds again.
[[nodiscard]] Status repair_after_split(ActiveState& state, const SplitEvent& event,
                                        const RepairOptions& options, RepairStats& stats,
                                        Counters& counters);

} // namespace vdb::inplace
