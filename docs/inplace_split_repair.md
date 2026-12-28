# In-place split repair

In-place clustering, restructuring half: `split`, `repair`, `hierarchy_patch`.
Owners: **Anuj and Ansh** (pairs changed on 9 Dec: Shridhar moved to the insert side with Atin).
Branch `inplace/split-repair`. Implements the split-repair design note (draft, sections 1–10)
with **Option A (frozen centroids)**, which is still waiting on sign-off (see "Decisions").

The module is tested in isolation. Production insert and centroid policy still need integration.
The split tests link vdb::formats to check the same hierarchy encoder used by the segment writer.
The hierarchy exports level-local child IDs, separate owned and overlap CSR arrays, and posting IDs at level zero.
The view borrows storage from the current snapshot. Hold the active segment read lock while using it.
When vdb::routing is available, the full-beam test also exercises routing::descend on the exported levels.

---

## 1. What is in this branch

| file | owner (plan) | what it is |
|---|---|---|
| `src/clustering/inplace/repair.{hpp,cpp}` | split repair | **bounded membership repair**: sets S, D, V, C, posting filter, decrease rule, delta buffers |
| `src/clustering/inplace/split.{hpp,cpp}` | split repair | deterministic two-means, exact centroids/radii, soft cap, recursive guard, `split_and_repair` |
| `src/clustering/inplace/hierarchy_patch.{hpp,cpp}` | split repair | installs children in the hierarchy, splits overflowing parents up to a new root, routing overlap, `HierarchyView` export, audit |
| `src/clustering/inplace/active_state.{hpp,cpp}` | **shared contract** (both halves) | per-vector state, postings, reverse index, hierarchy, as the plan lists them |
| `src/clustering/inplace/router.{hpp,cpp}` | stand-in | exhaustive routing, and `beam_descend`, a stand-in for `routing::descend` (static team) on the same `HierarchyView` |
| `src/clustering/inplace/centroid_distance.hpp` | stand-in | float squared-L2 with 8 fixed accumulators, a stand-in for `distance::l2_one_to_many` (kernels team) |
| `tests/unit/inplace/support/` | tests | shadow full recompute, consistency auditor, **stub insert with frozen centroids**, `TestPool`, deterministic data generators |
| `tests/unit/inplace/split_repair_test.cpp` | tests | the gate and every test in design-note section 7 |

Edits to files outside this module (both small, and both Interfacing's to merge): the root
`CMakeLists.txt` adds the `vdb_inplace` library, and `tests/CMakeLists.txt` adds `vdb_inplace_tests`.
**No change to `include/vdb/`.**

Local routing, distance, test insertion and thread-pool implementations allow isolated tests.
Production wiring still requires checking error handling, scratch allocation and numerical agreement.

## 2. Decisions this code takes (each one needs review)

1. **Centroids are frozen between restructures (Option A).** A centroid is the exact mean of
   its owned vectors at the split that created it. Insert only does
   `radius² = max(radius², d²(x, c_owner))`. This keeps every stored distance exact, keeps I4
   exact at no cost, and makes the two-distance decrease rule exactly equal to a full
   recomputation. **The architecture doc and team plan still say "running mean". The
   architecture author has to sign off on this, and so do the insert half (Atin, Shridhar), because
   `insert.cpp` must not move centroids.** If the team picks Option B instead, the gate becomes
   a tolerance and V/C need a full rescore.
2. **Leaf overlap rule.** Include every non-owner posting whose centroid distance is at most
   `(1 + δ) × d1`, where `d1` is the nearest centroid distance. There is no count limit.
   Store the owner once in its owned list. The implementation compares squared distances.
   For a global guarantee, use exhaustive routing at insert and repair. A limited beam can
   miss qualifying postings. Routing overlap between hierarchy levels is a separate rule.
3. **No ownership reassignment** for displaced vectors (no LIRE in v1). D vectors keep their
   owner, and I5 still lists them at their true nearest.
4. **Two-means:** the first seed is uniform, the second is k-means++, both from `splitmix64(seed ^ split_counter)`.
   Then Lloyd iterations with ties going to child `a`. Final centroids are **integer sums / count**,
   so they are bit-identical on every compiler. Balance is plain (open question 5).
5. **Soft cap:** identical vectors can't be split. The posting stays oversized and the next
   attempt waits until it grows 50% more, so it isn't retried on every insert.
6. **Slot reuse:** child `a` reuses `s`'s PostingId and child `b` is appended. Repair still treats `s` as
   removed. `generation` increments on `s` at every split; this is the split-generation
   counter the batch-insert apply phase needs.
7. **Distances are squared everywhere** (`CentroidDistance`). The overlap test is
   `d² ≤ (1+δ)²·d1²` and the filter is `‖c_p−c'‖² ≤ (2+δ)²·ρ_p²`. Radii are stored squared, and
   `PostingView::radius` is their sqrt.
8. **Filter slack:** relative 1e-4, absolute 1e-6, both on the squared bound. A false admit
   costs work, and a false prune costs recall silently.
9. **Ties:** "nearest" is always the lexicographic minimum of `(distance, posting id)`.

## 3. How a split is repaired

`split_and_repair(state, s)` runs: two-means → install `a`, `b` (with exact centroids and radii,
and empty lists) → `hierarchy_on_split` → `repair_after_split`. It then splits each child at
most once more if the child is still over the cap.

| set | who | work |
|---|---|---|
| S | `owned(s)` | owner = `a`/`b`. Full rescore through the router |
| D | `R[s] \ S` | owner unchanged. Full rescore, because `d1` can grow and the threshold loosens |
| V | rows in `s`'s overlap list `\ (S∪D)` | drop `s`, compute 2 distances, apply the decrease rule |
| C | owned rows of filter-admitted postings `\ (S∪D∪V)` | compute 2 distances, apply the decrease rule |

**Beam rescore.** For S and D, combine the beam with the owner, both split children and
the stored non-owner memberships. The old slot has a new centroid, so discard its old
distance. Frozen centroids make the remaining cached distances valid. Sort and deduplicate
before selecting the nearest posting. A posting outside this union can still be missed.

**Hierarchy and sealing.** After rebalancing, a parent that lost its last owned child can
promote a secondary child if its primary parent owns at least two. Keep only ancestors on
primary paths from the leaves and rebuild both directions of any remapped edges. This pass
is linear in the hierarchy size. Posting IDs survive compaction. Internal node IDs can change
after a split, so callers must reacquire the hierarchy under the read guard. Use the exact
level-zero centroid block from this view as the posting centroid block when encoding.
The hierarchy audit and encoder require a nonempty owned list for every internal node.

**Decrease rule:** `(d1, nearest) = lexmin((d1, nearest), (da, a), (db, b))`. Then keep the stored
entries with `d ≤ f·d1`, and add `a`/`b` when they qualify. No other distances are needed.

**Apply:** each per-row result is diffed against the old state into
`(posting, row, add|remove, dist)` deltas. `s`'s old lists are discarded wholesale, never
diffed, because `a` reuses the id. The deltas are sorted and merged into the posting-side lists and `R`
in one serial pass. A missing or duplicate entry returns `StatusCode::internal`: a broken
mirror is reported, never silently patched.

**Threading:** the filter runs in parallel over chunks of postings. The rows run in parallel over
units (S/D/V chunks of `row_grain` rows, one unit per candidate posting). Workers only read
shared state and write their own result slot. Every shared write happens in the serial apply.
Output is identical for any pool, thread count and grain (tested).

**Insert-side contract.** For repair to stay exact, insert must:
- route, then set `owner`, `nearest`, `d1` and an `overlap` that is sorted by posting id and
  excludes the owner;
- call `postings[p].append_overlap({row, d})` for each overlap, then append `row` to `R[nearest]`
  and `owned[owner]` (rows are increasing, so appends stay sorted);
- raise the radius only, and never move the centroid;
- call `split_and_repair` when `needs_split(state, owner)`.

The insert example is `stub_insert` in `tests/unit/inplace/support/inplace_support.cpp`.
Posting-side `overlap_rows` and `overlap_distances` have the same length and share row order.
The per-vector list is unchanged. After validating the posting ID, a read guard can return
`state.postings[p].view(p)` directly. All spans borrow memory until the guard expires.
Distances stay squared and the view reports an unsquared radius.

## 4. Tests

```bash
cmake -S . -B build/rel -DCMAKE_BUILD_TYPE=Release -DCMAKE_DISABLE_FIND_PACKAGE_GTest=ON
cmake --build build/rel --target vdb_inplace_tests -j8
./build/rel/tests/vdb_inplace_tests
```

Scale knobs: `VDB_FUZZ_CASES` (default 120), `VDB_FUZZ_SEED` (new random configurations per seed),
`VDB_GATE_N` (10000), `VDB_INTEGRITY_N` (50000),
`VDB_GATE_LAMBDA` (0.3 × the typical pair distance²). `-DCMAKE_DISABLE_FIND_PACKAGE_GTest=ON`
avoids picking up an old system GoogleTest; CMake then fetches the pinned v1.18.

| test | design note § | what it proves |
|---|---|---|
| `Membership.IncludesEveryEligibleNonOwnerAfterSplit` | | four qualifying non-owners including two exactly at the cutoff, with a fifth excluded |
| `RepairGate.EquivalentToFullRecomputeAfterEverySplit` | 7.1, 7.2, 7.5 | 10K × 128-d, exhaustive routing, 20% displacement. After **every** natural split (37) and 50 forced splits, every row's `(nearest, d1, overlap)`, every posting-side list, `R`, owned lists and radius are **bit-identical** to a full O(N·K) recompute. Also checks that no row outside S∪D∪V∪owned(candidates) changed |
| `StoredDistanceIntegrity.AfterManyInserts` | 7.3 | 50K inserts: every stored distance equals a fresh recompute, radii are exact, the mirrors hold |
| `Constructed.R1RegressionProbeFoundOnlyThroughFilter` | 7.4 | R1 port to L2: the probe at 65° is owned at 100°, the split creates a child near 45°, there are ten distractors. Only the filter can find it. Its nearest moves to the child and the old overlap entry is dropped |
| `Constructed.DisplacedVectorWhoseNearestSplits` | 7.4 (D) | `d1` grows, and a posting that was never in the stored list enters, so a full rescore is required |
| `Constructed.VectorReachedOnlyThroughOverlapList` | 7.4 (V) | a vector listing `s` only in its overlap is repaired |
| `Split.*` | | exact means and radii, determinism, soft cap and its back-off |
| `Determinism.IdenticalAtEveryThreadCountAndGrain` | 7.6 | serial and 1/2/4/16 threads × 3 row grains × 2 posting grains give one hash |
| `BeamMode.ConsistentAndMissRateMeasured` | 7.7 | production routing: the mirrors, stored distances and radii stay consistent. Reports the beam miss rate |
| `Hierarchy.FullBeamReachesEveryPostingWithExactDistances` | | a multi-level patched hierarchy reaches every posting, and the descent distances equal the exhaustive ones |
| `Fuzz.RandomConfigurationsMatchFullRecompute` | | random data kind (blobs, uniform, low-entropy ties, duplicates, SIFT-like), dim 1–64, threshold 4–60, δ 0–2, λ 0–1×, pool on/off, random grain. Full check after every split, plus 10 forced splits per case |
| `Errors.*` | | malformed events are rejected, and a corrupted posting-side list is always detected |

### Historical results for the original package (9 Dec 2026, Apple M-series)

| run | result |
|---|---|
| AppleClang 21, Release | 13/13 pass, about 7 s |
| GCC 16, Release | 13/13 pass, **same state hash `d346c4b7e34a9f05`** and identical stats (cross-compiler determinism) |
| ASan + UBSan | 13/13 pass, no reports |
| TSan (determinism + fuzz with pools) | pass, no races |
| Whole-repo CTest (existing team tests + ours) | 34/34 pass |
| ASan + UBSan and TSan at full test sizes | 13/13 pass each, zero reports, same hash |
| Stress fuzz: 5 seeds × 2,000 configurations (3 on clang, 2 on GCC) | **517,378 splits, all bit-identical** |
| Gate at 30K vectors | 92 natural + 50 forced splits, all bit-identical |
| Stored-distance integrity at 200K inserts | pass (457 splits) |

Measured in the gate (10K × 128-d SIFT-like, L=300, cap 450, δ=0.2): mean |S|=451, |D|=157, |V|=672,
|C|=3,018. The **filter passes 66% of postings**: as the plan predicted, it is sound but not
selective. Repair costs about 19K distances per split (36 filter, 11.9K rescore, 7.4K checks), against
about 380K for a full recompute at this size.

Beam stand-in (uniform 32-d, beam 8): **3.2% nearest miss and 10.2% second-nearest miss**. That is above the plan's
1% line, so the overlap decision needs a wider beam. At 60K vectors (864 postings) the same
beam 8 misses 13.9% / 27.2%, so the beam has to grow with the posting count (the plan's
1.25 × posting budget rule). This was measured on the stand-in descent, so re-measure it with
the real `routing::descend`.

## 5. Findings to raise with the team

1. **λ = 0.25 does nothing on raw uint8 vectors.** The penalty `λ·(n−L)/L` is at most ±0.25,
   while squared L2 on SIFT uint8 is around 10⁴–10⁵. The measured 11% displacement came from the
   normalised Python prototype. With λ = 0.25 the C++ build would have about 0% displacement. The tests use
   λ scaled to the data. This affects the static team's builder too, so take it to the
   architecture author.
2. **The kernels must be pure functions of (x, c).** `d(x,c)` must return the same bits from
   `l2_one_to_many`, `l2_many_to_many`, alone or batched, at any thread count. Otherwise stored
   distances differ from recomputed ones and the gate fails, even with frozen centroids.
3. **`Counters` lacks repair fields.** We report |S|, |D|, |V|, |C|, the pass rate, distances by
   phase and nearest-changed in `RepairStats`. Adding them to `include/vdb/counters.hpp` is a
   header request for Vishrut's weekly window.
4. **Tombstones are ignored by repair** (open question 4). Deleted rows get repaired like live
   ones. That is correct but wasted work. Once the tombstone set exists, decide whether to skip them.
5. The CMake edits touch two Interfacing-owned files (listed in section 1).

## 6. Not done yet

- Wire production calls to the kernels and router. Keep the exhaustive oracle independent.
- Python `gen_fixtures.py` repair-fixture mode, so C++ can be compared with the oracle (the
  current gate compares C++ against a C++ shadow, which design-note section 7 allows).
- Two-means with the capacity penalty (open question 5) and the tighter pruning in
  design-note section 5 (`ρ_p + (1+δ)·maxd1_p` and the per-vector Elkan skip). Add these only
  after the gate passes on the real kernels.
- MSVC/Windows determinism run (it needs the CI matrix).
