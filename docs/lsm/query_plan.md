# LSM Query Planner, Shared Test Doubles, Differential Oracle, and Benchmarks

**Owner:** Jay Khandelwal  
**Branch:** `feat/lsm-query-plan` (based on `feat/lsm-core-cascade` at `825f6ea`)  
**Status:** Draft for team review (no changes to `include/vdb/`)

## 1. Scope and boundaries

This branch delivers the query-planning, shared mock, differential-testing, and mock-backed
benchmarking components that do not depend on `feat/lsm-persistence` or Phase 3 real
clustering/internals factories:

1. **Query planner (`src/lsm/query_plan.cpp`)**: implements `vdb::QueryPlan::allocate` per
   `include/vdb/lsm.hpp` and `docs/interfaces.md`.
2. **Unit tests (`tests/unit/lsm/query_plan_test.cpp`)**: validates empty/all-empty indexes,
   single active segment, insufficient budgets, unequal sizes, largest-remainder rounding,
   `SegmentId` tie-breaking, deterministic ordering, and 64-bit/128-bit/beam overflow safety.
3. **Shared LSM test doubles (`tests/unit/lsm/support/lsm_test_doubles.hpp`)**: consolidates
   and extends the temporary test doubles with `FakeSegmentBuilder` (concatenating rows
   without clustering), `BuilderMergeBackend`, WAL replay corruption injection, and
   out-of-order `ManualExecutor::run_at()`. `fake_lsm_doubles.hpp` remains as a thin
   compatibility include so existing tests build unchanged.
4. **Python differential oracle & fixture (`python/gen_lsm_fixtures.py`,
   `tests/fixtures/lsm_oracle.vdbfixture`, `tests/differential/lsm_oracle.cpp`)**: verifies
   `QueryPlan::allocate`, `Cascade` transitions + exact `WA(s, T)` summation, and
   deterministic `CoreLsmIndex` lifecycles (both `FakeMergeBackend` and `BuilderMergeBackend`).
5. **Mock-backed LSM benchmarks (`bench/lsm_benchmark.cpp`)**: measures `QueryPlan::allocate`
   scaling, exact write amplification across merge factors `T`, pending-merge accumulation,
   and snapshot + query-budget read amplification.

**Deferred until Phase 3 real clustering/internals (`Wal`, `ThreadPool`, `MutableSegment`, production `SegmentBuilder`) land on `main`:**
- True merge-vs-direct-static equivalence against the clustered production `SegmentBuilder`.
- End-to-end wall-clock / `scan_distances` / `pages_touched` benchmarks over real clustered segments and real disk WAL.

*(Crash-recovery, manifest, WAL-replay, vacuum differential tests, and zero-copy composite-merge / global-manifest persistence benchmarks are now implemented alongside `docs/lsm/persistence_design.md`.)*

## 2. Query planner (`vdb::QueryPlan::allocate`)

### Algorithm

1. Reject `params.posting_budget == 0` with `StatusCode::invalid_argument`.
2. Scan `units`, skipping entries with `live_vectors == 0`. Reject any nonempty unit whose
   `segment == nullptr` with `StatusCode::invalid_argument`.
3. If no nonempty units remain, return an empty allocation vector.
4. Compute `effective_budget = max(params.posting_budget, nonempty_count)`, assign `1`
   posting to each nonempty unit, and set `remaining = effective_budget - nonempty_count`.
5. Distribute `remaining` proportionally to `live_vectors` using exact portable unsigned
   128-bit integer arithmetic (`Uint128` with two `uint64_t` limbs — no `__uint128_t`
   extension, portable across GCC, Clang, and MSVC):
   - Accumulate `W = sum(live_vectors)` in `Uint128` (prevents overflow even when multiple
     segments hold near-`UINT64_MAX` counts).
   - For each nonempty unit, compute `(q_i, r_i) = divmod(remaining * live_vectors_i, W)`.
     When both numerator and denominator fit in 64 bits, a single native `uint64_t` division
     fast path runs; otherwise exact 128-bit binary long division executes.
   - Assign `leftover = remaining - sum(q_i)` extra postings (`+1` each) to the top `leftover`
     entries ranked by `(remainder descending, SegmentId ascending, unit_index ascending)` via
     `std::nth_element`.
6. Emit `QueryAllocation` records in original `units` order (`unit_index` indexing `units`).
7. Compute `beam = ceil(5 * postings / 4)` as `postings + (postings / 4) + (postings % 4 != 0)`
   with an explicit pre-addition overflow check (`StatusCode::resource_exhausted` if
   `postings + extra > SIZE_MAX`).

## 3. Shared LSM test doubles

`tests/unit/lsm/support/lsm_test_doubles.hpp` provides reusable deterministic mocks for:
- `VectorStore` (`FakeVectorStore`) and `MetadataStore` (`FakeMetadataStore`)
- `SegmentRead` (`FakeSegmentRead`), `Segment` (`FakeImmutableSegment`), `MutableSegment`
  (`FakeMutableSegment`)
- `SegmentBuilder` (`FakeSegmentBuilder`): concatenates surviving rows in order without
  clustering, enforces zero-filled vector padding tails, rejects empty builds, records build
  options/staging directories, and supports failure/hook injection
- `Wal` / `WalReplay` (`FakeWal`, `FakeWalReplay`): enforces remove-record payload rules,
  monotonic LSNs across truncation, and replay corruption injection
- `ThreadPool` (`ManualExecutor`): supports inline mode, FIFO/LIFO/arbitrary-index task
  execution (`run_next`, `run_last`, `run_at`, `run_all`), and lowest-index-error
  `parallel_for`
- `MergeBackend` (`FakeMergeBackend` and `BuilderMergeBackend`)

Verified independently by `tests/unit/lsm/lsm_test_doubles_test.cpp`.

## 4. Differential oracle (`VDBLSM01`)

`python/gen_lsm_fixtures.py` generates `tests/fixtures/lsm_oracle.vdbfixture` (little-endian,
seed `20261225`, checked in CI/CTest via `--check`):
- **Section 1**: 72 `QueryPlan::allocate` cases (12 handcrafted boundary/overflow cases + 60
  randomized cases) computed with exact Python arbitrary-precision integers.
- **Section 2**: 4 tiered cascade traces (`T in {2, 3, 4, 5}`) cross-checked in Python against
  the exact closed-form summation `sum_{i >= 1} floor(s / T^i) * T^i * M`.
- **Section 3**: 3 deterministic end-to-end LSM workloads exercising eager/deferred merges,
  deletes before/after seal, in-flight deletes during queued merges, empty replacements,
  multi-level carries, and live snapshot query budgets. C++ replays every workload against
  both `FakeMergeBackend` and `BuilderMergeBackend`.
