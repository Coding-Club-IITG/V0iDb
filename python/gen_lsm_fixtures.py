"""Generate the LSM differential-testing fixture (VDBLSM01).

Covers three independent Python reference oracles:
1. QueryPlan::allocate exact proportional allocation + largest-remainder tie-breaking.
2. Tiered Cascade level transitions + exact closed-form write amplification WA(s, T).
3. Deterministic LSM lifecycle workloads (inserts, seals, merges, in-flight deletes,
   empty replacements, tombstone retirement, and snapshot query budgets).
"""

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import random
import struct

MAGIC = b"VDBLSM02"
SEED = 20261225
UINT32_MAX = (1 << 32) - 1
UINT64_MAX = (1 << 64) - 1

OP_INSERT = 1
OP_REMOVE = 2
OP_DRAIN_ONE = 3
OP_DRAIN_ALL = 4
OP_CHECKPOINT = 5
OP_VACUUM = 6
OP_CRASH_REOPEN = 7


def oracle_query_plan(units, posting_budget):
    """Exact arbitrary-precision Python reference for vdb::QueryPlan::allocate."""
    if posting_budget == 0:
        return None
    nonempty = [
        (idx, seg_id, live_vectors)
        for idx, (seg_id, live_vectors, _level, _active) in enumerate(units)
        if live_vectors > 0
    ]
    if not nonempty:
        return []

    nonempty_count = len(nonempty)
    effective_budget = max(posting_budget, nonempty_count)
    remaining = effective_budget - nonempty_count
    total_live = sum(live for _, _, live in nonempty)

    postings = [1] * nonempty_count
    remainders = [0] * nonempty_count
    if remaining > 0:
        distributed = 0
        for i, (_, _, live) in enumerate(nonempty):
            q, r = divmod(remaining * live, total_live)
            postings[i] += q
            remainders[i] = r
            distributed += q
        leftover = remaining - distributed
        if leftover > 0:
            ranked = sorted(
                range(nonempty_count),
                key=lambda i: (-remainders[i], nonempty[i][1], nonempty[i][0]),
            )
            for i in ranked[:leftover]:
                postings[i] += 1

    allocs = []
    for i, (unit_idx, _, _) in enumerate(nonempty):
        p = postings[i]
        beam = (5 * p + 3) // 4
        allocs.append((unit_idx, p, beam))
    return allocs


def build_query_plan_cases(rng):
    cases = []

    # Handcrafted edge cases.
    cases.append((0, [(1, 10, 0, 1)]))  # Invalid zero budget.
    cases.append((16, []))  # Empty index.
    cases.append((16, [(1, 0, 0, 0), (2, 0, 1, 1)]))  # All empty.
    cases.append((16, [(42, 500, 0, 1)]))  # Single active unit.
    cases.append((2, [(10, 1000, 1, 0), (20, 0, 0, 0), (30, 50, 0, 0), (40, 250, 0, 1)]))
    cases.append((3, [(10, 1000, 1, 0), (30, 50, 0, 0), (40, 250, 0, 1)]))
    # Equal remainders broken by SegmentId.
    cases.append((6, [(99, 100, 0, 0), (7, 100, 1, 0), (42, 100, 2, 0), (3, 100, 0, 1)]))
    # Interleaved empties + unequal sizes.
    cases.append((
        13,
        [
            (100, 0, 0, 0),
            (50, 100, 1, 0),
            (200, 0, 0, 0),
            (10, 300, 2, 0),
            (5, 600, 0, 1),
            (300, 0, 3, 0),
        ],
    ))
    # Sums exceeding uint64_max (requires 128-bit arithmetic).
    cases.append((10, [(50, UINT64_MAX, 0, 0), (5, UINT64_MAX, 1, 0), (20, UINT64_MAX, 2, 0)]))
    q = 1 << 62
    cases.append((19, [(1, q, 0, 0), (2, 3 * q, 1, 0), (3, UINT64_MAX - 3, 2, 0)]))
    # Max uint32 budget (beam exceeds uint32_max on 64-bit).
    cases.append((UINT32_MAX, [(2, UINT64_MAX, 0, 0), (1, UINT64_MAX, 1, 0)]))
    cases.append((UINT32_MAX, [(9, 1, 0, 1)]))

    # Seeded randomized cases covering skews, ties, empty units, and large counts.
    for case_idx in range(60):
        unit_count = rng.randint(1, 24)
        budget = rng.choice([1, 2, 3, 5, 16, 32, 100, 1000, rng.randint(1, 500)])
        used_ids = set()
        units = []
        for u in range(unit_count):
            while True:
                seg_id = rng.randrange(1, 100000)
                if seg_id not in used_ids:
                    used_ids.add(seg_id)
                    break
            mode = case_idx % 5
            if rng.random() < 0.2:
                live = 0
            elif mode == 0:
                live = rng.randint(1, 10)  # High tie frequency.
            elif mode == 1:
                live = 10 ** rng.randint(0, 6)  # Heavy skew.
            elif mode == 2:
                live = rng.choice([1, 2, 3, 5, 7, 11]) * (1 << 58)  # Sum > uint64_max.
            elif mode == 3:
                live = 100  # Equal sizes -> pure SegmentId tie-breaking.
            else:
                live = rng.randint(1, 100000)
            level = 0 if u == unit_count - 1 else rng.randint(0, 4)
            active = 1 if u == unit_count - 1 else 0
            units.append((seg_id, live, level, active))
        cases.append((budget, units))

    encoded = []
    for budget, units in cases:
        allocs = oracle_query_plan(units, budget)
        encoded.append((budget, units, allocs))
    return encoded


def closed_form_rewrites(seals, merge_factor, seal_size):
    """Exact architecture-doc summation: sum_{i >= 1} floor(s / T^i) * T^i * M."""
    total = 0
    power = merge_factor
    while power <= seals:
        total += (seals // power) * power * seal_size
        power *= merge_factor
    return total


def build_cascade_traces():
    specs = [
        (2, 100, 65),
        (3, 50, 40),
        (4, 17, 65),
        (5, 1, 30),
    ]
    traces = []
    for merge_factor, seal_size, seal_count in specs:
        levels = {}
        rewritten = 0
        sealed_total = 0
        steps = []
        for s in range(1, seal_count + 1):
            levels.setdefault(0, []).append(seal_size)
            sealed_total += seal_size
            while True:
                eligible = [lvl for lvl in sorted(levels) if len(levels[lvl]) >= merge_factor]
                if not eligible:
                    break
                lvl = eligible[0]
                group = levels[lvl][:merge_factor]
                del levels[lvl][:merge_factor]
                if not levels[lvl]:
                    del levels[lvl]
                merged_size = sum(group)
                rewritten += merged_size
                levels.setdefault(lvl + 1, []).append(merged_size)

            expected = closed_form_rewrites(s, merge_factor, seal_size)
            assert rewritten == expected, (
                f"Cascade WA mismatch for T={merge_factor}, s={s}: {rewritten} != {expected}"
            )
            level_snapshot = [(lvl, len(levels[lvl])) for lvl in sorted(levels)]
            total_live = sum(cnt for _, cnt in level_snapshot)
            steps.append((rewritten, sealed_total, total_live, level_snapshot))
        traces.append((merge_factor, seal_size, steps))
    return traces


@dataclass
class OracleSegment:
    seg_id: int
    level: int
    ids: list
    reserved_by: int = 0


@dataclass
class OracleJob:
    job_id: int
    input_ids: list
    input_level: int
    output_id: int
    output_level: int
    pinned_tombstones: frozenset


@dataclass
class OracleLsm:
    merge_factor: int
    seal_threshold: int
    max_pending_merges: int
    next_seg_id: int = 1
    next_job_id: int = 1
    active_id: int = 0
    active_ids: list = field(default_factory=list)
    levels: dict = field(default_factory=dict)
    tombstones: set = field(default_factory=set)
    id_owner: dict = field(default_factory=dict)
    queue: list = field(default_factory=list)

    def __post_init__(self):
        self.active_id = self.next_seg_id
        self.next_seg_id += 1

    def _schedule(self):
        while len(self.queue) < self.max_pending_merges:
            picked = None
            for lvl in sorted(self.levels):
                unreserved = [seg for seg in self.levels[lvl] if seg.reserved_by == 0]
                if len(unreserved) >= self.merge_factor:
                    picked = (lvl, unreserved[: self.merge_factor])
                    break
            if picked is None:
                break
            lvl, chosen = picked
            job_id = self.next_job_id
            self.next_job_id += 1
            for seg in chosen:
                seg.reserved_by = job_id
            output_id = self.next_seg_id
            self.next_seg_id += 1
            self.queue.append(
                OracleJob(
                    job_id=job_id,
                    input_ids=[seg.seg_id for seg in chosen],
                    input_level=lvl,
                    output_id=output_id,
                    output_level=lvl + 1,
                    pinned_tombstones=frozenset(self.tombstones),
                )
            )

    def insert(self, vec_id):
        assert vec_id not in self.id_owner
        self.active_ids.append(vec_id)
        self.id_owner[vec_id] = self.active_id
        if len(self.active_ids) >= self.seal_threshold:
            sealed = OracleSegment(self.active_id, 0, list(self.active_ids))
            self.levels.setdefault(0, []).append(sealed)
            self.active_ids = []
            self.active_id = self.next_seg_id
            self.next_seg_id += 1
            self._schedule()

    def remove(self, vec_id):
        assert vec_id in self.id_owner
        self.tombstones.add(vec_id)

    def drain_one(self):
        if not self.queue:
            return False
        job = self.queue.pop(0)
        bucket = self.levels[job.input_level]
        chosen_set = set(job.input_ids)
        chosen = [seg for seg in bucket if seg.seg_id in chosen_set]
        self.levels[job.input_level] = [seg for seg in bucket if seg.seg_id not in chosen_set]
        if not self.levels[job.input_level]:
            del self.levels[job.input_level]

        surviving = []
        reclaimed = []
        for seg in chosen:
            for vec_id in seg.ids:
                if vec_id in job.pinned_tombstones:
                    reclaimed.append(vec_id)
                else:
                    surviving.append(vec_id)

        for vec_id in reclaimed:
            del self.id_owner[vec_id]
            self.tombstones.discard(vec_id)

        if surviving:
            for vec_id in surviving:
                self.id_owner[vec_id] = job.output_id
            self.levels.setdefault(job.output_level, []).append(
                OracleSegment(job.output_id, job.output_level, surviving)
            )
        self._schedule()
        return True

    def drain_all(self):
        while self.drain_one():
            pass

    def vacuum_one(self, threshold_pct):
        threshold = threshold_pct / 100.0
        candidates = []
        for lvl in sorted(self.levels):
            for seg in self.levels[lvl]:
                if seg.reserved_by != 0 or not seg.ids:
                    continue
                matched = sum(1 for vid in seg.ids if vid in self.tombstones)
                frac = matched / len(seg.ids)
                if matched > 0 and frac >= threshold:
                    candidates.append((-frac, lvl, seg.seg_id, seg))
        if not candidates:
            return False
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        _, lvl, _, target = candidates[0]
        output_id = self.next_seg_id
        self.next_seg_id += 1
        surviving = [vid for vid in target.ids if vid not in self.tombstones]
        reclaimed = [vid for vid in target.ids if vid in self.tombstones]
        for vid in reclaimed:
            del self.id_owner[vid]
            self.tombstones.discard(vid)
        bucket = self.levels[lvl]
        self.levels[lvl] = [seg for seg in bucket if seg.seg_id != target.seg_id]
        if not self.levels[lvl]:
            del self.levels[lvl]
        if surviving:
            for vid in surviving:
                self.id_owner[vid] = output_id
            self.levels.setdefault(lvl, []).append(OracleSegment(output_id, lvl, surviving))
        self._schedule()
        return True

    def crash_reopen(self):
        # Active segment allocates a fresh segment ID on recovery, then replays active_ids.
        self.active_id = self.next_seg_id
        self.next_seg_id += 1
        for vid in self.active_ids:
            self.id_owner[vid] = self.active_id

    def checkpoint(self, query_budget):
        live_ids = sorted(vec_id for vec_id in self.id_owner if vec_id not in self.tombstones)
        tomb_ids = sorted(self.tombstones)
        sealed_count = sum(len(bucket) for bucket in self.levels.values())
        active_live = sum(1 for vec_id in self.active_ids if vec_id not in self.tombstones)

        units = []
        for lvl in sorted(self.levels):
            for seg in self.levels[lvl]:
                seg_live = sum(1 for vec_id in seg.ids if vec_id not in self.tombstones)
                units.append((seg.seg_id, seg_live, lvl, 0))
        units.append((self.active_id, active_live, 0, 1))

        allocs = oracle_query_plan(units, query_budget)
        assert allocs is not None
        return (live_ids, tomb_ids, sealed_count, active_live, allocs)


def build_workloads(rng):
    workloads = []

    # Workload 1: T=2, seal_threshold=4, eager drains, includes full-segment empty replacement.
    w1_ops = []
    sim1 = OracleLsm(merge_factor=2, seal_threshold=4, max_pending_merges=4)
    for vec_id in range(1, 9):
        seed_byte = (vec_id * 17) & 0xFF
        meta_len = vec_id % 6
        sim1.insert(vec_id)
        w1_ops.append((OP_INSERT, vec_id, seed_byte, meta_len))
    # Delete every vector in the first two sealed segments before draining -> empty replacement!
    for vec_id in range(1, 9):
        sim1.remove(vec_id)
        w1_ops.append((OP_REMOVE, vec_id))
    w1_ops.append((OP_CHECKPOINT, 8, sim1.checkpoint(8)))
    sim1.drain_all()
    w1_ops.append((OP_DRAIN_ALL,))
    w1_ops.append((OP_CHECKPOINT, 8, sim1.checkpoint(8)))
    # Insert 11 more vectors across multiple levels (L0 -> L1 -> L2).
    for vec_id in range(9, 20):
        seed_byte = (vec_id * 31) & 0xFF
        meta_len = (vec_id * 3) % 8
        sim1.insert(vec_id)
        w1_ops.append((OP_INSERT, vec_id, seed_byte, meta_len))
        if vec_id in (11, 14):
            sim1.remove(vec_id - 1)
            w1_ops.append((OP_REMOVE, vec_id - 1))
        sim1.drain_all()
        w1_ops.append((OP_DRAIN_ALL,))
    w1_ops.append((OP_CHECKPOINT, 15, sim1.checkpoint(15)))
    workloads.append((2, 4, 4, w1_ops))

    # Workload 2: T=3, seal_threshold=3, deferred merges + deletes arriving while merge is queued.
    w2_ops = []
    sim2 = OracleLsm(merge_factor=3, seal_threshold=3, max_pending_merges=4)
    for vec_id in range(100, 109):  # 3 seals -> queues 1 merge job pinning empty tombstones.
        sim2.insert(vec_id)
        w2_ops.append((OP_INSERT, vec_id, (vec_id * 13) & 0xFF, vec_id % 5))
    # Delete IDs 101 and 105 AFTER the merge was scheduled (in-flight delete!).
    for vec_id in (101, 105):
        sim2.remove(vec_id)
        w2_ops.append((OP_REMOVE, vec_id))
    w2_ops.append((OP_CHECKPOINT, 10, sim2.checkpoint(10)))
    # Drain queued merge: 101 & 105 must remain tombstoned and transfer to output segment!
    sim2.drain_one()
    w2_ops.append((OP_DRAIN_ONE,))
    w2_ops.append((OP_CHECKPOINT, 10, sim2.checkpoint(10)))
    # Insert 20 more vectors, trigger another L0->L1->L2 carry, verify everything.
    for vec_id in range(109, 129):
        sim2.insert(vec_id)
        w2_ops.append((OP_INSERT, vec_id, (vec_id * 7) & 0xFF, vec_id % 4))
        if vec_id % 5 == 0:
            sim2.drain_one()
            w2_ops.append((OP_DRAIN_ONE,))
    sim2.drain_all()
    w2_ops.append((OP_DRAIN_ALL,))
    w2_ops.append((OP_CHECKPOINT, 20, sim2.checkpoint(20)))
    workloads.append((3, 3, 4, w2_ops))

    # Workload 3: T=2, seal_threshold=5, randomized deterministic insert/delete/drain mix.
    w3_ops = []
    sim3 = OracleLsm(merge_factor=2, seal_threshold=5, max_pending_merges=8)
    next_id = 1000
    live_pool = []
    for step in range(45):
        if live_pool and rng.random() < 0.25:
            victim = live_pool.pop(rng.randrange(len(live_pool)))
            sim3.remove(victim)
            w3_ops.append((OP_REMOVE, victim))
        else:
            vec_id = next_id
            next_id += 1
            seed_byte = rng.randrange(256)
            meta_len = rng.randrange(0, 12)
            sim3.insert(vec_id)
            live_pool.append(vec_id)
            w3_ops.append((OP_INSERT, vec_id, seed_byte, meta_len))
        if step % 4 == 3:
            sim3.drain_one()
            w3_ops.append((OP_DRAIN_ONE,))
        if step % 9 == 8:
            budget = rng.choice([2, 7, 16, 31])
            w3_ops.append((OP_CHECKPOINT, budget, sim3.checkpoint(budget)))
    sim3.drain_all()
    w3_ops.append((OP_DRAIN_ALL,))
    w3_ops.append((OP_CHECKPOINT, 25, sim3.checkpoint(25)))
    workloads.append((2, 5, 8, w3_ops))

    return workloads


def build_recovery_workloads():
    workloads = []

    # Recovery + Vacuum workload: inserts, seals, deletes, crash-reopen (WAL replay),
    # threshold vacuum (including empty-replacement vacuum), and post-reopen checkpoint.
    ops = []
    sim = OracleLsm(merge_factor=3, seal_threshold=4, max_pending_merges=4)
    for vec_id in range(1, 11):  # Seals seg1={1..4}, seg2={5..8}; active={9,10}
        sim.insert(vec_id)
        ops.append((OP_INSERT, vec_id, (vec_id * 11) & 0xFF, vec_id % 5))
    for vec_id in (1, 2, 3, 5, 9):  # 75% deleted in seg1, 25% in seg2, 50% in active
        sim.remove(vec_id)
        ops.append((OP_REMOVE, vec_id))
    ops.append((OP_CHECKPOINT, 10, sim.checkpoint(10)))

    # Simulate crash and reopen (replays unsealed active ops {9, 10} + remove(9)).
    sim.crash_reopen()
    ops.append((OP_CRASH_REOPEN,))
    ops.append((OP_CHECKPOINT, 10, sim.checkpoint(10)))

    # Vacuum seg1 (75% >= 50%) and drain; then delete remaining live vector 4 and vacuum again.
    sim.vacuum_one(50)
    ops.append((OP_VACUUM, 50))
    ops.append((OP_CHECKPOINT, 10, sim.checkpoint(10)))

    sim.remove(4)
    ops.append((OP_REMOVE, 4))
    sim.vacuum_one(50)
    ops.append((OP_VACUUM, 50))
    ops.append((OP_CHECKPOINT, 10, sim.checkpoint(10)))

    # Insert 2 more to seal active segment and trigger L0->L1 merge (T=3).
    for vec_id in (11, 12):
        sim.insert(vec_id)
        ops.append((OP_INSERT, vec_id, (vec_id * 17) & 0xFF, vec_id % 4))
    sim.drain_all()
    ops.append((OP_DRAIN_ALL,))
    sim.crash_reopen()
    ops.append((OP_CRASH_REOPEN,))
    ops.append((OP_CHECKPOINT, 12, sim.checkpoint(12)))
    workloads.append((3, 4, 4, ops))
    return workloads


def generate():
    rng = random.Random(SEED)
    query_cases = build_query_plan_cases(rng)
    cascade_traces = build_cascade_traces()
    workloads = build_workloads(rng)
    recovery_workloads = build_recovery_workloads()

    data = bytearray()
    data.extend(
        struct.pack(
            "<8sQIIII",
            MAGIC,
            SEED,
            len(query_cases),
            len(cascade_traces),
            len(workloads),
            len(recovery_workloads),
        )
    )

    # Section 1: Query plan cases.
    for budget, units, allocs in query_cases:
        expect_ok = 0 if allocs is None else 1
        data.extend(struct.pack("<II B", budget, len(units), expect_ok))
        for seg_id, live_vectors, level, active in units:
            data.extend(struct.pack("<QQIB", seg_id, live_vectors, level, active))
        if allocs is not None:
            data.extend(struct.pack("<I", len(allocs)))
            for unit_idx, postings, beam in allocs:
                data.extend(struct.pack("<QQQ", unit_idx, postings, beam))

    # Section 2: Cascade traces.
    for merge_factor, seal_size, steps in cascade_traces:
        data.extend(struct.pack("<IQI", merge_factor, seal_size, len(steps)))
        for rewritten, sealed_total, total_live, level_snapshot in steps:
            data.extend(
                struct.pack("<QQII", rewritten, sealed_total, total_live, len(level_snapshot))
            )
            for lvl, cnt in level_snapshot:
                data.extend(struct.pack("<II", lvl, cnt))

    # Section 3 & 4: End-to-end and crash-recovery/vacuum workloads.
    for wl_group in (workloads, recovery_workloads):
        for merge_factor, seal_threshold, max_pending, ops in wl_group:
            data.extend(struct.pack("<IQII", merge_factor, seal_threshold, max_pending, len(ops)))
            for op in ops:
                kind = op[0]
                data.extend(struct.pack("<B", kind))
                if kind == OP_INSERT:
                    _, vec_id, seed_byte, meta_len = op
                    data.extend(struct.pack("<QBB", vec_id, seed_byte, meta_len))
                elif kind == OP_REMOVE:
                    _, vec_id = op
                    data.extend(struct.pack("<Q", vec_id))
                elif kind in (OP_DRAIN_ONE, OP_DRAIN_ALL, OP_CRASH_REOPEN):
                    pass
                elif kind == OP_VACUUM:
                    _, threshold_pct = op
                    data.extend(struct.pack("<I", threshold_pct))
                elif kind == OP_CHECKPOINT:
                    _, query_budget, (live_ids, tomb_ids, sealed_count, active_live, allocs) = op
                    data.extend(
                        struct.pack(
                            "<IIIIII",
                            query_budget,
                            len(live_ids),
                            len(tomb_ids),
                            sealed_count,
                            active_live,
                            len(allocs),
                        )
                    )
                    for vec_id in live_ids:
                        data.extend(struct.pack("<Q", vec_id))
                    for vec_id in tomb_ids:
                        data.extend(struct.pack("<Q", vec_id))
                    for unit_idx, postings, beam in allocs:
                        data.extend(struct.pack("<QQQ", unit_idx, postings, beam))
                else:
                    raise AssertionError(f"unknown op kind {kind}")

    return bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[1] / "tests/fixtures/lsm_oracle.vdbfixture"
    expected = generate()
    if args.check:
        if not path.exists() or path.read_bytes() != expected:
            raise SystemExit("LSM oracle fixture differs; regenerate and review the change.")
        print("LSM oracle fixture reproduces byte for byte.")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(expected)
        print(f"Wrote {len(expected)} bytes to {path}")


if __name__ == "__main__":
    main()
