// Tests for the in-place split-repair module (design note section 7).
//
// Scale knobs (environment): VDB_FUZZ_CASES (default 120), VDB_FUZZ_SEED, VDB_GATE_N (default
// 10000), VDB_INTEGRITY_N (default 50000). The sanitizer job sets them lower.

#include "support/inplace_support.hpp"

#include "centroid_distance.hpp"
#include "segment_aux.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <new>
#include <numbers>
#include <set>
#include <string>

namespace {

using namespace vdb;
using namespace vdb::inplace;
using namespace vdb::inplace::test;

std::string read_env(const char* name) {
#ifdef _MSC_VER
    char* raw = nullptr;
    std::size_t length = 0;
    if (_dupenv_s(&raw, &length, name) != 0 || raw == nullptr) {
        return {};
    }
    const std::unique_ptr<char, decltype(&std::free)> value(raw, &std::free);
    return std::string(value.get());
#else
    const char* value = std::getenv(name);
    return value == nullptr ? std::string{} : std::string(value);
#endif
}

std::size_t env_size(const char* name, std::size_t fallback) {
    const auto v = read_env(name);
    if (v.empty()) {
        return fallback;
    }
    return static_cast<std::size_t>(std::strtoull(v.c_str(), nullptr, 10));
}

bool same_state(const VectorState& a, const VectorState& b) {
    if (a.owner != b.owner || a.nearest != b.nearest ||
        std::bit_cast<std::uint32_t>(a.d1) != std::bit_cast<std::uint32_t>(b.d1) ||
        a.overlap.size() != b.overlap.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.overlap.size(); ++i) {
        if (a.overlap[i].posting != b.overlap[i].posting ||
            std::bit_cast<std::uint32_t>(a.overlap[i].distance) !=
                std::bit_cast<std::uint32_t>(b.overlap[i].distance)) {
            return false;
        }
    }
    return true;
}

struct Totals {
    std::size_t splits = 0;
    double s = 0, d = 0, v = 0, c = 0, tested = 0, admitted = 0, nearest_changed = 0;
    double dist_filter = 0, dist_rescore = 0, dist_checks = 0;
    void add(const SplitReport& r) {
        for (const RepairStats& st : r.repairs) {
            ++splits;
            s += static_cast<double>(st.s_rows);
            d += static_cast<double>(st.d_rows);
            v += static_cast<double>(st.v_rows);
            c += static_cast<double>(st.c_rows);
            tested += static_cast<double>(st.postings_tested);
            admitted += static_cast<double>(st.candidate_postings);
            nearest_changed += static_cast<double>(st.nearest_changed);
            dist_filter += static_cast<double>(st.distances_filter);
            dist_rescore += static_cast<double>(st.distances_rescore);
            dist_checks += static_cast<double>(st.distances_checks);
        }
    }
    void print(const char* label) const {
        if (splits == 0) {
            return;
        }
        const double n = static_cast<double>(splits);
        std::printf("[%s] splits=%zu  mean |S|=%.0f |D|=%.1f |V|=%.1f |C|=%.0f  filter pass "
                    "%.1f%%  nearest changed/split=%.1f  distances/split: filter %.0f rescore "
                    "%.0f checks %.0f\n",
                    label, splits, s / n, d / n, v / n, c / n,
                    tested > 0 ? 100.0 * admitted / tested : 0.0, nearest_changed / n,
                    dist_filter / n, dist_rescore / n, dist_checks / n);
    }
};

// Forces a split of p and verifies: full equivalence (or consistency in beam mode) and filter
// conservatism (no row outside S u D u V u owned(candidates) changed).
std::string forced_split_checked(ActiveState& st, PostingId p, SplitOptions opt, bool exhaustive,
                                 Totals* totals = nullptr) {
    const std::vector<VectorState> before = st.rows;
    opt.repair.trace = true;
    SplitReport rep;
    Counters c;
    if (Status s = split_and_repair(st, p, opt, rep, c); !s.ok()) {
        return "split failed: " + s.message();
    }
    if (totals != nullptr) {
        totals->add(rep);
    }
    std::string msg = exhaustive ? compare_full(st) : check_consistency(st);
    if (!msg.empty()) {
        return "after forced split of " + std::to_string(p) + ": " + msg;
    }
    std::vector<std::uint8_t> allowed(st.row_count(), 0);
    for (const RepairStats& r : rep.repairs) {
        for (RowId x : r.s_set)
            allowed[x] = 1;
        for (RowId x : r.d_set)
            allowed[x] = 1;
        for (RowId x : r.v_set)
            allowed[x] = 1;
        for (PostingId q : r.candidates) {
            for (RowId x : st.postings[q].owned)
                allowed[x] = 1;
        }
    }
    for (RowId r = 0; r < st.row_count(); ++r) {
        if (allowed[r] == 0 && !same_state(before[r], st.rows[r])) {
            return "filter conservatism: row " + std::to_string(r) +
                   " changed although its owner was pruned";
        }
    }
    if (rep.repairs.empty()) { // inseparable: nothing may change
        for (RowId r = 0; r < st.row_count(); ++r) {
            if (!same_state(before[r], st.rows[r])) {
                return "an inseparable split changed row " + std::to_string(r);
            }
        }
    }
    return {};
}

Params make_params(std::uint32_t dim) {
    Params p;
    p.dimension = dim;
    p.seed = 7;
    return p;
}

// ------------------------------------------------------------------------------------------------
// 1. The gate: repair equivalence, exhaustive routing, 10K vectors, natural splits + 50 forced.
// ------------------------------------------------------------------------------------------------
TEST(RepairGate, EquivalentToFullRecomputeAfterEverySplit) {
    const std::size_t n = env_size("VDB_GATE_N", 10000);
    const std::uint32_t dim = 128;
    const auto data = make_data(DataKind::sift_like, {n, dim}, 2026);
    Params p = make_params(dim);
    // Scaled so that roughly a tenth of inserts are displaced, like the measured 11%: the D set
    // (displaced vectors whose nearest splits) must be exercised by the gate.
    const auto lam = read_env("VDB_GATE_LAMBDA");
    p.capacity_weight =
        (lam.empty() ? 0.3F : std::strtof(lam.c_str(), nullptr)) * typical_sq_distance(data, dim);
    ActiveState st(p);
    InsertOptions opt;
    Counters counters;
    Totals natural;
    std::size_t checks = 0;
    for (std::size_t i = 0; i < n; ++i) {
        SplitReport rep;
        ASSERT_TRUE(stub_insert(st, {data.data() + i * dim, dim}, i, opt, rep, counters).ok());
        if (!rep.repairs.empty()) {
            natural.add(rep);
            const std::string msg = compare_full(st);
            ASSERT_EQ(msg, "") << "after insert " << i;
            ++checks;
        }
    }
    natural.print("gate natural");
    std::printf(
        "[gate] n=%zu postings=%zu displaced=%.1f%% full checks=%zu\n", n, st.posting_count(),
        100.0 * static_cast<double>(counters.displaced_vectors) / static_cast<double>(n), checks);
    ASSERT_EQ(check_consistency(st), "");
    ASSERT_TRUE(hierarchy_check(st).ok());

    Rng rng(99);
    Totals forced;
    std::size_t done = 0;
    for (int attempt = 0; attempt < 500 && done < 50; ++attempt) {
        const auto q = static_cast<PostingId>(rng.below(st.posting_count()));
        if (st.postings[q].owned.size() < 4) {
            continue;
        }
        const std::size_t before = st.posting_count();
        const std::string msg = forced_split_checked(st, q, opt.split, true, &forced);
        ASSERT_EQ(msg, "") << "forced split #" << done;
        done += st.posting_count() > before ? 1 : 0;
    }
    forced.print("gate forced");
    EXPECT_GE(done, 50U);
    EXPECT_TRUE(hierarchy_check(st).ok());
}

// ------------------------------------------------------------------------------------------------
// 2. Stored-distance integrity after many inserts (proves the frozen-centroid decision).
// ------------------------------------------------------------------------------------------------
TEST(StoredDistanceIntegrity, AfterManyInserts) {
    const std::size_t n = env_size("VDB_INTEGRITY_N", 50000);
    const std::uint32_t dim = 32;
    const auto data = make_data(DataKind::blobs, {n, dim}, 77);
    Params p = make_params(dim);
    p.capacity_weight = 0.05F * typical_sq_distance(data, dim);
    ActiveState st(p);
    InsertOptions opt;
    Counters counters;
    Totals t;
    for (std::size_t i = 0; i < n; ++i) {
        SplitReport rep;
        ASSERT_TRUE(stub_insert(st, {data.data() + i * dim, dim}, i, opt, rep, counters).ok());
        t.add(rep);
    }
    t.print("integrity");
    EXPECT_EQ(check_consistency(st), ""); // every stored distance == recomputed, radii exact
    EXPECT_EQ(compare_full(st), "");
    EXPECT_TRUE(hierarchy_check(st).ok());
}

// ------------------------------------------------------------------------------------------------
// 3. Constructed cases (2-D, centre 128, radius 100).
// ------------------------------------------------------------------------------------------------
struct PolarPoint {
    double degrees;
    double radius;
};

std::vector<std::uint8_t> polar(PolarPoint point) {
    const auto [deg, radius] = point;
    const double t = deg * std::numbers::pi / 180.0;
    return {static_cast<std::uint8_t>(std::lround(128.0 + radius * std::cos(t))),
            static_cast<std::uint8_t>(std::lround(128.0 + radius * std::sin(t)))};
}
std::vector<float> fpolar(PolarPoint point) {
    const auto v = polar(point);
    return {static_cast<float>(v[0]), static_cast<float>(v[1])};
}
float d2(const ActiveState& st, RowId r, PostingId p) {
    return l2sq_u8_f32(st.row(r), st.postings[p].centroid.data(), st.stride());
}

TEST(Membership, IncludesEveryEligibleNonOwnerAfterSplit) {
    auto params = make_params(1);
    params.overlap_tolerance = 0.2F;
    ActiveState st(params);
    // Row 0 at 100 belongs to the split. Its new owner is at 90, nearest
    // distance 10. Include both ties at the boundary 12 and exclude 13.
    bulk_load(st, {{100}, {80}, {220}, {220}, {110}, {111}, {112}, {88}, {113}},
              {{155}, {110}, {111}, {112}, {88}, {113}}, {0, 0, 0, 0, 1, 2, 3, 4, 5});
    SplitOptions opt;
    SplitReport report;
    Counters counters;
    ASSERT_TRUE(split_and_repair(st, 0, opt, report, counters).ok());
    ASSERT_EQ(compare_full(st), "");
    const auto& row = st.rows[0];
    ASSERT_EQ(row.d1, 100.0F);
    ASSERT_EQ(row.overlap.size(), 4U);
    for (std::size_t i = 0; i < row.overlap.size(); ++i) {
        EXPECT_EQ(row.overlap[i].posting, i + 1);
        EXPECT_NE(row.overlap[i].posting, row.owner);
    }
}

// R1 regression ported to L2: a probe at 65 deg owned by a posting at 100 deg; the split of a
// far posting creates a child near 45 deg that becomes the probe's nearest. The probe is in
// neither S, D nor V, so only the posting filter can find it.
TEST(Constructed, R1RegressionProbeFoundOnlyThroughFilter) {
    ActiveState st(make_params(2));
    std::vector<std::vector<std::uint8_t>> vecs;
    std::vector<PostingId> owners;
    std::vector<std::vector<float>> cents;
    // posting 0: will split. Two tight groups at 45 and 300 degrees.
    cents.push_back({0, 0}); // replaced by the exact mean below
    for (int i = 0; i < 6; ++i) {
        vecs.push_back(polar({43.0 + i * 0.8, 100}));
        owners.push_back(0);
        vecs.push_back(polar({298.0 + i * 0.8, 100}));
        owners.push_back(0);
    }
    // posting 1: owner of the probe, at 100 degrees, plus members.
    cents.push_back(fpolar({100, 100}));
    for (int i = 0; i < 4; ++i) {
        vecs.push_back(polar({98.0 + i, 100}));
        owners.push_back(1);
    }
    const RowId probe = static_cast<RowId>(vecs.size());
    vecs.push_back(polar({65, 100}));
    owners.push_back(1);
    // posting 2: Q at 95 degrees, in the probe's overlap before the split.
    cents.push_back(fpolar({95, 100}));
    vecs.push_back(polar({95, 100}));
    owners.push_back(2);
    // ten distractors on the far side
    for (int i = 0; i < 10; ++i) {
        cents.push_back(fpolar({150.0 + i * 13.0, 100}));
        vecs.push_back(polar({150.0 + i * 13.0, 98}));
        owners.push_back(static_cast<PostingId>(3 + i));
    }
    // posting 0's centroid: mean of its members
    {
        double sx = 0, sy = 0;
        int k = 0;
        for (std::size_t r = 0; r < vecs.size(); ++r) {
            if (owners[r] == 0) {
                sx += vecs[r][0];
                sy += vecs[r][1];
                ++k;
            }
        }
        cents[0] = {static_cast<float>(sx / k), static_cast<float>(sy / k)};
    }
    bulk_load(st, vecs, cents, owners);
    ASSERT_EQ(compare_full(st), "");
    const VectorState pre = st.rows[probe];
    ASSERT_EQ(pre.owner, 1U);
    ASSERT_NE(pre.nearest, 0U);
    for (const auto& e : pre.overlap) {
        ASSERT_NE(e.posting, 0U) << "probe must not be in V for this case";
    }

    SplitOptions opt;
    opt.repair.trace = true;
    SplitReport rep;
    Counters c;
    ASSERT_TRUE(split_and_repair(st, 0, opt, rep, c).ok());
    ASSERT_EQ(rep.repairs.size(), 1U);
    ASSERT_EQ(compare_full(st), "");
    const auto& stats = rep.repairs[0];
    const bool owner_admitted =
        std::find(stats.candidates.begin(), stats.candidates.end(), 1U) != stats.candidates.end();
    EXPECT_TRUE(owner_admitted);
    const PostingId b = static_cast<PostingId>(st.posting_count() - 1);
    const PostingId near_child = d2(st, probe, 0) < d2(st, probe, b) ? 0 : b;
    EXPECT_EQ(st.rows[probe].nearest, near_child);
    EXPECT_LT(st.rows[probe].d1, pre.d1);
    // Q at 95 deg was nearest/overlap before; the tighter threshold must drop it.
    bool q_listed = false;
    for (const auto& e : st.rows[probe].overlap) {
        q_listed = q_listed || e.posting == 2U;
    }
    EXPECT_FALSE(q_listed);
    EXPECT_EQ(st.postings[0].generation, 1U);
    EXPECT_EQ(st.postings[b].generation, 0U);
}

// D case: a displaced vector whose nearest is the split posting. Its d1 grows, the threshold
// loosens, and a posting that was never in its stored list enters.
TEST(Constructed, DisplacedVectorWhoseNearestSplits) {
    ActiveState st(make_params(2));
    std::vector<std::vector<std::uint8_t>> vecs;
    std::vector<PostingId> owners;
    std::vector<std::vector<float>> cents{{128, 128}, fpolar({90, 100}), fpolar({60, 100})};
    for (int i = 0; i < 5; ++i) { // posting 0: two groups at 0 and 180 degrees, mean ~ centre
        vecs.push_back(polar({-2.0 + i, 100}));
        owners.push_back(0);
        vecs.push_back(polar({178.0 + i, 100}));
        owners.push_back(0);
    }
    vecs.push_back(polar({90, 99}));
    owners.push_back(1);
    vecs.push_back(polar({60, 99}));
    owners.push_back(2);
    const RowId y = static_cast<RowId>(vecs.size());
    vecs.push_back({128, 150}); // displaced: owned by posting 1, nearest is posting 0
    owners.push_back(1);
    bulk_load(st, vecs, cents, owners);
    ASSERT_EQ(compare_full(st), "");
    ASSERT_EQ(st.rows[y].nearest, 0U);
    for (const auto& e : st.rows[y].overlap) {
        ASSERT_NE(e.posting, 2U) << "posting 2 must start outside y's overlap";
    }
    SplitOptions opt;
    opt.repair.trace = true;
    SplitReport rep;
    Counters c;
    ASSERT_TRUE(split_and_repair(st, 0, opt, rep, c).ok());
    ASSERT_EQ(compare_full(st), "");
    const auto& dset = rep.repairs.at(0).d_set;
    EXPECT_NE(std::find(dset.begin(), dset.end(), y), dset.end());
    EXPECT_GT(st.rows[y].d1, 0.0F);
    bool listed = false;
    for (const auto& e : st.rows[y].overlap) {
        listed = listed || e.posting == 2U;
    }
    EXPECT_TRUE(listed) << "full rescore must add posting 2 when d1 grows";
}

// V case: a vector that lists s only in its overlap (not owner, not nearest).
TEST(Constructed, VectorReachedOnlyThroughOverlapList) {
    ActiveState st(make_params(2));
    std::vector<std::vector<std::uint8_t>> vecs;
    std::vector<PostingId> owners;
    std::vector<std::vector<float>> cents{{140, 128}, {100, 128}};
    for (int i = 0; i < 4; ++i) { // posting 0 groups at x=140+-40 so the mean stays at 140
        vecs.push_back({180, static_cast<std::uint8_t>(126 + i)});
        owners.push_back(0);
        vecs.push_back({100, static_cast<std::uint8_t>(126 + i)});
        owners.push_back(0);
    }
    const RowId z = static_cast<RowId>(vecs.size());
    vecs.push_back({119, 128}); // nearest posting 1 (d^2=361); s at d^2=441 <= 1.44*361
    owners.push_back(1);
    vecs.push_back({100, 120});
    owners.push_back(1);
    // Posting 0's members at x=100 make it far from neither; adjust centroid of 1 to (100,128).
    bulk_load(st, vecs, cents, owners);
    ASSERT_EQ(compare_full(st), "");
    ASSERT_EQ(st.rows[z].owner, 1U);
    ASSERT_EQ(st.rows[z].nearest, 1U);
    bool lists_s = false;
    for (const auto& e : st.rows[z].overlap) {
        lists_s = lists_s || e.posting == 0U;
    }
    ASSERT_TRUE(lists_s);
    SplitOptions opt;
    opt.repair.trace = true;
    SplitReport rep;
    Counters c;
    ASSERT_TRUE(split_and_repair(st, 0, opt, rep, c).ok());
    ASSERT_EQ(compare_full(st), "");
    const auto& vset = rep.repairs.at(0).v_set;
    EXPECT_NE(std::find(vset.begin(), vset.end(), z), vset.end());
}

// ------------------------------------------------------------------------------------------------
// 4. Split unit tests.
// ------------------------------------------------------------------------------------------------
TEST(Split, TwoMeansExactMeansAndRadii) {
    ActiveState st(make_params(5));
    const auto data = make_data(DataKind::blobs, {400, 5}, 3);
    std::vector<RowId> rows;
    rows.reserve(400);
    for (std::size_t i = 0; i < 400; ++i) {
        rows.push_back(st.append_vector({data.data() + i * 5, 5}, i));
    }
    Counters c;
    const TwoMeans a = two_means(st, rows, 42, c);
    const TwoMeans b = two_means(st, rows, 42, c);
    ASSERT_TRUE(a.separated);
    EXPECT_EQ(a.a_rows, b.a_rows); // same seed, same answer
    EXPECT_EQ(a.a_rows.size() + a.b_rows.size(), rows.size());
    EXPECT_TRUE(std::is_sorted(a.a_rows.begin(), a.a_rows.end()));
    EXPECT_EQ(a.a_centroid, exact_mean(st, a.a_rows));
    EXPECT_EQ(a.b_centroid, exact_mean(st, a.b_rows));
    float ra = 0;
    for (RowId r : a.a_rows) {
        ra = std::max(ra, l2sq_u8_f32(st.row(r), a.a_centroid.data(), st.stride()));
    }
    EXPECT_EQ(std::bit_cast<std::uint32_t>(ra), std::bit_cast<std::uint32_t>(a.a_radius_sq));
}

TEST(Split, IdenticalVectorsLeaveSoftCappedPosting) {
    Params p = make_params(4);
    p.split_threshold = 10;
    p.target_size = 7;
    ActiveState st(p);
    InsertOptions opt;
    Counters c;
    const std::uint8_t v[4] = {9, 9, 9, 9};
    SplitReport rep;
    for (std::size_t i = 0; i < 40; ++i) {
        ASSERT_TRUE(stub_insert(st, v, i, opt, rep, c).ok());
    }
    EXPECT_EQ(st.posting_count(), 1U);
    EXPECT_GT(rep.soft_cap_leaves, 0U);
    EXPECT_LT(rep.soft_cap_leaves, 10U) << "back-off must stop a retry on every insert";
    EXPECT_EQ(compare_full(st), "");
}

// ------------------------------------------------------------------------------------------------
// 5. Determinism across thread counts and grains.
// ------------------------------------------------------------------------------------------------
struct Grains {
    std::size_t rows;
    std::size_t postings;
};

std::uint64_t run_stream(ThreadPool* pool, Grains grains) {
    const std::uint32_t dim = 48;
    const std::size_t n = 4000;
    const auto data = make_data(DataKind::sift_like, {n, dim}, 5150);
    Params p = make_params(dim);
    p.split_threshold = 60;
    p.target_size = 40;
    p.capacity_weight = 0.05F * typical_sq_distance(data, dim);
    ActiveState st(p);
    InsertOptions opt;
    opt.split.repair.pool = pool;
    opt.split.repair.row_grain = grains.rows;
    opt.split.repair.posting_grain = grains.postings;
    Counters c;
    SplitReport rep;
    for (std::size_t i = 0; i < n; ++i) {
        if (!stub_insert(st, {data.data() + i * dim, dim}, i, opt, rep, c).ok()) {
            return 0;
        }
    }
    Rng rng(4);
    for (int k = 0; k < 20; ++k) {
        if (!split_and_repair(st, static_cast<PostingId>(rng.below(st.posting_count())), opt.split,
                              rep, c)
                 .ok()) {
            return 0;
        }
    }
    if (!compare_full(st).empty()) {
        return 1;
    }
    return state_hash(st);
}

TEST(Determinism, IdenticalAtEveryThreadCountAndGrain) {
    const std::uint64_t serial = run_stream(nullptr, {64, 256});
    ASSERT_GT(serial, 1U);
    std::printf("STATE_HASH %016llx\n", static_cast<unsigned long long>(serial));
    for (std::size_t threads : {1U, 2U, 4U, 16U}) {
        TestPool pool(threads);
        for (std::size_t rg : {1U, 7U, 64U}) {
            for (std::size_t pg : {1U, 256U}) {
                EXPECT_EQ(run_stream(&pool, {rg, pg}), serial)
                    << "threads=" << threads << " row_grain=" << rg << " posting_grain=" << pg;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// 6. Production mode: beam routing. Consistency must hold; miss rate is measured and reported.
// ------------------------------------------------------------------------------------------------
TEST(BeamMode, KeepsKnownOverlapsOutsideBeam) {
    ActiveState st(make_params(1));
    // A displaced row needs both unchanged overlaps when the old nearest moves away.
    bulk_load(st, {{50}, {130}, {100}, {0}, {111}, {112}}, {{90}, {0}, {111}, {112}},
              {0, 0, 1, 1, 2, 3});
    SplitOptions options;
    options.repair.routing = {RoutingMode::beam, 1};
    SplitReport report;
    Counters counters;
    ASSERT_TRUE(split_and_repair(st, 0, options, report, counters).ok());
    ASSERT_EQ(st.rows[2].nearest, 2U);
    ASSERT_EQ(st.rows[2].overlap.size(), 2U);
    ASSERT_EQ(st.rows[2].overlap[1].posting, 3U);
    ASSERT_EQ(check_consistency(st), "");
}

TEST(BeamMode, ReplacesStaleZeroDistanceAndKeepsBothChildren) {
    ActiveState st(make_params(1));
    bulk_load(st, {{80}, {120}, {100}, {0}}, {{100}, {0}}, {0, 0, 1, 1});
    SplitOptions options;
    options.repair.routing = {RoutingMode::beam, 1};
    SplitReport report;
    Counters counters;
    ASSERT_TRUE(split_and_repair(st, 0, options, report, counters).ok());
    ASSERT_EQ(st.rows[2].d1, 400.0F);
    ASSERT_EQ(st.rows[2].nearest, 0U);
    ASSERT_EQ(st.rows[2].overlap.size(), 2U);
    ASSERT_EQ(compare_full(st), "");
}

TEST(PostingLayout, BorrowsParallelArraysAfterRepair) {
    ActiveState st(make_params(1));
    bulk_load(st, {{80}, {120}, {100}, {0}}, {{100}, {0}}, {0, 0, 1, 1});
    SplitReport report;
    Counters counters;
    ASSERT_TRUE(split_and_repair(st, 0, {}, report, counters).ok());
    const auto& post = st.postings[0];
    const auto view = post.view(0);
    ASSERT_EQ(view.overlap_rows.size(), 1U);
    ASSERT_EQ(view.overlap_distances.size(), 1U);
    EXPECT_EQ(view.overlap_rows.data(), post.overlap_rows.data());
    EXPECT_EQ(view.overlap_distances.data(), post.overlap_distances.data());
    EXPECT_EQ(view.overlap_rows.front(), 2U);
    EXPECT_EQ(view.overlap_distances.front(), 400.0F);
    EXPECT_EQ(view.owned.data(), post.owned.data());
    EXPECT_EQ(view.centroid.data(), post.centroid.data());
}

TEST(Hierarchy, RejectsEmptyOwnedNode) {
    ActiveState st(make_params(1));
    bulk_load(st, {{0}, {1}}, {{0}, {1}}, {0, 1});
    auto& h = st.hierarchy;
    const auto extra = static_cast<NodeId>(h.nodes.size());
    h.nodes.push_back(h.nodes[h.root]);
    auto& duplicate = h.nodes.back();
    duplicate.children = {h.leaf_of[0]};
    h.nodes[h.leaf_of[0]].parents.push_back(extra);
    const auto root = static_cast<NodeId>(h.nodes.size());
    HierarchyNode parent;
    parent.level = 2;
    parent.centroid = duplicate.centroid;
    parent.children = {h.root, extra};
    for (auto id : parent.children) {
        h.nodes[id].primary = root;
        h.nodes[id].parents = {root};
    }
    h.nodes.push_back(parent);
    h.root = root;
    hierarchy_export(st);
    EXPECT_FALSE(hierarchy_check(st).ok());
    const auto view = h.view();
    EXPECT_FALSE(segment_io::encode_hierarchy(view, view.levels.front().centroids).ok());
}

TEST(BeamMode, ConsistentAndMissRateMeasured) {
    const std::uint32_t dim = 32;
    const std::size_t n = env_size("VDB_GATE_N", 10000) * 2;
    const auto data = make_data(DataKind::uniform, {n, dim}, 31337); // hardest case for a beam
    Params p = make_params(dim);
    p.split_threshold = 90;
    p.target_size = 60;
    p.capacity_weight = 0.05F * typical_sq_distance(data, dim);
    ActiveState st(p);
    InsertOptions opt;
    opt.routing = {RoutingMode::beam, 8};
    opt.split.repair.routing = opt.routing;
    Counters c;
    std::size_t splits_seen = 0;
    for (std::size_t i = 0; i < n; ++i) {
        SplitReport rep;
        ASSERT_TRUE(stub_insert(st, {data.data() + i * dim, dim}, i, opt, rep, c).ok());
        if (!rep.repairs.empty() && (++splits_seen % 10 == 0)) {
            ASSERT_EQ(check_consistency(st), "") << "after insert " << i;
            ASSERT_TRUE(hierarchy_check(st).ok());
        }
    }
    ASSERT_EQ(check_consistency(st), "");
    const Status h = hierarchy_check(st);
    ASSERT_TRUE(h.ok()) << h.message();

    // Miss rate of nearest and second-nearest against an exhaustive scan.
    Rng rng(8);
    std::size_t miss1 = 0;
    std::size_t miss2 = 0;
    const std::size_t samples = 1000;
    std::vector<Scored> ex;
    std::vector<Scored> bm;
    for (std::size_t s = 0; s < samples; ++s) {
        const RowId r = static_cast<RowId>(rng.below(st.row_count()));
        route(st, st.row(r), {RoutingMode::exhaustive, 0}, ex, c);
        route(st, st.row(r), opt.routing, bm, c);
        miss1 += (bm.empty() || bm[0].posting != ex[0].posting) ? 1 : 0;
        miss2 += (bm.size() < 2 || ex.size() < 2 || bm[1].posting != ex[1].posting) ? 1 : 0;
    }
    std::printf("[beam] postings=%zu nodes=%zu beam=%zu  nearest miss %.2f%%  second-nearest "
                "miss %.2f%%  (plan: widen beam for the overlap decision above 1%%)\n",
                st.posting_count(), st.hierarchy.nodes.size(), opt.routing.beam,
                100.0 * static_cast<double>(miss1) / samples,
                100.0 * static_cast<double>(miss2) / samples);
}

TEST(Hierarchy, FullBeamReachesEveryPostingWithExactDistances) {
    const std::uint32_t dim = 16;
    const std::size_t n = 12000;
    const auto data = make_data(DataKind::blobs, {n, dim}, 11);
    Params p = make_params(dim);
    p.split_threshold = 30;
    p.target_size = 20;
    p.branching = 4; // small fan-out forces internal splits and several levels
    ActiveState st(p);
    InsertOptions opt;
    Counters c;
    SplitReport rep;
    for (std::size_t i = 0; i < n; ++i) {
        const auto before = st.posting_count();
        ASSERT_TRUE(stub_insert(st, {data.data() + i * dim, dim}, i, opt, rep, c).ok());
        if (before != st.posting_count()) {
            ASSERT_TRUE(hierarchy_check(st).ok());
            const auto view = st.hierarchy.view();
            auto encoded = segment_io::encode_hierarchy(view, view.levels.front().centroids);
            ASSERT_TRUE(encoded.ok()) << "insert " << i << " " << encoded.status().message();
        }
    }
    const Status h = hierarchy_check(st);
    ASSERT_TRUE(h.ok()) << h.message();
    std::uint32_t levels = st.hierarchy.nodes[st.hierarchy.root].level;
    EXPECT_GE(levels, 3U) << "expected several levels with branching 4";
    std::vector<Scored> ex;
    std::vector<Scored> bm;
    for (RowId r = 0; r < 200; ++r) {
        route(st, st.row(r), {RoutingMode::exhaustive, 0}, ex, c);
        beam_descend(st.hierarchy.view(), st.row(r), st.hierarchy.nodes.size(), bm, c);
#ifdef VDB_INPLACE_CHECK_ROUTING
        const auto view = st.hierarchy.view();
        const auto beam = st.hierarchy.nodes.size();
        const auto bytes = routing::scratch_bytes(view, beam);
        ASSERT_TRUE(bytes.ok());
        std::vector<std::byte> storage(bytes.value() + block_alignment);
        void* ptr = storage.data();
        auto space = storage.size();
        ASSERT_NE(std::align(block_alignment, bytes.value(), ptr, space), nullptr);
        std::vector<routing::Candidate> actual(beam);
        auto found = routing::descend(view, {st.row(r), st.stride()}, beam, actual,
                                      {static_cast<std::byte*>(ptr), bytes.value()}, c);
        ASSERT_TRUE(found.ok());
        ASSERT_EQ(found.value(), ex.size());
        for (std::size_t i = 0; i < ex.size(); ++i) {
            ASSERT_EQ(actual[i].posting, ex[i].posting);
            ASSERT_EQ(std::bit_cast<std::uint32_t>(actual[i].distance),
                      std::bit_cast<std::uint32_t>(ex[i].distance));
        }
#endif
        ASSERT_EQ(bm.size(), ex.size());
        for (std::size_t i = 0; i < ex.size(); ++i) {
            ASSERT_EQ(bm[i].posting, ex[i].posting);
            ASSERT_EQ(std::bit_cast<std::uint32_t>(bm[i].distance),
                      std::bit_cast<std::uint32_t>(ex[i].distance));
        }
    }
}

// ------------------------------------------------------------------------------------------------
// 7. Randomised configurations: every natural split and 10 forced splits checked bit for bit.
// ------------------------------------------------------------------------------------------------
TEST(Fuzz, RandomConfigurationsMatchFullRecompute) {
    const std::size_t cases = env_size("VDB_FUZZ_CASES", 120);
    const DataKind kinds[] = {DataKind::blobs, DataKind::uniform, DataKind::low_entropy,
                              DataKind::duplicates, DataKind::sift_like};
    const std::uint32_t dims[] = {1, 2, 3, 5, 8, 16, 32, 64};
    const float deltas[] = {0.0F, 0.1F, 0.2F, 0.5F, 1.0F, 2.0F};
    const float lambdas[] = {0.0F, 0.02F, 0.2F, 1.0F};
    TestPool pool(3);
    Rng meta(env_size("VDB_FUZZ_SEED", 20261209));
    Totals all;
    std::size_t total_splits = 0;
    for (std::size_t cs = 0; cs < cases; ++cs) {
        const DataKind kind = kinds[meta.below(5)];
        const std::uint32_t dim = dims[meta.below(8)];
        const std::uint32_t threshold = 4 + static_cast<std::uint32_t>(meta.below(57));
        const std::size_t n =
            std::min<std::size_t>(200 + meta.below(2300), std::size_t{60} * threshold);
        Params p;
        p.dimension = dim;
        p.split_threshold = threshold;
        p.target_size = std::max<std::uint32_t>(1, threshold * 2 / 3);
        p.overlap_tolerance = deltas[meta.below(6)];
        p.seed = meta.next();
        const std::uint64_t data_seed = meta.next();
        const auto data = make_data(kind, {n, dim}, data_seed);
        p.capacity_weight = lambdas[meta.below(4)] * typical_sq_distance(data, dim);
        const bool use_pool = meta.below(2) == 1;
        SCOPED_TRACE("case " + std::to_string(cs) + " kind=" + name(kind) +
                     " dim=" + std::to_string(dim) + " n=" + std::to_string(n) + " threshold=" +
                     std::to_string(threshold) + " delta=" + std::to_string(p.overlap_tolerance) +
                     " lambda=" + std::to_string(p.capacity_weight) +
                     " pool=" + std::to_string(use_pool ? 1 : 0));
        ActiveState st(p);
        InsertOptions opt;
        opt.split.repair.pool = use_pool ? &pool : nullptr;
        opt.split.repair.row_grain = 1 + meta.below(40);
        Counters c;
        for (std::size_t i = 0; i < n; ++i) {
            SplitReport rep;
            ASSERT_TRUE(stub_insert(st, {data.data() + i * dim, dim}, i, opt, rep, c).ok());
            if (!rep.repairs.empty()) {
                total_splits += rep.repairs.size();
                all.add(rep);
                const std::string msg = compare_full(st);
                ASSERT_EQ(msg, "") << "after insert " << i;
            }
        }
        for (int k = 0; k < 10; ++k) {
            const auto q = static_cast<PostingId>(meta.below(st.posting_count()));
            const std::string msg = forced_split_checked(st, q, opt.split, true, &all);
            ASSERT_EQ(msg, "") << "forced split " << k;
        }
        ASSERT_TRUE(hierarchy_check(st).ok());
    }
    all.print("fuzz");
    std::printf("[fuzz] cases=%zu natural splits=%zu\n", cases, total_splits);
}

// ------------------------------------------------------------------------------------------------
// 8. Bad input and corrupted state never pass silently.
// ------------------------------------------------------------------------------------------------
TEST(Errors, RejectsMalformedSplitEvents) {
    ActiveState st(make_params(2));
    bulk_load(st, {{1, 1}, {9, 9}}, {{1, 1}, {9, 9}}, {0, 1});
    SplitEvent ev;
    ev.removed = 0;
    ev.child_a = 0;
    ev.child_b = 7;
    RepairStats s;
    Counters c;
    EXPECT_EQ(repair_after_split(st, ev, {}, s, c).code(), StatusCode::invalid_argument);
    ev.child_b = 1; // children do not partition old_owned
    ev.old_owned = {0};
    EXPECT_EQ(repair_after_split(st, ev, {}, s, c).code(), StatusCode::failed_precondition);
    EXPECT_EQ(validate(Params{}).code(), StatusCode::invalid_argument);
}

TEST(Errors, CorruptedMirrorIsDetected) {
    const std::uint32_t dim = 8;
    const std::size_t n = 3000;
    const auto data = make_data(DataKind::blobs, {n, dim}, 404);
    std::size_t detected = 0;
    std::size_t trials = 0;
    for (std::uint64_t trial = 0; trial < 20; ++trial) {
        Params p = make_params(dim);
        p.split_threshold = 80;
        p.target_size = 50;
        ActiveState st(p);
        InsertOptions opt;
        Counters c;
        SplitReport rep;
        for (std::size_t i = 0; i < n; ++i) {
            ASSERT_TRUE(stub_insert(st, {data.data() + i * dim, dim}, i, opt, rep, c).ok());
        }
        Rng rng(trial);
        PostingId victim = invalid_posting;
        for (int t = 0; t < 100 && victim == invalid_posting; ++t) {
            const auto q = static_cast<PostingId>(rng.below(st.posting_count()));
            if (!st.postings[q].overlap_rows.empty() && st.postings[q].owned.size() > 4) {
                victim = q;
            }
        }
        if (victim == invalid_posting) {
            continue;
        }
        ++trials;
        // Drop one mirror entry. Skip rows whose nearest is the victim: they are rescored in
        // full and the victim's list is discarded, so that corruption heals by design.
        auto& list = st.postings[victim].overlap_rows;
        std::vector<std::size_t> eligible;
        for (std::size_t i = 0; i < list.size(); ++i) {
            if (st.rows[list[i]].nearest != victim) {
                eligible.push_back(i);
            }
        }
        if (eligible.empty()) {
            --trials;
            continue;
        }
        const auto index = static_cast<std::ptrdiff_t>(eligible[rng.below(eligible.size())]);
        list.erase(list.begin() + index);
        auto& distances = st.postings[victim].overlap_distances;
        distances.erase(distances.begin() + index);
        const Status s = split_and_repair(st, victim, opt.split, rep, c);
        if (!s.ok() || !compare_full(st).empty()) {
            ++detected;
        }
    }
    ASSERT_GT(trials, 0U);
    EXPECT_EQ(detected, trials) << "a corrupted posting-side list went unnoticed";
}

} // namespace
