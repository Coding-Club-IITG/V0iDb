#include "repair.hpp"

#include "centroid_distance.hpp"
#include "split_stage.hpp"

#include <algorithm>
#include <bit>
#include <iterator>
#include <string>
#include <tuple>
#include <utility>

namespace vdb::inplace {
namespace {

enum Role : std::uint8_t { kNone = 0, kS = 1, kD = 2, kV = 3 };

struct RowUpdate {
    RowId row = 0;
    VectorState next;
};

enum class UnitKind : std::uint8_t { rescore, check_rows, check_posting };

// One parallel task. rescore/check_rows cover [begin, end) of their row list;
// check_posting covers the owned rows of `posting`.
struct Unit {
    UnitKind kind = UnitKind::rescore;
    std::size_t begin = 0;
    std::size_t end = 0;
    PostingId posting = invalid_posting;
};

struct UnitResult {
    std::vector<RowUpdate> updates;
    Counters counters;
    std::size_t c_rows = 0;
};

struct OverlapDelta {
    PostingId posting;
    RowId row;
    std::uint8_t add; // 0 remove, 1 add: removes sort first for the same (posting, row)
    CentroidDistance distance;
};

bool same_bits(float a, float b) noexcept {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

bool same_state(const VectorState& x, const VectorState& y) noexcept {
    if (x.owner != y.owner || x.nearest != y.nearest || !same_bits(x.d1, y.d1) ||
        x.overlap.size() != y.overlap.size()) {
        return false;
    }
    for (std::size_t i = 0; i < x.overlap.size(); ++i) {
        if (x.overlap[i].posting != y.overlap[i].posting ||
            !same_bits(x.overlap[i].distance, y.overlap[i].distance)) {
            return false;
        }
    }
    return true;
}

Status broken(const std::string& what) {
    return {StatusCode::internal, "repair invariant broken: " + what};
}

class Repairer {
  public:
    Repairer(SplitStage& st, const SplitEvent& ev, const RepairOptions& opt, RepairStats& stats,
             Counters& counters)
        : st_(st), ev_(ev), opt_(opt), stats_(stats), counters_(counters),
          factor_(st.overlap_factor()) {}

    Status run() {
        if (Status s = validate_event(); !s.ok()) {
            return s;
        }
        if (Status s = build_sets(); !s.ok()) {
            return s;
        }
        if (Status s = filter_postings(); !s.ok()) {
            return s;
        }
        if (Status s = compute(); !s.ok()) {
            return s;
        }
        return apply();
    }

  private:
    // ---- step 0: preconditions -------------------------------------------------------------
    Status validate_event() const {
        const std::size_t k = st_.posting_count();
        if (ev_.child_a >= k || ev_.child_b >= k || ev_.child_a == ev_.child_b ||
            ev_.removed >= k) {
            return {StatusCode::invalid_argument, "repair: bad split event posting ids"};
        }
        const Posting& a = st_.posting(ev_.child_a);
        const Posting& b = st_.posting(ev_.child_b);
        if (!a.overlap_rows.empty() || !b.overlap_rows.empty() || !a.overlap_distances.empty() ||
            !b.overlap_distances.empty() || !a.nearest_of.empty() || !b.nearest_of.empty()) {
            return {StatusCode::failed_precondition,
                    "repair: children must start with empty lists"};
        }
        if (a.owned.size() + b.owned.size() != ev_.old_owned.size()) {
            return {StatusCode::failed_precondition, "repair: children do not partition owned(s)"};
        }
        // The pending row is addressable only for an insertion-backed stage.
        // Reject bad event indices before touching role stamps or row state.
        const auto invalid = [&](RowId r) { return r >= st_.row_count(); };
        if (std::ranges::any_of(ev_.old_owned, invalid) ||
            std::ranges::any_of(ev_.old_nearest_of, invalid) ||
            std::ranges::any_of(ev_.old_overlap_rows, invalid)) {
            return {StatusCode::failed_precondition, "repair: event row out of range"};
        }
        return {};
    }

    // ---- step 3: S, D, V -------------------------------------------------------------------
    Status build_sets() {
        st_.begin_marks();

        // S with its new owners, in row order. The children partition old_owned.
        const auto& oa = st_.posting(ev_.child_a).owned;
        const auto& ob = st_.posting(ev_.child_b).owned;
        sd_rows_.reserve(oa.size() + ob.size() + ev_.old_nearest_of.size());
        std::merge(oa.begin(), oa.end(), ob.begin(), ob.end(), std::back_inserter(sd_rows_));
        if (!std::equal(sd_rows_.begin(), sd_rows_.end(), ev_.old_owned.begin(),
                        ev_.old_owned.end())) {
            return {StatusCode::failed_precondition, "repair: children do not partition owned(s)"};
        }
        sd_owner_.reserve(sd_rows_.capacity());
        for (RowId r : sd_rows_) {
            st_.mark(r, kS);
            sd_owner_.push_back(std::binary_search(oa.begin(), oa.end(), r) ? ev_.child_a
                                                                            : ev_.child_b);
        }
        stats_.s_rows = sd_rows_.size();

        for (RowId r : ev_.old_nearest_of) {
            if (!st_.marked(r)) {
                st_.mark(r, kD);
                sd_rows_.push_back(r);
                sd_owner_.push_back(st_.row_state(r).owner);
            }
        }
        stats_.d_rows = sd_rows_.size() - stats_.s_rows;

        for (RowId row : ev_.old_overlap_rows) {
            if (!st_.marked(row)) {
                st_.mark(row, kV);
                v_rows_.push_back(row);
            }
        }
        stats_.v_rows = v_rows_.size();

        if (opt_.trace) {
            stats_.s_set.assign(sd_rows_.begin(),
                                sd_rows_.begin() + static_cast<std::ptrdiff_t>(stats_.s_rows));
            stats_.d_set.assign(sd_rows_.begin() + static_cast<std::ptrdiff_t>(stats_.s_rows),
                                sd_rows_.end());
            stats_.v_set = v_rows_;
        }
        return {};
    }

    // ---- step 4: posting filter --------------------------------------------------------------
    Status filter_postings() {
        const std::size_t k = st_.posting_count();
        admit_.assign(k, 0);
        const float two_plus = 2.0F + st_.params().overlap_tolerance;
        const float g = two_plus * two_plus;
        const float* ca = st_.posting(ev_.child_a).centroid.data();
        const float* cb = st_.posting(ev_.child_b).centroid.data();
        const std::size_t stride = st_.stride();
        const std::size_t grain = std::max<std::size_t>(1, opt_.posting_grain);
        const std::size_t chunks = 1 + (k - 1) / grain;
        std::vector<std::uint64_t> tested(chunks, 0);

        auto body = [&](std::size_t begin, std::size_t end, std::size_t chunk) -> Status {
            for (std::size_t p = begin; p < end; ++p) {
                const Posting& post = st_.posting(p);
                if (p == ev_.child_a || p == ev_.child_b || post.owned.empty()) {
                    continue;
                }
                const float bound = g * post.radius_sq;
                const float limit = bound + bound * kFilterRelativeSlack + kFilterAbsoluteSlack;
                const float da = l2sq_f32_f32(post.centroid.data(), ca, stride);
                const float db = l2sq_f32_f32(post.centroid.data(), cb, stride);
                tested[chunk] += 1;
                admit_[p] = (da <= limit || db <= limit) ? 1 : 0;
            }
            return {};
        };
        const auto status = run_chunks(k, grain, body, [&]() noexcept {
            for (auto t : tested) {
                stats_.postings_tested += t;
            }
            stats_.distances_filter = 2 * stats_.postings_tested;
            counters_.centroid_distances += stats_.distances_filter;
            stats_.candidate_postings = std::count(admit_.begin(), admit_.end(), 1);
            counters_.repair_candidates += stats_.candidate_postings;
        });
        if (!status.ok()) {
            return status;
        }
        candidates_.reserve(stats_.candidate_postings);
        for (std::size_t p = 0; p < k; ++p) {
            if (admit_[p] != 0) {
                candidates_.push_back(static_cast<PostingId>(p));
            }
        }
        if (opt_.trace) {
            stats_.candidates = candidates_;
        }
        return {};
    }

    // ---- step 3 (work): per-row results, in parallel ----------------------------------------
    Status compute() {
        const std::size_t grain = std::max<std::size_t>(1, opt_.row_grain);
        for (std::size_t i = 0; i < sd_rows_.size(); i += grain) {
            units_.push_back(
                {UnitKind::rescore, i, std::min(sd_rows_.size(), i + grain), invalid_posting});
        }
        rescore_units_ = units_.size();
        for (std::size_t i = 0; i < v_rows_.size(); i += grain) {
            units_.push_back(
                {UnitKind::check_rows, i, std::min(v_rows_.size(), i + grain), invalid_posting});
        }
        for (PostingId p : candidates_) {
            units_.push_back({UnitKind::check_posting, 0, 0, p});
        }
        results_.assign(units_.size(), UnitResult{});

        // Rescores come first. Group contiguous units so a large reverse list
        // cannot allocate a separate hierarchy-sized scratch block per unit.
        constexpr std::size_t max_slots = 16;
        const auto group = std::max<std::size_t>(1, (rescore_units_ + max_slots - 1) / max_slots);
        std::vector<RoutingScratch> slots((rescore_units_ + group - 1) / group);
        if (!slots.empty()) {
            if (auto s =
                    prepare_scratch({st_.hierarchy(), st_.posting_count()}, opt_.routing, slots);
                !s.ok()) {
                return s;
            }
        }
        auto body = [&](std::size_t begin, std::size_t end, std::size_t chunk) -> Status {
            try {
                for (std::size_t u = begin; u < end; ++u) {
                    if (Status s = run_unit(units_[u], results_[u],
                                            u < rescore_units_ ? &slots[chunk] : nullptr);
                        !s.ok()) {
                        return s;
                    }
                }
                return {};
            } catch (const std::bad_alloc&) {
                return {StatusCode::resource_exhausted, {}};
            } catch (const std::length_error&) {
                return {StatusCode::resource_exhausted, {}};
            }
        };
        return run_chunks(units_.size(), group, body, [&]() noexcept {
            for (const auto& slot : slots) {
                add_work(counters_, slot.counters);
                stats_.distances_rescore += slot.counters.centroid_distances;
            }
            for (std::size_t u = 0; u < results_.size(); ++u) {
                const Counters& c = results_[u].counters;
                add_work(counters_, c);
                if (u < rescore_units_) {
                    stats_.distances_rescore += c.centroid_distances;
                } else {
                    stats_.distances_checks += c.centroid_distances;
                }
                stats_.c_rows += results_[u].c_rows;
            }
        });
    }

    Status run_unit(const Unit& unit, UnitResult& out, RoutingScratch* slot) const {
        switch (unit.kind) {
        case UnitKind::rescore: {
            RouteResult route;
            for (std::size_t i = unit.begin; i < unit.end; ++i) {
                if (auto s = rescore(i, out, *slot, route); !s.ok()) {
                    return s;
                }
            }
            return {};
        }
        case UnitKind::check_rows:
            for (std::size_t i = unit.begin; i < unit.end; ++i) {
                if (Status s = check(v_rows_[i], true, out); !s.ok()) {
                    return s;
                }
            }
            return {};
        case UnitKind::check_posting:
            for (RowId r : st_.posting(unit.posting).owned) {
                if (st_.marked(r)) {
                    continue; // in S, D or V
                }
                out.c_rows += 1;
                if (Status s = check(r, false, out); !s.ok()) {
                    return s;
                }
            }
            return {};
        }
        return broken("unknown unit kind");
    }

    // Full rescore (S and D): route, nearest = lexicographic min, overlap = all within factor.
    Status rescore(std::size_t index, UnitResult& out, RoutingScratch& slot,
                   RouteResult& result) const {
        const RowId r = sd_rows_[index];
        const PostingId owner = sd_owner_[index];
        const std::uint8_t* x = st_.row(r);
        const VectorView input{x, st_.params().dimension};
        if (auto status = route_row({st_.hierarchy(), st_.posting_count()}, input, opt_.routing,
                                    slot, result);
            !status.ok()) {
            return status;
        }
        auto& cands = result.candidates;
        const auto ensure = [&](PostingId p) {
            if (std::none_of(cands.begin(), cands.end(),
                             [p](const auto& c) { return c.posting == p; })) {
                const auto d = l2sq_u8_f32(x, st_.posting(p).centroid.data(), st_.stride());
                ++out.counters.centroid_distances;
                cands.push_back({p, d});
            }
        };
        ensure(owner);
        if (opt_.routing.mode == RoutingMode::beam) {
            // The old slot now holds A. Never reuse its pre-split distance.
            ensure(ev_.child_a);
            ensure(ev_.child_b);
            cands.reserve(cands.size() + st_.row_state(r).overlap.size());
            for (const auto& entry : st_.row_state(r).overlap) {
                if (entry.posting != ev_.removed) {
                    cands.push_back({entry.posting, entry.distance});
                }
            }
            // Unchanged postings have identical cached and routed distances.
            std::sort(cands.begin(), cands.end(), [](const Scored& lhs, const Scored& rhs) {
                return closer(lhs.distance, lhs.posting, rhs.distance, rhs.posting);
            });
            const auto same_posting = [](const Scored& lhs, const Scored& rhs) {
                return lhs.posting == rhs.posting;
            };
            cands.erase(std::unique(cands.begin(), cands.end(), same_posting), cands.end());
        }
        RowUpdate u;
        u.row = r;
        u.next.owner = owner;
        u.next.nearest = cands.front().posting;
        u.next.d1 = cands.front().distance;
        for (const Scored& c : cands) {
            if (c.posting != owner && within_overlap(c.distance, u.next.d1, factor_)) {
                u.next.overlap.push_back({c.posting, c.distance});
            }
        }
        std::sort(u.next.overlap.begin(), u.next.overlap.end(),
                  [](const VecOverlap& a, const VecOverlap& b) { return a.posting < b.posting; });
        out.updates.push_back(std::move(u));
        return {};
    }

    // Decrease rule (V and C): two distances, re-filter the stored list.
    Status check(RowId r, bool is_v, UnitResult& out) const {
        const VectorState& old = st_.row_state(r);
        const PostingId s = ev_.removed;
        if (old.owner == s || old.nearest == s) {
            return broken("row " + std::to_string(r) + " should be in S or D");
        }
        const std::uint8_t* x = st_.row(r);
        const PostingId a = ev_.child_a;
        const PostingId b = ev_.child_b;
        const float da = l2sq_u8_f32(x, st_.posting(a).centroid.data(), st_.stride());
        const float db = l2sq_u8_f32(x, st_.posting(b).centroid.data(), st_.stride());
        out.counters.centroid_distances += 2;

        RowUpdate u;
        u.row = r;
        u.next.owner = old.owner;
        u.next.nearest = old.nearest;
        u.next.d1 = old.d1;
        if (closer(da, a, u.next.d1, u.next.nearest)) {
            u.next.nearest = a;
            u.next.d1 = da;
        }
        if (closer(db, b, u.next.d1, u.next.nearest)) {
            u.next.nearest = b;
            u.next.d1 = db;
        }
        const float d1 = u.next.d1;
        u.next.overlap.reserve(old.overlap.size() + 2);
        bool saw_s = false;
        for (const VecOverlap& e : old.overlap) {
            if (e.posting == s) { // the removed posting; a may reuse its id
                saw_s = true;
                continue;
            }
            if (within_overlap(e.distance, d1, factor_)) {
                u.next.overlap.push_back(e);
            }
        }
        if (saw_s != is_v) {
            return broken("row " + std::to_string(r) +
                          (is_v ? " in V but s missing from its overlap"
                                : " lists s but was not in s's overlap list"));
        }
        if (a != old.owner && within_overlap(da, d1, factor_)) {
            u.next.overlap.push_back({a, da});
        }
        if (b != old.owner && within_overlap(db, d1, factor_)) {
            u.next.overlap.push_back({b, db});
        }
        std::sort(u.next.overlap.begin(), u.next.overlap.end(),
                  [](const VecOverlap& p, const VecOverlap& q) { return p.posting < q.posting; });
        if (is_v || !same_state(u.next, old)) {
            out.updates.push_back(std::move(u));
        }
        return {};
    }

    // ---- step 5: posting-side deltas, applied serially ----------------------------------------
    Status apply() {
        const PostingId s = ev_.removed;
        std::vector<OverlapDelta> od;
        std::vector<NearestDelta> rd;
        for (UnitResult& res : results_) { // unit order, then row order within a unit
            for (RowUpdate& u : res.updates) {
                const VectorState& old = st_.row_state(u.row);
                diff_overlap(u.row, old, u.next, od);
                if (old.nearest != u.next.nearest || old.nearest == s) {
                    if (old.nearest != s) {
                        rd.push_back({old.nearest, u.row, false});
                    }
                    rd.push_back({u.next.nearest, u.row, true});
                    stats_.nearest_changed += 1;
                }
                stats_.rows_changed += 1;
                st_.set_row(u.row, std::move(u.next));
            }
        }
        stats_.posting_deltas = od.size();
        std::sort(od.begin(), od.end(), [](const OverlapDelta& x, const OverlapDelta& y) {
            return std::tie(x.posting, x.row, x.add) < std::tie(y.posting, y.row, y.add);
        });
        if (Status st = apply_overlap(od); !st.ok()) {
            return st;
        }
        return nearest_index_apply_deltas(st_, rd);
    }

    void diff_overlap(RowId r, const VectorState& old, const VectorState& next,
                      std::vector<OverlapDelta>& od) const {
        const PostingId s = ev_.removed;
        std::size_t i = 0;
        std::size_t j = 0;
        const auto& o = old.overlap;
        const auto& n = next.overlap;
        while (i < o.size() || j < n.size()) {
            if (j == n.size() || (i < o.size() && o[i].posting < n[j].posting)) {
                if (o[i].posting != s) { // s's list was discarded wholesale
                    od.push_back({o[i].posting, r, 0, o[i].distance});
                }
                ++i;
            } else if (i == o.size() || n[j].posting < o[i].posting) {
                od.push_back({n[j].posting, r, 1, n[j].distance});
                ++j;
            } else { // same posting id on both sides
                if (o[i].posting == s) {
                    od.push_back({n[j].posting, r, 1, n[j].distance}); // a reuses s's id
                } else if (!same_bits(o[i].distance, n[j].distance)) {
                    od.push_back({o[i].posting, r, 0, o[i].distance});
                    od.push_back({n[j].posting, r, 1, n[j].distance});
                }
                ++i;
                ++j;
            }
        }
    }

    Status apply_overlap(const std::vector<OverlapDelta>& od) {
        std::size_t g = 0;
        std::vector<RowId> rows;
        std::vector<CentroidDistance> distances;
        while (g < od.size()) {
            const PostingId p = od[g].posting;
            std::size_t e = g;
            while (e < od.size() && od[e].posting == p) {
                ++e;
            }
            auto& post = st_.edit(p);
            auto& list = post.overlap_rows;
            if (list.size() != post.overlap_distances.size()) {
                return broken("misaligned overlap arrays");
            }
            rows.clear();
            distances.clear();
            rows.reserve(list.size() + (e - g));
            distances.reserve(list.size() + (e - g));
            const auto keep = [&](std::size_t index) {
                rows.push_back(list[index]);
                distances.push_back(post.overlap_distances[index]);
            };
            std::size_t i = 0;
            std::size_t k = g;
            while (i < list.size() || k < e) {
                if (k < e && od[k].add == 0) { // removal: must match the next equal row
                    while (i < list.size() && list[i] < od[k].row) {
                        keep(i++);
                    }
                    if (i == list.size() || list[i] != od[k].row) {
                        return broken("posting " + std::to_string(p) + " lacks row " +
                                      std::to_string(od[k].row));
                    }
                    ++i;
                    ++k;
                } else if (k < e) { // addition
                    while (i < list.size() && list[i] < od[k].row) {
                        keep(i++);
                    }
                    if (i < list.size() && list[i] == od[k].row) {
                        return broken("posting " + std::to_string(p) + " already lists row " +
                                      std::to_string(od[k].row));
                    }
                    rows.push_back(od[k].row);
                    distances.push_back(od[k].distance);
                    ++k;
                } else {
                    keep(i++);
                }
            }
            list.swap(rows);
            post.overlap_distances.swap(distances);
            g = e;
        }
        return {};
    }

    template <typename Body, typename Reduce>
    Status run_chunks(std::size_t count, std::size_t grain, Body& body, Reduce reduce) {
        // The pool joins all started tasks. Charge their work even when it
        // throws after joining or when the staged changes are discarded.
        struct AfterJoin {
            Reduce& finish;
            ~AfterJoin() { finish(); }
        } after_join{reduce};
        if (count == 0) {
            return {};
        }
        if (opt_.pool == nullptr) {
            std::size_t chunk = 0;
            for (std::size_t b = 0; b < count; b += grain, ++chunk) {
                if (Status s = body(b, std::min(count, b + grain), chunk); !s.ok()) {
                    return s;
                }
            }
            return {};
        }
        try {
            return opt_.pool->parallel_for(count, grain, body);
        } catch (const std::bad_alloc&) {
            return {StatusCode::resource_exhausted, {}};
        } catch (const std::length_error&) {
            return {StatusCode::resource_exhausted, {}};
        }
    }

    SplitStage& st_;
    const SplitEvent& ev_;
    const RepairOptions& opt_;
    RepairStats& stats_;
    Counters& counters_;
    const float factor_;

    std::vector<RowId> sd_rows_;      // S then D
    std::vector<PostingId> sd_owner_; // owner after the split, parallel to sd_rows_
    std::vector<RowId> v_rows_;
    std::vector<std::uint8_t> admit_;
    std::vector<PostingId> candidates_;
    std::vector<Unit> units_;
    std::size_t rescore_units_ = 0;
    std::vector<UnitResult> results_;
};

} // namespace

Status repair_after_split(SplitStage& state, const SplitEvent& event, const RepairOptions& options,
                          RepairStats& stats, Counters& counters) {
    stats = RepairStats{};
    Repairer r(state, event, options, stats, counters);
    return r.run();
}

Status repair_after_split(ActiveState& state, const SplitEvent& event, const RepairOptions& options,
                          RepairStats& stats, Counters& counters) {
    SplitStage stage(state);
    if (auto s = repair_after_split(stage, event, options, stats, counters); !s.ok()) {
        return s;
    }
    stage.publish();
    return {};
}

} // namespace vdb::inplace
