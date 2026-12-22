#include "repair.hpp"

#include "centroid_distance.hpp"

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

struct ReverseDelta {
    PostingId posting;
    RowId row;
    std::uint8_t add;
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
    Repairer(ActiveState& st, const SplitEvent& ev, const RepairOptions& opt, RepairStats& stats,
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
        const Posting& a = st_.postings[ev_.child_a];
        const Posting& b = st_.postings[ev_.child_b];
        if (!a.overlap_rows.empty() || !b.overlap_rows.empty() || !a.overlap_distances.empty() ||
            !b.overlap_distances.empty() || !a.nearest_of.empty() ||
            !b.nearest_of.empty()) {
            return {StatusCode::failed_precondition,
                    "repair: children must start with empty lists"};
        }
        if (a.owned.size() + b.owned.size() != ev_.old_owned.size()) {
            return {StatusCode::failed_precondition, "repair: children do not partition owned(s)"};
        }
        return {};
    }

    // ---- step 3: S, D, V -------------------------------------------------------------------
    Status build_sets() {
        if (++st_.scratch_epoch == 0) { // wrapped: reset every stamp once
            std::fill(st_.scratch_stamp.begin(), st_.scratch_stamp.end(), 0U);
            st_.scratch_epoch = 1;
        }
        const std::uint32_t epoch = st_.scratch_epoch;
        auto mark = [&](RowId r, Role role) {
            st_.scratch_stamp[r] = epoch;
            st_.scratch_role[r] = role;
        };
        auto marked = [&](RowId r) { return st_.scratch_stamp[r] == epoch; };

        // S with its new owners, in row order. The children partition old_owned.
        const auto& oa = st_.postings[ev_.child_a].owned;
        const auto& ob = st_.postings[ev_.child_b].owned;
        sd_rows_.reserve(oa.size() + ob.size() + ev_.old_nearest_of.size());
        std::merge(oa.begin(), oa.end(), ob.begin(), ob.end(), std::back_inserter(sd_rows_));
        if (!std::equal(sd_rows_.begin(), sd_rows_.end(), ev_.old_owned.begin(),
                        ev_.old_owned.end())) {
            return {StatusCode::failed_precondition, "repair: children do not partition owned(s)"};
        }
        sd_owner_.reserve(sd_rows_.capacity());
        for (RowId r : sd_rows_) {
            mark(r, kS);
            sd_owner_.push_back(std::binary_search(oa.begin(), oa.end(), r) ? ev_.child_a
                                                                            : ev_.child_b);
        }
        stats_.s_rows = sd_rows_.size();

        for (RowId r : ev_.old_nearest_of) {
            if (!marked(r)) {
                mark(r, kD);
                sd_rows_.push_back(r);
                sd_owner_.push_back(st_.rows[r].owner);
            }
        }
        stats_.d_rows = sd_rows_.size() - stats_.s_rows;

        for (RowId row : ev_.old_overlap_rows) {
            if (!marked(row)) {
                mark(row, kV);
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
        const float* ca = st_.postings[ev_.child_a].centroid.data();
        const float* cb = st_.postings[ev_.child_b].centroid.data();
        const std::size_t stride = st_.stride();
        const std::size_t grain = std::max<std::size_t>(1, opt_.posting_grain);
        const std::size_t chunks = (k + grain - 1) / grain;
        std::vector<std::uint64_t> tested(chunks, 0);

        auto body = [&](std::size_t begin, std::size_t end, std::size_t chunk) -> Status {
            for (std::size_t p = begin; p < end; ++p) {
                const Posting& post = st_.postings[p];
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
        if (Status s = run_chunks(k, grain, body); !s.ok()) {
            return s;
        }
        std::uint64_t total = 0;
        for (std::uint64_t t : tested) {
            total += t;
        }
        stats_.postings_tested = total;
        stats_.distances_filter = 2 * total;
        counters_.centroid_distances += 2 * total;
        for (std::size_t p = 0; p < k; ++p) {
            if (admit_[p] != 0) {
                candidates_.push_back(static_cast<PostingId>(p));
            }
        }
        stats_.candidate_postings = candidates_.size();
        counters_.repair_candidates += candidates_.size();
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

        auto body = [&](std::size_t begin, std::size_t end, std::size_t) -> Status {
            for (std::size_t u = begin; u < end; ++u) {
                if (Status s = run_unit(units_[u], results_[u]); !s.ok()) {
                    return s;
                }
            }
            return {};
        };
        if (Status s = run_chunks(units_.size(), 1, body); !s.ok()) {
            return s;
        }
        for (std::size_t u = 0; u < units_.size(); ++u) { // aggregate in unit order
            const Counters& c = results_[u].counters;
            counters_.centroid_distances += c.centroid_distances;
            if (u < rescore_units_) {
                stats_.distances_rescore += c.centroid_distances;
            } else {
                stats_.distances_checks += c.centroid_distances;
            }
            stats_.c_rows += results_[u].c_rows;
        }
        return {};
    }

    Status run_unit(const Unit& unit, UnitResult& out) const {
        const std::uint32_t epoch = st_.scratch_epoch;
        switch (unit.kind) {
        case UnitKind::rescore:
            for (std::size_t i = unit.begin; i < unit.end; ++i) {
                rescore(i, out);
            }
            return {};
        case UnitKind::check_rows:
            for (std::size_t i = unit.begin; i < unit.end; ++i) {
                if (Status s = check(v_rows_[i], true, out); !s.ok()) {
                    return s;
                }
            }
            return {};
        case UnitKind::check_posting:
            for (RowId r : st_.postings[unit.posting].owned) {
                if (st_.scratch_stamp[r] == epoch) {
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
    void rescore(std::size_t index, UnitResult& out) const {
        const RowId r = sd_rows_[index];
        const PostingId owner = sd_owner_[index];
        const std::uint8_t* x = st_.row(r);
        std::vector<Scored> cands;
        route(st_, x, opt_.routing, cands, out.counters);
        ensure_candidate(st_, x, owner, cands, out.counters); // d1 <= d(x, owner) always
        if (opt_.routing.mode == RoutingMode::beam) {
            // The old slot now holds A. Never reuse its pre-split distance.
            ensure_candidate(st_, x, ev_.child_a, cands, out.counters);
            ensure_candidate(st_, x, ev_.child_b, cands, out.counters);
            cands.reserve(cands.size() + st_.rows[r].overlap.size());
            for (const auto& entry : st_.rows[r].overlap) {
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
    }

    // Decrease rule (V and C): two distances, re-filter the stored list.
    Status check(RowId r, bool is_v, UnitResult& out) const {
        const VectorState& old = st_.rows[r];
        const PostingId s = ev_.removed;
        if (old.owner == s || old.nearest == s) {
            return broken("row " + std::to_string(r) + " should be in S or D");
        }
        const std::uint8_t* x = st_.row(r);
        const PostingId a = ev_.child_a;
        const PostingId b = ev_.child_b;
        const float da = l2sq_u8_f32(x, st_.postings[a].centroid.data(), st_.stride());
        const float db = l2sq_u8_f32(x, st_.postings[b].centroid.data(), st_.stride());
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
        std::vector<ReverseDelta> rd;
        for (UnitResult& res : results_) { // unit order, then row order within a unit
            for (RowUpdate& u : res.updates) {
                VectorState& old = st_.rows[u.row];
                diff_overlap(u.row, old, u.next, od);
                if (old.nearest != u.next.nearest || old.nearest == s) {
                    if (old.nearest != s) {
                        rd.push_back({old.nearest, u.row, 0});
                    }
                    rd.push_back({u.next.nearest, u.row, 1});
                    stats_.nearest_changed += 1;
                }
                stats_.rows_changed += 1;
                old = std::move(u.next);
            }
        }
        stats_.posting_deltas = od.size();
        std::sort(od.begin(), od.end(), [](const OverlapDelta& x, const OverlapDelta& y) {
            return std::tie(x.posting, x.row, x.add) < std::tie(y.posting, y.row, y.add);
        });
        std::sort(rd.begin(), rd.end(), [](const ReverseDelta& x, const ReverseDelta& y) {
            return std::tie(x.posting, x.row, x.add) < std::tie(y.posting, y.row, y.add);
        });
        if (Status st = apply_overlap(od); !st.ok()) {
            return st;
        }
        return apply_reverse(rd);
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
            auto& post = st_.postings[p];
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

    Status apply_reverse(const std::vector<ReverseDelta>& rd) {
        std::size_t g = 0;
        std::vector<RowId> merged;
        while (g < rd.size()) {
            const PostingId p = rd[g].posting;
            std::size_t e = g;
            while (e < rd.size() && rd[e].posting == p) {
                ++e;
            }
            auto& list = st_.postings[p].nearest_of;
            merged.clear();
            merged.reserve(list.size() + (e - g));
            std::size_t i = 0;
            std::size_t k = g;
            while (i < list.size() || k < e) {
                if (k < e) {
                    while (i < list.size() && list[i] < rd[k].row) {
                        merged.push_back(list[i++]);
                    }
                    const bool present = i < list.size() && list[i] == rd[k].row;
                    if (rd[k].add == 0) {
                        if (!present) {
                            return broken("R[" + std::to_string(p) + "] lacks row " +
                                          std::to_string(rd[k].row));
                        }
                        ++i;
                    } else {
                        if (present) {
                            return broken("R[" + std::to_string(p) + "] already has row " +
                                          std::to_string(rd[k].row));
                        }
                        merged.push_back(rd[k].row);
                    }
                    ++k;
                } else {
                    merged.push_back(list[i++]);
                }
            }
            list.swap(merged);
            g = e;
        }
        return {};
    }

    template <typename Body> Status run_chunks(std::size_t count, std::size_t grain, Body& body) {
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
        return opt_.pool->parallel_for(count, grain, body);
    }

    ActiveState& st_;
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

Status repair_after_split(ActiveState& state, const SplitEvent& event, const RepairOptions& options,
                          RepairStats& stats, Counters& counters) {
    stats = RepairStats{};
    Repairer r(state, event, options, stats, counters);
    return r.run();
}

} // namespace vdb::inplace
