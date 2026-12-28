#include "split.hpp"

#include "centroid_distance.hpp"
#include "hierarchy_patch.hpp"
#include "split_stage.hpp"

#include <type_traits>

#include <algorithm>
#include <utility>

namespace vdb::inplace {
namespace {

std::uint64_t splitmix64(std::uint64_t& state) noexcept {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

template <class State> std::vector<float> as_float(const State& st, RowId r) {
    const std::uint8_t* x = st.row(r);
    return {x, x + st.stride()};
}

template <class State>
CentroidDistance radius_sq(const State& st, std::span<const RowId> rows,
                           const std::vector<float>& c, Counters& counters) {
    CentroidDistance m = 0;
    for (RowId r : rows) {
        m = std::max(m, l2sq_u8_f32(st.row(r), c.data(), st.stride()));
    }
    counters.centroid_distances += rows.size();
    return m;
}

template <class State> std::vector<float> mean_impl(const State& st, std::span<const RowId> rows) {
    const std::size_t stride = st.stride();
    std::vector<std::uint64_t> sum(stride, 0);
    for (RowId r : rows) {
        const std::uint8_t* x = st.row(r);
        for (std::size_t i = 0; i < stride; ++i) {
            sum[i] += x[i];
        }
    }
    std::vector<float> c(stride, 0.0F);
    if (rows.empty()) {
        return c;
    }
    const auto n = static_cast<double>(rows.size());
    for (std::size_t i = 0; i < stride; ++i) {
        c[i] = static_cast<float>(static_cast<double>(sum[i]) / n);
    }
    return c;
}

template <class State>
TwoMeans partition(const State& st, std::span<const RowId> rows, std::uint64_t seed,
                   Counters& counters) {
    TwoMeans out;
    const std::size_t n = rows.size();
    if (n < 2) {
        return out;
    }
    const std::size_t stride = st.stride();
    std::uint64_t rng = seed;

    // Seed 1: uniform. Seed 2: k-means++ (probability proportional to exact integer d^2).
    const RowId first = rows[splitmix64(rng) % n];
    std::vector<std::uint64_t> weight(n);
    std::uint64_t total = 0;
    for (std::size_t i = 0; i < n; ++i) {
        weight[i] = static_cast<std::uint64_t>(l2sq_u8_u8(st.row(rows[i]), st.row(first), stride));
        total += weight[i];
    }
    if (total == 0) {
        return out; // every row identical: inseparable, soft cap
    }
    const std::uint64_t target = splitmix64(rng) % total;
    std::uint64_t acc = 0;
    RowId second = rows[0];
    for (std::size_t i = 0; i < n; ++i) {
        acc += weight[i];
        if (acc > target) {
            second = rows[i];
            break;
        }
    }

    std::vector<float> ca = as_float(st, first);
    std::vector<float> cb = as_float(st, second);
    std::vector<std::uint8_t> side(n, 2); // 2 = unassigned, forces "changed" on pass one
    std::vector<RowId> ra;
    std::vector<RowId> rb;
    for (std::uint32_t it = 0; it < st.params().two_means_iterations; ++it) {
        std::vector<RowId> na;
        std::vector<RowId> nb;
        std::vector<std::uint8_t> nside(n);
        bool changed = false;
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint8_t* x = st.row(rows[i]);
            const float da = l2sq_u8_f32(x, ca.data(), stride);
            const float db = l2sq_u8_f32(x, cb.data(), stride);
            counters.centroid_distances += 2;
            nside[i] = db < da ? 1 : 0; // ties to a
            (nside[i] != 0 ? nb : na).push_back(rows[i]);
            changed = changed || nside[i] != side[i];
        }
        if (na.empty() || nb.empty()) {
            break; // keep the previous partition
        }
        side.swap(nside);
        ra.swap(na);
        rb.swap(nb);
        ca = mean_impl(st, ra);
        cb = mean_impl(st, rb);
        if (!changed) {
            break;
        }
    }
    if (ra.empty() || rb.empty()) {
        return out;
    }
    // rows is sorted, so ra and rb are sorted. Centroids are the exact means of the final
    // partition (recomputed above after the last accepted assignment).
    out.separated = true;
    out.a_radius_sq = radius_sq(st, ra, ca, counters);
    out.b_radius_sq = radius_sq(st, rb, cb, counters);
    out.a_rows = std::move(ra);
    out.b_rows = std::move(rb);
    out.a_centroid = std::move(ca);
    out.b_centroid = std::move(cb);
    return out;
}

} // namespace

std::vector<float> exact_mean(const ActiveState& st, std::span<const RowId> rows) {
    return mean_impl(st, rows);
}

TwoMeans two_means(const ActiveState& st, std::span<const RowId> rows, std::uint64_t seed,
                   Counters& counters) {
    return partition(st, rows, seed, counters);
}

bool needs_split(const Params& params, const Posting& post, std::size_t owned) noexcept {
    return owned > params.split_threshold && owned > post.soft_cap_until;
}

bool needs_split(const ActiveState& st, PostingId p) noexcept {
    return needs_split(st.params(), st.postings[p], st.postings[p].owned.size());
}

void SplitStage::patch(PostingId a, PostingId b, Counters& counters) {
    if (!patched_) {
        working_.hierarchy = base_.hierarchy;
        patched_ = true;
    }
    hierarchy_on_split(working_, a, b, posting(a).centroid, posting(b).centroid, posting_count(),
                       counters);
}

void SplitStage::reserve_publication() {
    const auto cap = base_.postings.capacity();
    if (posting_count() > cap) {
        base_.postings.reserve(std::max(posting_count(), cap + cap / 2));
    }
}

void SplitStage::publish() noexcept {
    static_assert(std::is_nothrow_move_assignable_v<Posting>);
    static_assert(std::is_nothrow_move_constructible_v<Posting>);
    static_assert(std::is_nothrow_move_assignable_v<VectorState>);
    static_assert(std::is_nothrow_swappable_v<Hierarchy>);
    for (auto& [id, post] : changed_) {
        base_.postings[id] = std::move(post);
    }
    for (auto& post : children_) {
        base_.postings.push_back(std::move(post));
    }
    for (auto& [id, value] : rows_) {
        base_.rows[id] = std::move(value);
    }
    if (patched_) {
        std::swap(base_.hierarchy, working_.hierarchy);
    }
    base_.split_counter = split_counter;
}

namespace {

// One split of p. Sets b to the new posting, or invalid_posting if p was inseparable.
Status split_once(SplitStage& st, PostingId p, const SplitOptions& opt, SplitReport& report,
                  Counters& counters, PostingId& b) {
    b = invalid_posting;
    const auto& owned = st.posting(p).owned;
    if (std::ranges::any_of(owned, [&](RowId r) { return r >= st.row_count(); })) {
        return {StatusCode::failed_precondition, "split: owned row out of range"};
    }
    std::uint64_t seed_state = st.params().seed ^ (0xA24BAED4963EE407ULL * (st.split_counter + 1));
    const std::uint64_t seed = splitmix64(seed_state);
    st.split_counter += 1;

    TwoMeans tm = partition(st, owned, seed, counters);
    if (!tm.separated) {
        Posting& post = st.edit(p);
        post.soft_cap_until = post.owned.size() + std::max<std::size_t>(1, post.owned.size() / 2);
        report.soft_cap_leaves += 1;
        return {};
    }

    SplitEvent ev;
    ev.removed = p;
    ev.child_a = p;
    {
        Posting& post = st.edit(p);
        ev.old_nearest_of.swap(post.nearest_of);
        ev.old_owned = std::move(post.owned);
        ev.old_overlap_rows = std::move(post.overlap_rows);
        post.owned = std::move(tm.a_rows);
        post.overlap_rows.clear();
        post.overlap_distances.clear();
        post.centroid = std::move(tm.a_centroid);
        post.radius_sq = tm.a_radius_sq;
        post.generation += 1;
        post.soft_cap_until = 0;
    }
    if (st.posting_count() >= invalid_posting) {
        return {StatusCode::resource_exhausted, "posting ID limit reached"};
    }
    Posting child;
    child.centroid = std::move(tm.b_centroid);
    child.owned = std::move(tm.b_rows);
    child.radius_sq = tm.b_radius_sq;
    b = st.add_child(std::move(child));
    ev.child_b = b;

    st.patch(p, b, counters);

    RepairStats stats;
    if (Status s = repair_after_split(st, ev, opt.repair, stats, counters); !s.ok()) {
        return s;
    }
    report.splits += 1;
    report.repairs.push_back(std::move(stats));
    return {};
}

} // namespace

Status split_and_repair(SplitStage& st, PostingId p, const SplitOptions& opt, SplitReport& report,
                        Counters& counters) {
    if (p >= st.posting_count()) {
        return {StatusCode::invalid_argument, "split: unknown posting"};
    }
    if (st.hierarchy().root == invalid_node) {
        return {StatusCode::failed_precondition, "split: hierarchy not initialised"};
    }
    PostingId b = invalid_posting;
    if (Status s = split_once(st, p, opt, report, counters, b); !s.ok()) {
        return s;
    }
    if (b == invalid_posting || !opt.allow_recursive) {
        return {};
    }
    // Recursive guard: each child splits again at most once in this pass.
    for (PostingId child : {p, b}) {
        const auto& post = st.posting(child);
        if (needs_split(st.params(), post, post.owned.size())) {
            PostingId unused = invalid_posting;
            if (Status s = split_once(st, child, opt, report, counters, unused); !s.ok()) {
                return s;
            }
            if (unused != invalid_posting) {
                report.recursive_splits += 1;
            }
        }
    }
    return {};
}

Status split_and_repair(ActiveState& st, PostingId p, const SplitOptions& opt, SplitReport& report,
                        Counters& counters) {
    SplitStage stage(st);
    SplitReport local;
    if (auto status = split_and_repair(stage, p, opt, local, counters); !status.ok()) {
        return status;
    }
    stage.reserve_publication();
    report.repairs.reserve(report.repairs.size() + local.repairs.size());
    for (auto& stats : local.repairs) {
        report.repairs.push_back(std::move(stats));
    }
    report.splits += local.splits;
    report.recursive_splits += local.recursive_splits;
    report.soft_cap_leaves += local.soft_cap_leaves;
    counters.splits += local.splits;
    stage.publish();
    return {};
}

} // namespace vdb::inplace
