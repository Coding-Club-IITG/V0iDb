#include "split.hpp"

#include "centroid_distance.hpp"
#include "hierarchy_patch.hpp"
#include "nearest_index.hpp"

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

std::vector<float> as_float(const ActiveState& st, RowId r) {
    const std::uint8_t* x = st.row(r);
    return {x, x + st.stride()};
}

CentroidDistance radius_sq(const ActiveState& st, std::span<const RowId> rows,
                           const std::vector<float>& c, Counters& counters) {
    CentroidDistance m = 0;
    for (RowId r : rows) {
        m = std::max(m, l2sq_u8_f32(st.row(r), c.data(), st.stride()));
    }
    counters.centroid_distances += rows.size();
    return m;
}

} // namespace

std::vector<float> exact_mean(const ActiveState& st, std::span<const RowId> rows) {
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

TwoMeans two_means(const ActiveState& st, std::span<const RowId> rows, std::uint64_t seed,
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
            nside[i] = db < da ? 1 : 0; // ties to a
            (nside[i] != 0 ? nb : na).push_back(rows[i]);
            changed = changed || nside[i] != side[i];
        }
        counters.centroid_distances += 2 * n;
        if (na.empty() || nb.empty()) {
            break; // keep the previous partition
        }
        side.swap(nside);
        ra.swap(na);
        rb.swap(nb);
        ca = exact_mean(st, ra);
        cb = exact_mean(st, rb);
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

bool needs_split(const ActiveState& st, PostingId p) noexcept {
    const std::size_t owned = st.postings[p].owned.size();
    return owned > st.params().split_threshold && owned > st.postings[p].soft_cap_until;
}

namespace {

// One split of p. Sets b to the new posting, or invalid_posting if p was inseparable.
Status split_once(ActiveState& st, PostingId p, const SplitOptions& opt, SplitReport& report,
                  Counters& counters, PostingId& b) {
    b = invalid_posting;
    std::uint64_t seed_state = st.params().seed ^ (0xA24BAED4963EE407ULL * (st.split_counter + 1));
    const std::uint64_t seed = splitmix64(seed_state);
    st.split_counter += 1;

    TwoMeans tm = two_means(st, st.postings[p].owned, seed, counters);
    if (!tm.separated) {
        Posting& post = st.postings[p];
        post.soft_cap_until = post.owned.size() + std::max<std::size_t>(1, post.owned.size() / 2);
        report.soft_cap_leaves += 1;
        return {};
    }

    SplitEvent ev;
    ev.removed = p;
    ev.child_a = p;
    auto old_nearest = nearest_index_take(st, p);
    if (!old_nearest.ok()) {
        return old_nearest.status();
    }
    ev.old_nearest_of = std::move(old_nearest).value();
    {
        Posting& post = st.postings[p];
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
    b = st.add_posting(tm.b_centroid); // invalidates references into postings
    {
        Posting& nb = st.postings[b];
        nb.owned = std::move(tm.b_rows);
        nb.radius_sq = tm.b_radius_sq;
    }
    ev.child_b = b;

    hierarchy_on_split(st, p, b, counters);

    RepairStats stats;
    if (Status s = repair_after_split(st, ev, opt.repair, stats, counters); !s.ok()) {
        return s;
    }
    counters.splits += 1;
    report.splits += 1;
    report.repairs.push_back(std::move(stats));
    return {};
}

} // namespace

Status split_and_repair(ActiveState& st, PostingId p, const SplitOptions& opt, SplitReport& report,
                        Counters& counters) {
    if (p >= st.posting_count()) {
        return {StatusCode::invalid_argument, "split: unknown posting"};
    }
    if (st.hierarchy.root == invalid_node) {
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
        if (needs_split(st, child)) {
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

} // namespace vdb::inplace
