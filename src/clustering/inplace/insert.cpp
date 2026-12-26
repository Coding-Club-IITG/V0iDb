#include "insert.hpp"

#include "hierarchy_patch.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace vdb::inplace {
namespace {

template <typename T> void reserve_one(std::vector<T>& values) {
    if (values.size() == values.capacity()) {
        const auto n = values.size();
        if (n == values.max_size()) {
            throw std::length_error("posting list exhausted");
        }
        values.reserve(n + std::min(std::max(n, std::size_t{1}), values.max_size() - n));
    }
}

struct OwnerAppend {
    RowId row;
    CentroidDistance distance;
};

void append_owner(Posting& post, OwnerAppend entry) {
    post.owned.push_back(entry.row);
    post.radius_sq = std::max(post.radius_sq, entry.distance);
}

} // namespace

StatusOr<InsertPlan> plan_insert(const ActiveState& state,
                                 std::span<const routing::Candidate> candidates) {
    if (candidates.empty()) {
        return Status{StatusCode::internal, "no candidate for nonempty segment"};
    }
    // The adapter already checked uniqueness, range, distances and ordering.
    InsertPlan plan;
    auto& row = plan.row;
    row.nearest = candidates.front().posting;
    row.d1 = candidates.front().distance;
    const auto& params = state.params();
    const double target = params.target_size;
    const float factor = state.overlap_factor();
    double best = std::numeric_limits<double>::infinity();
    std::size_t eligible = 0;
    for (const auto& c : candidates) {
        if (c.posting >= state.posting_count()) {
            return Status{StatusCode::internal, "unknown candidate posting"};
        }
        const double count = static_cast<double>(state.postings[c.posting].owned.size());
        const double score =
            static_cast<double>(c.distance) +
            static_cast<double>(params.capacity_weight) * (count - target) / target;
        if (score < best || (score == best && c.posting < row.owner)) {
            best = score;
            row.owner = c.posting;
            plan.owner_distance = c.distance;
        }
        eligible += within_overlap(c.distance, row.d1, factor);
    }

    if (row.owner == invalid_posting || eligible == 0) {
        return Status{StatusCode::internal, "invalid assignment geometry"};
    }
    if (within_overlap(plan.owner_distance, row.d1, factor)) {
        --eligible;
    }
    if (eligible != 0) {
        row.overlap.reserve(eligible);
        for (const auto& c : candidates) {
            if (!within_overlap(c.distance, row.d1, factor)) {
                break;
            }
            if (c.posting != row.owner) {
                row.overlap.push_back({c.posting, c.distance});
            }
        }
        std::sort(row.overlap.begin(), row.overlap.end(),
                  [](const VecOverlap& a, const VecOverlap& b) { return a.posting < b.posting; });
    }
    return plan;
}

StatusOr<PreparedInsert> bootstrap_row(const ActiveState& state, VectorView input) {
    if (state.row_count() || state.posting_count() || input.size() != state.params().dimension) {
        return Status{StatusCode::invalid_argument, "invalid first row"};
    }
    PreparedInsert result;
    result.seed = std::make_unique<ActiveState>(state.params());
    auto& seed = *result.seed;
    std::vector<float> centroid(input.begin(), input.end());
    seed.add_posting(centroid);
    hierarchy_init(seed, 0);
    seed.postings[0].owned.push_back(0);
    if (auto status = nearest_index_add(seed, 0, 0); !status.ok()) {
        return status;
    }
    result.plan.row = VectorState{0, 0, 0, {}};
    return result;
}

StatusOr<PreparedInsert> apply_row(ActiveState& state, VectorView input, InsertPlan plan,
                                   const SplitOptions& options, Counters& work) {
    const auto r = static_cast<RowId>(state.row_count());
    const auto& row = plan.row;
    if (input.size() != state.params().dimension || row.owner >= state.posting_count() ||
        row.nearest >= state.posting_count()) {
        return Status{StatusCode::invalid_argument, "invalid insertion plan"};
    }
    if (!std::isfinite(row.d1) || row.d1 < 0 || !std::isfinite(plan.owner_distance) ||
        plan.owner_distance < row.d1) {
        return Status{StatusCode::internal, "invalid insertion distances"};
    }
    auto& owner = state.postings[row.owner];
    auto& reverse = state.postings[row.nearest].nearest_of;
    if ((!reverse.empty() && reverse.back() >= r) ||
        (!owner.owned.empty() && owner.owned.back() >= r)) {
        return Status{StatusCode::internal, "out-of-order row in posting"};
    }
    // reserve_one below guarantees one non-allocating append per destination.
    // A repeated posting would break that guarantee after ID admission.
    PostingId previous = invalid_posting;
    for (const auto& entry : row.overlap) {
        if (entry.posting >= state.posting_count() || entry.posting == row.owner ||
            (previous != invalid_posting && entry.posting <= previous) ||
            !std::isfinite(entry.distance) || entry.distance < row.d1 ||
            !within_overlap(entry.distance, row.d1, state.overlap_factor())) {
            return Status{StatusCode::internal, "invalid overlap posting"};
        }
        previous = entry.posting;
        const auto& p = state.postings[entry.posting];
        if (p.overlap_rows.size() != p.overlap_distances.size() ||
            (!p.overlap_rows.empty() && p.overlap_rows.back() >= r)) {
            return Status{StatusCode::internal, "invalid overlap mirror"};
        }
    }

    PreparedInsert result;
    result.displaced = row.owner != row.nearest;
    if (!needs_split(state.params(), owner, owner.owned.size() + 1)) {
        reserve_one(owner.owned);
        reserve_one(reverse);
        for (const auto& entry : row.overlap) {
            auto& p = state.postings[entry.posting];
            reserve_one(p.overlap_rows);
            reserve_one(p.overlap_distances);
        }
        result.plan = std::move(plan);
        return result;
    }

    // Only splitting rows need private padded storage and copy-on-write postings.
    result.stage = std::make_unique<SplitStage>(state);
    auto& stage = *result.stage;
    stage.stage_input(input);
    const PostingId parent = row.owner;
    append_owner(stage.edit(parent), {r, plan.owner_distance});
    stage.edit(row.nearest).nearest_of.push_back(r);
    for (const auto& entry : row.overlap) {
        stage.edit(entry.posting).append_overlap({r, entry.distance});
    }
    stage.set_row(r, std::move(plan.row));
    SplitReport report;
    if (auto status = split_and_repair(stage, parent, options, report, work); !status.ok()) {
        return status;
    }
    result.splits = report.splits;
    stage.reserve_publication();
    return result;
}

void PreparedInsert::publish(ActiveState& state, VectorView input, VecId id,
                             Counters& counters) noexcept {
    const RowId r = state.append_vector(input, id);
    if (stage) {
        stage->publish();
    } else {
        const auto& row = plan.row;
        if (seed) {
            state.postings.swap(seed->postings);
            std::swap(state.hierarchy, seed->hierarchy);
        } else {
            append_owner(state.postings[row.owner], {r, plan.owner_distance});
            nearest_index_append_prepared(state.postings[row.nearest], r);
            for (const auto& entry : row.overlap) {
                state.postings[entry.posting].append_overlap({r, entry.distance});
            }
        }
        state.rows[r] = std::move(plan.row);
    }
    counters.splits += splits;
    counters.displaced_vectors += displaced;
}

} // namespace vdb::inplace
