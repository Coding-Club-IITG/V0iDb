#include "nearest_index.hpp"
#include "split_stage.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <tuple>
#include <utility>

namespace vdb::inplace {
namespace {

Status bad_posting(const char* op, PostingId posting) {
    return {StatusCode::invalid_argument, std::string("nearest_index: ") + op + ": posting " +
                                              std::to_string(posting) + " out of range"};
}

Status broken_mirror(const std::string& detail) {
    return {StatusCode::internal, "nearest_index invariant broken: " + detail};
}

} // namespace

Status nearest_index_add(ActiveState& state, PostingId nearest, RowId row) {
    if (nearest >= state.posting_count()) {
        return bad_posting("add", nearest);
    }
    auto& list = state.postings[nearest].nearest_of;
    if (list.empty() || list.back() < row) {
        list.push_back(row);
        return {};
    }
    const auto it = std::lower_bound(list.begin(), list.end(), row);
    if (it != list.end() && *it == row) {
        return broken_mirror("R[" + std::to_string(nearest) + "] already contains row " +
                             std::to_string(row));
    }
    list.insert(it, row);
    return {};
}

Status nearest_index_remove(ActiveState& state, PostingId nearest, RowId row) {
    if (nearest >= state.posting_count()) {
        return bad_posting("remove", nearest);
    }
    auto& list = state.postings[nearest].nearest_of;
    const auto it = std::lower_bound(list.begin(), list.end(), row);
    if (it == list.end() || *it != row) {
        return broken_mirror("R[" + std::to_string(nearest) + "] lacks row " + std::to_string(row));
    }
    list.erase(it);
    return {};
}

Status nearest_index_move(ActiveState& state, PostingId old_nearest, PostingId new_nearest,
                          RowId row) {
    if (old_nearest >= state.posting_count()) {
        return bad_posting("move", old_nearest);
    }
    if (new_nearest >= state.posting_count()) {
        return bad_posting("move", new_nearest);
    }
    if (old_nearest == new_nearest) {
        return {};
    }
    // Check destination before mutating source so a duplicate error leaves state untouched.
    const auto& dst = state.postings[new_nearest].nearest_of;
    const auto dst_it = std::lower_bound(dst.begin(), dst.end(), row);
    if (dst_it != dst.end() && *dst_it == row) {
        return broken_mirror("R[" + std::to_string(new_nearest) + "] already contains row " +
                             std::to_string(row));
    }
    if (Status s = nearest_index_remove(state, old_nearest, row); !s.ok()) {
        return s;
    }
    return nearest_index_add(state, new_nearest, row);
}

std::span<const RowId> nearest_index_rows(const ActiveState& state, PostingId posting) noexcept {
    if (posting >= state.posting_count()) {
        return {};
    }
    return state.postings[posting].nearest_of;
}

bool nearest_index_is_empty(const ActiveState& state, PostingId posting) noexcept {
    if (posting >= state.posting_count()) {
        return false;
    }
    return state.postings[posting].nearest_of.empty();
}

StatusOr<std::vector<RowId>> nearest_index_take(ActiveState& state, PostingId posting) {
    if (posting >= state.posting_count()) {
        return bad_posting("take", posting);
    }
    auto& list = state.postings[posting].nearest_of;
    std::vector<RowId> extracted = std::move(list);
    list.clear();
    return extracted;
}

template <typename Access>
static Status merge_deltas(std::size_t k, std::vector<NearestDelta>& deltas, Access list_for) {
    for (const NearestDelta& d : deltas) {
        if (d.posting >= k) {
            return bad_posting("apply_deltas", d.posting);
        }
    }
    if (deltas.empty()) {
        return {};
    }

    // Removals (add == false) sort before additions (add == true) for the same (posting, row).
    std::sort(deltas.begin(), deltas.end(), [](const NearestDelta& x, const NearestDelta& y) {
        return std::tie(x.posting, x.row, x.add) < std::tie(y.posting, y.row, y.add);
    });

    std::size_t g = 0;
    std::vector<RowId> merged;
    while (g < deltas.size()) {
        const PostingId p = deltas[g].posting;
        std::size_t e = g;
        while (e < deltas.size() && deltas[e].posting == p) {
            ++e;
        }
        auto& list = list_for(p);
        merged.clear();
        merged.reserve(list.size() + (e - g));

        std::size_t i = 0;
        std::size_t d = g;
        while (i < list.size() || d < e) {
            if (d < e) {
                while (i < list.size() && list[i] < deltas[d].row) {
                    merged.push_back(list[i++]);
                }
                const bool in_list = i < list.size() && list[i] == deltas[d].row;
                if (!deltas[d].add) {
                    if (!in_list) {
                        return broken_mirror("R[" + std::to_string(p) + "] lacks row " +
                                             std::to_string(deltas[d].row));
                    }
                    ++i;
                } else {
                    const bool already_emitted = !merged.empty() && merged.back() == deltas[d].row;
                    if (in_list || already_emitted) {
                        return broken_mirror("R[" + std::to_string(p) + "] already has row " +
                                             std::to_string(deltas[d].row));
                    }
                    merged.push_back(deltas[d].row);
                }
                ++d;
            } else {
                merged.push_back(list[i++]);
            }
        }
        list.swap(merged);
        g = e;
    }
    return {};
}

Status nearest_index_apply_deltas(ActiveState& state, std::vector<NearestDelta>& deltas) {
    return merge_deltas(state.posting_count(), deltas,
                        [&](PostingId p) -> auto& { return state.postings[p].nearest_of; });
}

Status nearest_index_apply_deltas(SplitStage& stage, std::vector<NearestDelta>& deltas) {
    return merge_deltas(stage.posting_count(), deltas,
                        [&](PostingId p) -> auto& { return stage.edit(p).nearest_of; });
}

Status nearest_index_rebuild(ActiveState& state) {
    const std::size_t k = state.posting_count();
    const std::size_t n = state.row_count();
    if (state.rows.size() != n) {
        return broken_mirror("state.rows size does not match row_count()");
    }
    for (std::size_t r = 0; r < n; ++r) {
        if (state.rows[r].nearest >= k) {
            return broken_mirror("row " + std::to_string(r) + " has out-of-range nearest " +
                                 std::to_string(state.rows[r].nearest));
        }
    }
    for (Posting& post : state.postings) {
        post.nearest_of.clear();
    }
    for (std::size_t r = 0; r < n; ++r) {
        state.postings[state.rows[r].nearest].nearest_of.push_back(static_cast<RowId>(r));
    }
    return {};
}

Status nearest_index_check(const ActiveState& state) {
    const std::size_t k = state.posting_count();
    const std::size_t n = state.row_count();
    if (state.rows.size() != n) {
        return broken_mirror("state.rows size does not match row_count()");
    }

    std::size_t total = 0;
    for (std::size_t p = 0; p < k; ++p) {
        const auto& list = state.postings[p].nearest_of;
        for (std::size_t i = 0; i < list.size(); ++i) {
            const RowId r = list[i];
            if (r >= n) {
                return broken_mirror("R[" + std::to_string(p) + "] holds out-of-range row " +
                                     std::to_string(r));
            }
            if (i > 0 && !(list[i - 1] < r)) {
                return broken_mirror("R[" + std::to_string(p) + "] is not strictly sorted at row " +
                                     std::to_string(r));
            }
            if (state.rows[r].nearest != static_cast<PostingId>(p)) {
                return broken_mirror("R[" + std::to_string(p) + "] contains row " +
                                     std::to_string(r) + " whose nearest is " +
                                     std::to_string(state.rows[r].nearest));
            }
        }
        total += list.size();
    }
    if (total != n) {
        return broken_mirror("total R entries (" + std::to_string(total) + ") != row_count (" +
                             std::to_string(n) + ")");
    }
    return {};
}

} // namespace vdb::inplace
