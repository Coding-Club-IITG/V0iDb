#include "repair.hpp"

#include "fixed_arena.hpp"
#include "vdb/distance.hpp"
#include "vdb/routing.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace vdb::inplace {
namespace {

struct NearestChange {
    RowId row = 0;
    PostingId new_nearest = invalid_posting;
    CentroidDistance new_d1_sq = 0.0F;
};

struct CandidateDelta {
    std::vector<OverlapEntry> add_left;
    std::vector<OverlapEntry> add_right;
    std::vector<std::pair<PostingId, RowId>> removals;
    std::vector<NearestChange> nearest_changes;
    Counters counters;
};

struct RescoredRow {
    RowId row = 0;
    PostingId new_nearest = invalid_posting;
    CentroidDistance new_d1_sq = 0.0F;
    std::vector<RowOverlapEntry> new_overlaps;
};

float overlap_sq_factor() noexcept {
    const float scale = 1.0F + Baseline::overlap_tolerance;
    return scale * scale;
}

// Packs the two new split child centroids into a contiguous 2-row buffer.
std::vector<float> pack_split_centroids(const MutableSegmentState& state,
                                        const SplitResult& split) {
    std::vector<float> pair(std::size_t{2} * state.stride, 0.0F);
    const auto left = state.centroids.row(split.left_id);
    const auto right = state.centroids.row(split.right_id);
    for (std::uint32_t d = 0; d < state.dimension; ++d) {
        pair[d] = left[d];
        pair[state.stride + d] = right[d];
    }
    return pair;
}

void remove_posting_overlaps(PostingSlot& slot, std::vector<RowId>& to_remove) {
    if (to_remove.empty() || slot.overlap_rows.empty()) {
        return;
    }
    std::sort(to_remove.begin(), to_remove.end());
    to_remove.erase(std::unique(to_remove.begin(), to_remove.end()), to_remove.end());

    std::size_t out = 0;
    for (std::size_t i = 0; i < slot.overlap_rows.size(); ++i) {
        if (!std::binary_search(to_remove.begin(), to_remove.end(), slot.overlap_rows[i])) {
            slot.overlap_rows[out] = slot.overlap_rows[i];
            slot.overlap_distances[out] = slot.overlap_distances[i];
            ++out;
        }
    }
    slot.overlap_rows.resize(out);
    slot.overlap_distances.resize(out);
}

void add_posting_overlaps(PostingSlot& slot, const std::vector<OverlapEntry>& additions) {
    if (additions.empty()) {
        return;
    }
    std::vector<OverlapEntry> merged;
    merged.reserve(slot.overlap_rows.size() + additions.size());
    for (std::size_t i = 0; i < slot.overlap_rows.size(); ++i) {
        merged.push_back(OverlapEntry{slot.overlap_rows[i], slot.overlap_distances[i]});
    }
    merged.insert(merged.end(), additions.begin(), additions.end());

    // Keep entries sorted by RowId; if a row appears twice, keep the newer distance.
    std::stable_sort(merged.begin(), merged.end(),
                     [](const OverlapEntry& a, const OverlapEntry& b) { return a.row < b.row; });

    slot.overlap_rows.clear();
    slot.overlap_distances.clear();
    slot.overlap_rows.reserve(merged.size());
    slot.overlap_distances.reserve(merged.size());
    for (const auto& entry : merged) {
        if (!slot.overlap_rows.empty() && slot.overlap_rows.back() == entry.row) {
            slot.overlap_distances.back() = entry.distance;
        } else {
            slot.overlap_rows.push_back(entry.row);
            slot.overlap_distances.push_back(entry.distance);
        }
    }
}

void remove_row_overlap(std::vector<RowOverlapEntry>& entries, PostingId posting) {
    entries.erase(std::remove_if(entries.begin(), entries.end(),
                                 [posting](const RowOverlapEntry& entry) {
                                     return entry.posting == posting;
                                 }),
                  entries.end());
}

void set_row_overlap(std::vector<RowOverlapEntry>& entries, RowOverlapEntry target) {
    for (auto& entry : entries) {
        if (entry.posting == target.posting) {
            entry.distance = target.distance;
            return;
        }
    }
    entries.push_back(target);
}

// Rescores rows whose previous nearest centroid was split (or that belonged to the split posting).
Status rescore_invalidated(std::span<const RowId> rows, MutableSegmentState& state,
                           ExecutionContext& exec, Counters& counters) {
    if (rows.empty()) {
        return {};
    }

    const auto k = state.postings.size();
    const auto all_centroids = state.centroids.view();
    const auto hierarchy = state.hierarchy.view();
    const bool use_exact = state.exact_rescore || hierarchy.levels.empty();

    std::size_t beam = 0;
    std::size_t scratch_size = 0;
    if (!use_exact) {
        beam = std::min(k, std::max<std::size_t>(state.rescore_beam, Baseline::assignment_probes));
        const auto bytes_or = routing::scratch_bytes(hierarchy, beam);
        if (!bytes_or.ok()) {
            return bytes_or.status();
        }
        scratch_size = bytes_or.value();
    }

    std::vector<RescoredRow> rescored(rows.size());
    std::vector<Counters> local_counters(rows.size());
    const float factor = overlap_sq_factor();

    const auto parallel_status = exec.foreground.parallel_for(
        rows.size(), /*grain=*/1, [&](std::size_t begin, std::size_t end, std::size_t) -> Status {
            if (use_exact) {
                std::vector<CentroidDistance> distances(k, 0.0F);
                for (std::size_t i = begin; i < end; ++i) {
                    const RowId row = rows[i];
                    const auto vector = state.vectors->at(row);
                    if (!vector.ok()) {
                        return vector.status();
                    }
                    const auto status = distance::l2_one_to_many(vector.value(), all_centroids,
                                                                 distances, local_counters[i]);
                    if (!status.ok()) {
                        return status;
                    }
                    PostingId best_posting = 0;
                    float best_distance = distances[0];
                    for (std::size_t p = 1; p < k; ++p) {
                        if (distances[p] < best_distance) {
                            best_distance = distances[p];
                            best_posting = static_cast<PostingId>(p);
                        }
                    }
                    auto& out = rescored[i];
                    out.row = row;
                    out.new_nearest = best_posting;
                    out.new_d1_sq = best_distance;
                    const PostingId owner = state.routing.owner[row];
                    const float tau_sq = factor * best_distance;
                    for (std::size_t p = 0; p < k; ++p) {
                        if (static_cast<PostingId>(p) != owner && distances[p] <= tau_sq) {
                            out.new_overlaps.push_back(
                                RowOverlapEntry{static_cast<PostingId>(p), distances[p]});
                        }
                    }
                }
                return {};
            }

            std::vector<routing::Candidate> candidates(beam);
            FixedArena arena(scratch_size + block_alignment);
            for (std::size_t i = begin; i < end; ++i) {
                const RowId row = rows[i];
                const auto vector = state.vectors->at(row);
                if (!vector.ok()) {
                    return vector.status();
                }
                arena.reset();
                const auto scratch = arena.allocate(scratch_size, block_alignment);
                if (!scratch.ok()) {
                    return scratch.status();
                }
                const auto found_or = routing::descend(hierarchy, vector.value(), beam, candidates,
                                                       scratch.value(), local_counters[i]);
                if (!found_or.ok()) {
                    return found_or.status();
                }
                const auto found = found_or.value();
                if (found == 0) {
                    return {StatusCode::internal, "routing::descend returned no candidates"};
                }
                auto& out = rescored[i];
                out.row = row;
                out.new_nearest = candidates[0].posting;
                out.new_d1_sq = candidates[0].distance;
                const PostingId owner = state.routing.owner[row];
                const float tau_sq = factor * out.new_d1_sq;
                for (std::size_t j = 0; j < found && candidates[j].distance <= tau_sq; ++j) {
                    if (candidates[j].posting != owner) {
                        out.new_overlaps.push_back(
                            RowOverlapEntry{candidates[j].posting, candidates[j].distance});
                    }
                }
                std::sort(out.new_overlaps.begin(), out.new_overlaps.end(),
                          [](const RowOverlapEntry& a, const RowOverlapEntry& b) {
                              return a.posting < b.posting;
                          });
            }
            return {};
        });
    if (!parallel_status.ok()) {
        return parallel_status;
    }

    // Commit in deterministic row order.
    std::vector<std::vector<RowId>> removals(k);
    std::vector<std::vector<OverlapEntry>> additions(k);

    for (std::size_t i = 0; i < rescored.size(); ++i) {
        add_counters(counters, local_counters[i]);
        auto& result = rescored[i];
        const RowId row = result.row;

        for (const auto& old_overlap : state.routing.overlaps[row]) {
            removals[old_overlap.posting].push_back(row);
        }
        for (const auto& new_overlap : result.new_overlaps) {
            additions[new_overlap.posting].push_back(OverlapEntry{row, new_overlap.distance});
        }

        state.routing.nearest[row] = result.new_nearest;
        state.routing.d1_sq[row] = result.new_d1_sq;
        state.routing.overlaps[row] = std::move(result.new_overlaps);
        state.nearest_index.set(row, result.new_nearest);
    }

    for (std::size_t p = 0; p < k; ++p) {
        remove_posting_overlaps(state.postings[p], removals[p]);
        add_posting_overlaps(state.postings[p], additions[p]);
    }
    return {};
}

} // namespace

StatusOr<std::vector<PostingId>> filter_candidate_postings(const MutableSegmentState& state,
                                                           const SplitResult& split,
                                                           Counters& counters) {
    const auto k = state.postings.size();
    const auto two_centroids = pack_split_centroids(state, split);
    const CentroidBlock two_block{two_centroids, 2, state.dimension, state.stride};
    std::vector<CentroidDistance> distances(k * 2, 0.0F);
    const auto status =
        distance::l2_many_to_many(state.centroids.view(), two_block, distances, counters);
    if (!status.ok()) {
        return status;
    }

    // By triangle inequality, a posting p can only be affected if min(da, db) <= (2 + delta) * R_p.
    const double factor = 2.0 + static_cast<double>(Baseline::overlap_tolerance);
    std::vector<PostingId> candidates;
    candidates.reserve(k);
    for (std::size_t p = 0; p < k; ++p) {
        if (p == split.left_id || p == split.right_id) {
            continue;
        }
        const double min_sq = std::min<double>(distances[2 * p], distances[2 * p + 1]);
        const double min_distance = std::sqrt(std::max(0.0, min_sq));
        const double bound = factor * static_cast<double>(state.postings[p].radius) * 1.00001 + 1e-5;
        if (min_distance <= bound) {
            candidates.push_back(static_cast<PostingId>(p));
        }
    }

    counters.repair_candidates += candidates.size();
    return candidates;
}

Status repair_after_split(MutableSegmentState& state, const SplitResult& split,
                          ExecutionContext& exec, Counters& counters) {
    if (state.vectors == nullptr || state.postings.empty()) {
        return {StatusCode::failed_precondition, "segment state is not initialized"};
    }

    // Collect invalidated rows before mutating nearest_index:
    // every row whose nearest was old_id, plus all rows that belonged to old_id.
    std::vector<RowId> invalidated;
    const auto old_nearest_rows = state.nearest_index.rows_for(split.old_id);
    invalidated.reserve(old_nearest_rows.size() + split.old_owned_rows.size());
    invalidated.insert(invalidated.end(), old_nearest_rows.begin(), old_nearest_rows.end());
    invalidated.insert(invalidated.end(), split.old_owned_rows.begin(), split.old_owned_rows.end());
    std::sort(invalidated.begin(), invalidated.end());
    invalidated.erase(std::unique(invalidated.begin(), invalidated.end()), invalidated.end());

    // Stage 1: find nearby postings that might need overlap updates.
    const auto candidates_or = filter_candidate_postings(state, split, counters);
    if (!candidates_or.ok()) {
        return candidates_or.status();
    }
    const auto& candidates = candidates_or.value();

    // Stage 2: fast-path check surviving rows in candidate postings against the two new centroids.
    std::vector<CandidateDelta> deltas(candidates.size());
    if (!candidates.empty()) {
        const auto two_centroids = pack_split_centroids(state, split);
        const CentroidBlock two_block{two_centroids, 2, state.dimension, state.stride};
        const float factor = overlap_sq_factor();

        const auto parallel_status = exec.foreground.parallel_for(
            candidates.size(), /*grain=*/1,
            [&](std::size_t begin, std::size_t end, std::size_t) -> Status {
                std::array<CentroidDistance, 2> pair_distances{0.0F, 0.0F};
                for (std::size_t i = begin; i < end; ++i) {
                    const PostingId posting = candidates[i];
                    auto& delta = deltas[i];

                    for (const auto row : state.postings[posting].owned) {
                        if (state.routing.nearest[row] == split.old_id) {
                            continue; // Rescored in Stage 4 below.
                        }
                        const auto vector = state.vectors->at(row);
                        if (!vector.ok()) {
                            return vector.status();
                        }
                        const auto status = distance::l2_one_to_many(
                            vector.value(), two_block, pair_distances, delta.counters);
                        if (!status.ok()) {
                            return status;
                        }

                        // Check if either split child is now closer than the current nearest.
                        const PostingId old_nearest = state.routing.nearest[row];
                        const float old_d1 = state.routing.d1_sq[row];
                        PostingId best_posting = old_nearest;
                        float best_distance = old_d1;

                        if (pair_distances[0] < best_distance ||
                            (pair_distances[0] == best_distance && split.left_id < best_posting)) {
                            best_distance = pair_distances[0];
                            best_posting = split.left_id;
                        }
                        if (pair_distances[1] < best_distance ||
                            (pair_distances[1] == best_distance && split.right_id < best_posting)) {
                            best_distance = pair_distances[1];
                            best_posting = split.right_id;
                        }

                        const float tau_sq = factor * best_distance;
                        // Drop any existing overlap that no longer passes the tightened threshold.
                        for (const auto& entry : state.routing.overlaps[row]) {
                            if (entry.posting != split.old_id && entry.distance > tau_sq) {
                                delta.removals.emplace_back(entry.posting, row);
                            }
                        }
                        // Add left/right as overlaps if close enough (and not the row's owner).
                        const PostingId owner = state.routing.owner[row];
                        if (split.left_id != owner && pair_distances[0] <= tau_sq) {
                            delta.add_left.push_back(OverlapEntry{row, pair_distances[0]});
                        }
                        if (split.right_id != owner && pair_distances[1] <= tau_sq) {
                            delta.add_right.push_back(OverlapEntry{row, pair_distances[1]});
                        }
                        if (best_posting != old_nearest || best_distance != old_d1) {
                            delta.nearest_changes.push_back(
                                NearestChange{row, best_posting, best_distance});
                        }
                    }
                }
                return {};
            });
        if (!parallel_status.ok()) {
            return parallel_status;
        }
    }

    // Stage 3: commit Stage 2 updates in candidate order.
    const auto k = state.postings.size();
    std::vector<std::vector<RowId>> removals(k);
    std::vector<OverlapEntry> left_additions;
    std::vector<OverlapEntry> right_additions;

    for (const auto& delta : deltas) {
        add_counters(counters, delta.counters);
        for (const auto& [posting, row] : delta.removals) {
            removals[posting].push_back(row);
            remove_row_overlap(state.routing.overlaps[row], posting);
        }
        for (const auto& entry : delta.add_left) {
            left_additions.push_back(entry);
            set_row_overlap(state.routing.overlaps[entry.row],
                            RowOverlapEntry{split.left_id, entry.distance});
        }
        for (const auto& entry : delta.add_right) {
            right_additions.push_back(entry);
            set_row_overlap(state.routing.overlaps[entry.row],
                            RowOverlapEntry{split.right_id, entry.distance});
        }
        for (const auto& change : delta.nearest_changes) {
            state.routing.nearest[change.row] = change.new_nearest;
            state.routing.d1_sq[change.row] = change.new_d1_sq;
            state.nearest_index.set(change.row, change.new_nearest);
        }
    }

    for (std::size_t p = 0; p < k; ++p) {
        remove_posting_overlaps(state.postings[p], removals[p]);
    }
    add_posting_overlaps(state.postings[split.left_id], left_additions);
    add_posting_overlaps(state.postings[split.right_id], right_additions);

    // Stage 4: rescore invalidated rows and commit their new overlaps.
    return rescore_invalidated(invalidated, state, exec, counters);
}

} // namespace vdb::inplace
