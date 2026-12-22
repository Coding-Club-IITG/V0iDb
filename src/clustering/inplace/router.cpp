#include "router.hpp"

#include "centroid_distance.hpp"

#include <algorithm>
#include <utility>

namespace vdb::inplace {
namespace {

bool scored_less(const Scored& a, const Scored& b) noexcept {
    return closer(a.distance, a.posting, b.distance, b.posting);
}

} // namespace

void route(const ActiveState& state, const std::uint8_t* x, const RoutingOptions& options,
           std::vector<Scored>& out, Counters& counters) {
    out.clear();
    if (options.mode == RoutingMode::exhaustive || state.hierarchy.root == invalid_node) {
        const std::size_t k = state.posting_count();
        out.reserve(k);
        for (std::size_t p = 0; p < k; ++p) {
            out.push_back({static_cast<PostingId>(p),
                           l2sq_u8_f32(x, state.postings[p].centroid.data(), state.stride())});
        }
        counters.centroid_distances += k;
        std::sort(out.begin(), out.end(), scored_less);
        return;
    }
    beam_descend(state.hierarchy.view(), x, options.beam, out, counters);
}

void beam_descend(const routing::HierarchyView& h, const std::uint8_t* x, std::size_t beam,
                  std::vector<Scored>& out, Counters& counters) {
    out.clear();
    if (h.levels.empty() || beam == 0) {
        return;
    }
    std::vector<NodeId> ids;
    ids.reserve(h.levels.back().centroids.rows);
    for (NodeId i = 0; i < h.levels.back().centroids.rows; ++i) {
        ids.push_back(i);
    }
    for (std::size_t l = h.levels.size(); l-- > 0;) {
        const auto& level = h.levels[l];
        const auto& block = level.centroids;
        out.clear();
        for (NodeId id : ids) {
            const auto* center = block.data.data() + std::size_t{id} * block.stride;
            out.push_back({id, l2sq_u8_f32(x, center, block.stride)});
        }
        counters.centroid_distances += ids.size();
        std::sort(out.begin(), out.end(), scored_less);
        if (out.size() > beam) {
            out.resize(beam);
        }
        if (l == 0) {
            return;
        }
        ids.clear();
        for (const auto& parent : out) {
            const std::size_t n = parent.posting;
            for (auto csr : {level.owned_children, level.overlap_children}) {
                for (auto i = csr.offsets[n]; i < csr.offsets[n + 1]; ++i) {
                    ids.push_back(csr.entries[i]);
                }
            }
        }
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    }
}

void ensure_candidate(const ActiveState& state, const std::uint8_t* x, PostingId p,
                      std::vector<Scored>& candidates, Counters& counters) {
    for (const Scored& s : candidates) {
        if (s.posting == p) {
            return;
        }
    }
    const Scored add{p, l2sq_u8_f32(x, state.postings[p].centroid.data(), state.stride())};
    counters.centroid_distances += 1;
    candidates.insert(std::upper_bound(candidates.begin(), candidates.end(), add, scored_less),
                      add);
}

} // namespace vdb::inplace
