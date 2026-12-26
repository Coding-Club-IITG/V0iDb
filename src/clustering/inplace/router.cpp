#include "router.hpp"

#include "centroid_distance.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace vdb::inplace {
namespace {

bool scored_less(const Scored& a, const Scored& b) noexcept {
    return closer(a.distance, a.posting, b.distance, b.posting);
}

bool valid_centroids(const CentroidBlock& block) noexcept {
    return block.rows > 0 && block.dimension > 0 && block.dimension <= max_dimension &&
           block.stride == (block.dimension + dimension_multiple - 1) / dimension_multiple *
                               dimension_multiple &&
           block.data.size() % block.stride == 0 && block.data.size() / block.stride == block.rows;
}

} // namespace

void add_work(Counters& total, const Counters& work) noexcept {
    total.scan_distances += work.scan_distances;
    total.centroid_distances += work.centroid_distances;
    total.pages_touched += work.pages_touched;
    total.vectors_scanned += work.vectors_scanned;
    total.postings_scanned += work.postings_scanned;
    total.repair_candidates += work.repair_candidates;
    total.boundary_checks += work.boundary_checks;
    total.boundary_misses += work.boundary_misses;
    total.retained_candidates_exhausted += work.retained_candidates_exhausted;
}

Status prepare_scratch(RoutingView view, const RoutingOptions& options,
                       std::span<RoutingScratch> slots) {
    const auto h = view.hierarchy.view();
    if (view.posting_count == 0 || view.hierarchy.root >= view.hierarchy.nodes.size() ||
        h.levels.empty() || h.levels.front().centroids.rows != view.posting_count ||
        h.levels.back().centroids.rows != 1 ||
        view.hierarchy.nodes[view.hierarchy.root].level != h.levels.size() - 1) {
        return {StatusCode::internal, "missing or inconsistent routing hierarchy"};
    }
    // Check the descriptors once per dispatch. Local descent checks only the
    // edges it visits, so a narrow beam never has to scan the whole tree.
    for (const auto& level : h.levels) {
        if (!valid_centroids(level.centroids) ||
            level.centroids.dimension != h.levels.front().centroids.dimension) {
            return {StatusCode::internal, "invalid routing centroid block"};
        }
    }
    if (options.mode == RoutingMode::beam && options.beam == 0) {
        return {StatusCode::invalid_argument, "zero routing beam"};
    }
    std::size_t bytes = 0;
#ifdef VDB_INPLACE_HAS_ROUTING
    if (options.mode == RoutingMode::beam && view.posting_count > 1) {
        const auto size = routing::scratch_bytes(h, options.beam);
        if (!size.ok()) {
            return size.status();
        }
        bytes = size.value();
    }
#endif
    for (auto& slot : slots) {
        slot.query.resize(h.levels.front().centroids.stride);
        slot.bytes.resize(bytes);
        slot.counters = {};
    }
    return {};
}

Status validate_route(std::span<const routing::Candidate> candidates, std::size_t posting_count) {
    if (candidates.empty() || candidates.size() > posting_count) {
        return {StatusCode::internal, "invalid routing candidate count"};
    }
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const auto& c = candidates[i];
        if (c.posting >= posting_count || !std::isfinite(c.distance) || c.distance < 0 ||
            (i && scored_less(c, candidates[i - 1]))) {
            return {StatusCode::internal, "invalid or unsorted routing candidate"};
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (candidates[j].posting == c.posting) {
                return {StatusCode::internal, "duplicate routing candidate"};
            }
        }
    }
    return {};
}

Status route_row(RoutingView view, VectorView input, const RoutingOptions& options,
                 RoutingScratch& slot, RouteResult& result) {
    auto& out = result.candidates;
    out.clear();
    const auto h = view.hierarchy.view();
    if (h.levels.empty() || view.posting_count == 0 ||
        !valid_centroids(h.levels.front().centroids)) {
        return {StatusCode::internal, "cannot route without postings"};
    }
    if (options.mode == RoutingMode::beam && options.beam == 0) {
        return {StatusCode::invalid_argument, "zero routing beam"};
    }
    const auto& leaves = h.levels.front().centroids;
    if (input.size() != leaves.dimension || slot.query.size() != leaves.stride ||
        leaves.rows != view.posting_count) {
        return {StatusCode::invalid_argument, "routing query or workspace shape mismatch"};
    }
    auto tail = std::copy(input.begin(), input.end(), slot.query.begin());
    std::fill(tail, slot.query.end(), std::uint8_t{0});
    if (options.mode == RoutingMode::exhaustive || view.posting_count == 1) {
        out.reserve(leaves.rows);
        for (std::size_t p = 0; p < leaves.rows; ++p) {
            const auto* center = leaves.data.data() + p * leaves.stride;
            const float d = l2sq_u8_f32(slot.query.data(), center, leaves.stride);
            ++slot.counters.centroid_distances;
            if (!std::isfinite(d) || d < 0) {
                out.clear();
                return {StatusCode::internal, "invalid centroid distance"};
            }
            out.push_back({static_cast<PostingId>(p), d});
        }
        std::sort(out.begin(), out.end(), scored_less);
        return {};
    }
#ifdef VDB_INPLACE_HAS_ROUTING
    out.resize(options.beam);
    const auto count =
        routing::descend(h, slot.query, options.beam, out, slot.bytes, slot.counters);
    if (!count.ok()) {
        out.clear();
        return count.status();
    }
    if (count.value() > out.size()) {
        out.clear();
        return {StatusCode::internal, "routing output exceeds beam"};
    }
    out.resize(count.value());
#else
    beam_descend(h, slot.query.data(), options.beam, out, slot.counters);
#endif
    auto status = validate_route(out, view.posting_count);
    if (!status.ok()) {
        out.clear();
    }
    return status;
}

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
        out.reserve(ids.size());
        for (NodeId id : ids) {
            const auto* center = block.data.data() + std::size_t{id} * block.stride;
            const auto distance = l2sq_u8_f32(x, center, block.stride);
            ++counters.centroid_distances;
            if (!std::isfinite(distance)) {
                out.clear();
                return;
            }
            out.push_back({id, distance});
        }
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
                if (csr.offsets.size() != block.rows + 1 || csr.offsets[n] > csr.offsets[n + 1] ||
                    csr.offsets[n + 1] > csr.entries.size()) {
                    out.clear();
                    return;
                }
                for (auto i = csr.offsets[n]; i < csr.offsets[n + 1]; ++i) {
                    const auto child = csr.entries[i];
                    if (child >= h.levels[l - 1].centroids.rows) {
                        out.clear();
                        return;
                    }
                    ids.push_back(child);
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
