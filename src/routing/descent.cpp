#include "vdb/routing.hpp"

#include "vdb/distance.hpp"
#include "vdb/types.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>

namespace vdb::routing {
namespace {

constexpr std::size_t kGatherTile = 256;

[[nodiscard]] constexpr std::size_t align_up(std::size_t value, std::size_t alignment) noexcept {
    return (value + alignment - 1U) & ~(alignment - 1U);
}

struct CsrBounds {
    std::size_t row_count = 0;
    std::size_t child_limit = 0;
};

[[nodiscard]] bool is_valid_csr(const CsrView<NodeId>& csr, const CsrBounds& bounds) noexcept {
    if (csr.offsets.size() != bounds.row_count + 1U || csr.offsets.front() != 0U ||
        csr.offsets.back() != csr.entries.size()) {
        return false;
    }
    for (std::size_t i = 0; i < bounds.row_count; ++i) {
        if (csr.offsets[i] > csr.offsets[i + 1U]) {
            return false;
        }
    }
    for (const NodeId id : csr.entries) {
        if (id >= bounds.child_limit) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] Status validate_hierarchy(const HierarchyView& hierarchy) {
    if (hierarchy.levels.empty()) {
        return Status{};
    }

    const std::uint32_t dim = hierarchy.levels.front().centroids.dimension;
    const std::uint32_t stride = hierarchy.levels.front().centroids.stride;
    if (dim == 0U || stride < dim || (stride % dimension_multiple) != 0U) {
        return Status{StatusCode::invalid_argument, "hierarchy has invalid dimension or stride"};
    }

    for (std::size_t l = 0; l < hierarchy.levels.size(); ++l) {
        const auto& level = hierarchy.levels[l];
        const auto& c = level.centroids;
        if (c.rows == 0U || c.dimension != dim || c.stride != stride) {
            return Status{StatusCode::invalid_argument, "inconsistent hierarchy level shape"};
        }
        if (c.rows > std::numeric_limits<std::size_t>::max() / stride ||
            c.data.size() < c.rows * static_cast<std::size_t>(stride)) {
            return Status{StatusCode::invalid_argument, "hierarchy centroid buffer too small"};
        }
        if (l > 0U) {
            const CsrBounds bounds{c.rows, hierarchy.levels[l - 1U].centroids.rows};
            if (!is_valid_csr(level.owned_children, bounds) ||
                !is_valid_csr(level.overlap_children, bounds)) {
                return Status{StatusCode::invalid_argument, "invalid hierarchy child CSR"};
            }
        }
    }
    return Status{};
}

struct ScratchLayout {
    std::size_t distances_offset = 0;
    std::size_t candidates_offset = 0;
    std::size_t parents_offset = 0;
    std::size_t visited_offset = 0;
    std::size_t gather_offset = 0;
    std::size_t total_bytes = 0;
    std::size_t max_nodes = 0;
    std::size_t gather_rows = 0;
    std::uint32_t stride = 0;
};

[[nodiscard]] ScratchLayout compute_layout(const HierarchyView& hierarchy,
                                           std::size_t beam) noexcept {
    ScratchLayout layout;
    if (hierarchy.levels.empty()) {
        return layout;
    }

    layout.stride = hierarchy.levels.front().centroids.stride;
    for (const auto& level : hierarchy.levels) {
        layout.max_nodes = std::max(layout.max_nodes, level.centroids.rows);
    }

    const std::size_t visited_words = (layout.max_nodes + 63U) / 64U;
    layout.gather_rows = std::min(layout.max_nodes, kGatherTile);

    std::size_t offset = 0;
    layout.distances_offset = offset;
    offset = align_up(offset + layout.max_nodes * sizeof(CentroidDistance), block_alignment);

    layout.candidates_offset = offset;
    offset = align_up(offset + layout.max_nodes * sizeof(Candidate), block_alignment);

    layout.parents_offset = offset;
    offset = align_up(offset + beam * sizeof(Candidate), block_alignment);

    layout.visited_offset = offset;
    offset = align_up(offset + visited_words * sizeof(std::uint64_t), block_alignment);

    layout.gather_offset = offset;
    offset = align_up(offset + layout.gather_rows * layout.stride * sizeof(float), block_alignment);

    layout.total_bytes = offset;
    return layout;
}

[[nodiscard]] constexpr bool candidate_less(const Candidate& a, const Candidate& b) noexcept {
    return a.distance < b.distance || (a.distance == b.distance && a.posting < b.posting);
}

struct GatherScratch {
    std::span<CentroidDistance> distances;
    std::span<float> gather_buf;
    std::size_t gather_rows = 0;
};

void score_gathered(VectorView query, const CentroidBlock& level_centroids,
                    std::span<Candidate> candidates, GatherScratch& gs, Counters& counters,
                    Status& status) noexcept {
    const std::uint32_t stride = level_centroids.stride;
    const std::uint32_t dim = level_centroids.dimension;

    for (std::size_t base = 0; base < candidates.size(); base += gs.gather_rows) {
        const std::size_t count = std::min(gs.gather_rows, candidates.size() - base);
        for (std::size_t i = 0; i < count; ++i) {
            const float* src = level_centroids.data.data() +
                               static_cast<std::size_t>(candidates[base + i].posting) * stride;
            std::memcpy(gs.gather_buf.data() + i * stride, src, stride * sizeof(float));
        }

        const CentroidBlock block{
            .data = std::span<const float>(gs.gather_buf.data(), count * stride),
            .rows = count,
            .dimension = dim,
            .stride = stride,
        };
        status = distance::l2_one_to_many(query, block, gs.distances.subspan(0, count), counters);
        if (!status.ok()) {
            return;
        }
        for (std::size_t i = 0; i < count; ++i) {
            candidates[base + i].distance = gs.distances[i];
        }
    }
}

} // namespace

StatusOr<std::size_t> scratch_bytes(const HierarchyView& hierarchy, std::size_t beam) {
    if (beam == 0U) {
        return Status{StatusCode::invalid_argument, "beam must be positive"};
    }
    if (const Status s = validate_hierarchy(hierarchy); !s.ok()) {
        return s;
    }
    return compute_layout(hierarchy, beam).total_bytes;
}

StatusOr<std::size_t> descend(const HierarchyView& hierarchy, VectorView query, std::size_t beam,
                              std::span<Candidate> out, std::span<std::byte> scratch,
                              Counters& counters) {
    if (beam == 0U) {
        return Status{StatusCode::invalid_argument, "beam must be positive"};
    }
    if (out.size() < beam) {
        return Status{StatusCode::invalid_argument, "output buffer smaller than beam"};
    }
    if (const Status s = validate_hierarchy(hierarchy); !s.ok()) {
        return s;
    }
    if (hierarchy.levels.empty()) {
        return std::size_t{0};
    }

    const ScratchLayout layout = compute_layout(hierarchy, beam);
    if (query.size() != layout.stride) {
        return Status{StatusCode::invalid_argument, "query size does not match hierarchy stride"};
    }
    if (scratch.size() < layout.total_bytes ||
        (reinterpret_cast<std::uintptr_t>(scratch.data()) % block_alignment) != 0U) {
        return Status{StatusCode::invalid_argument, "scratch buffer undersized or unaligned"};
    }

    auto* distances_ptr =
        reinterpret_cast<CentroidDistance*>(scratch.data() + layout.distances_offset);
    auto* candidates_ptr = reinterpret_cast<Candidate*>(scratch.data() + layout.candidates_offset);
    auto* parents_ptr = reinterpret_cast<Candidate*>(scratch.data() + layout.parents_offset);
    auto* visited_ptr = reinterpret_cast<std::uint64_t*>(scratch.data() + layout.visited_offset);
    auto* gather_ptr = reinterpret_cast<float*>(scratch.data() + layout.gather_offset);

    std::span<CentroidDistance> distances(distances_ptr, layout.max_nodes);
    std::span<Candidate> candidates(candidates_ptr, layout.max_nodes);
    std::span<Candidate> parents(parents_ptr, beam);
    std::span<float> gather_buf(gather_ptr, layout.gather_rows * layout.stride);

    // Score the top level directly without copying centroids.
    const std::size_t top_idx = hierarchy.levels.size() - 1U;
    const auto& top_level = hierarchy.levels[top_idx];
    const std::size_t top_rows = top_level.centroids.rows;

    if (const Status s = distance::l2_one_to_many(query, top_level.centroids,
                                                  distances.subspan(0, top_rows), counters);
        !s.ok()) {
        return s;
    }
    for (std::size_t i = 0; i < top_rows; ++i) {
        candidates[i] = Candidate{static_cast<PostingId>(i), distances[i]};
    }

    std::size_t survivor_count = std::min(beam, top_rows);
    std::partial_sort(candidates_ptr, candidates_ptr + survivor_count, candidates_ptr + top_rows,
                      candidate_less);

    if (top_idx == 0U) {
        std::copy_n(candidates_ptr, survivor_count, out.data());
        return survivor_count;
    }
    std::copy_n(candidates_ptr, survivor_count, parents_ptr);

    // Descend level by level, deduplicating children expanded via routing overlap.
    for (std::size_t level_idx = top_idx; level_idx > 0U; --level_idx) {
        const auto& parent_level = hierarchy.levels[level_idx];
        const auto& child_level = hierarchy.levels[level_idx - 1U];
        const std::size_t child_count = child_level.centroids.rows;
        const std::size_t visited_words = (child_count + 63U) / 64U;
        std::fill_n(visited_ptr, visited_words, std::uint64_t{0});

        std::size_t unique_count = 0;
        auto push_children = [&](const CsrView<NodeId>& csr, NodeId parent_id) {
            const std::uint64_t begin = csr.offsets[parent_id];
            const std::uint64_t end = csr.offsets[parent_id + 1U];
            for (std::uint64_t pos = begin; pos < end; ++pos) {
                const NodeId child = csr.entries[pos];
                const std::size_t word = child >> 6U;
                const std::uint64_t mask = std::uint64_t{1} << (child & 63U);
                if ((visited_ptr[word] & mask) == 0U) {
                    visited_ptr[word] |= mask;
                    candidates_ptr[unique_count++] = Candidate{child, 0.0F};
                }
            }
        };

        for (std::size_t p = 0; p < survivor_count; ++p) {
            const NodeId parent_id = parents[p].posting;
            push_children(parent_level.owned_children, parent_id);
            push_children(parent_level.overlap_children, parent_id);
        }

        if (unique_count == 0U) {
            return std::size_t{0};
        }

        Status score_status{};
        GatherScratch gs{distances, gather_buf, layout.gather_rows};
        score_gathered(query, child_level.centroids, candidates.subspan(0, unique_count), gs,
                       counters, score_status);
        if (!score_status.ok()) {
            return score_status;
        }

        survivor_count = std::min(beam, unique_count);
        std::partial_sort(candidates_ptr, candidates_ptr + survivor_count,
                          candidates_ptr + unique_count, candidate_less);

        if (level_idx == 1U) {
            std::copy_n(candidates_ptr, survivor_count, out.data());
            return survivor_count;
        }
        std::copy_n(candidates_ptr, survivor_count, parents_ptr);
    }

    return std::size_t{0};
}

} // namespace vdb::routing
