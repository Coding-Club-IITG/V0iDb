#include "centroid_index.hpp"

#include "vdb/distance.hpp"
#include "vdb/types.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

namespace vdb::routing {
namespace {

constexpr std::size_t kGatherTile = 256;

[[nodiscard]] constexpr std::size_t align_up(std::size_t value, std::size_t alignment) noexcept {
    return (value + alignment - 1U) & ~(alignment - 1U);
}

[[nodiscard]] constexpr std::uint64_t splitmix64(std::uint64_t& state) noexcept {
    state += 0x9e3779b97f4a7c15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31U);
}

[[nodiscard]] constexpr bool candidate_less(const Candidate& a, const Candidate& b) noexcept {
    return a.distance < b.distance || (a.distance == b.distance && a.posting < b.posting);
}

struct ProbeLayout {
    std::size_t parent_distances_offset = 0;
    std::size_t parent_candidates_offset = 0;
    std::size_t child_distances_offset = 0;
    std::size_t child_candidates_offset = 0;
    std::size_t gather_offset = 0;
    std::size_t total_bytes = 0;
    std::size_t gather_rows = 0;
};

struct ProbeDims {
    std::size_t parent_count = 0;
    std::size_t leaf_count = 0;
    std::uint32_t stride = 0;
};

[[nodiscard]] ProbeLayout compute_probe_layout(const ProbeDims& dims) noexcept {
    ProbeLayout layout;
    layout.gather_rows = std::min(dims.leaf_count, kGatherTile);

    std::size_t offset = 0;
    layout.parent_distances_offset = offset;
    offset = align_up(offset + dims.parent_count * sizeof(CentroidDistance), block_alignment);

    layout.parent_candidates_offset = offset;
    offset = align_up(offset + dims.parent_count * sizeof(Candidate), block_alignment);

    layout.child_distances_offset = offset;
    offset = align_up(offset + dims.leaf_count * sizeof(CentroidDistance), block_alignment);

    layout.child_candidates_offset = offset;
    offset = align_up(offset + dims.leaf_count * sizeof(Candidate), block_alignment);

    layout.gather_offset = offset;
    offset = align_up(offset + layout.gather_rows * dims.stride * sizeof(float), block_alignment);

    layout.total_bytes = offset;
    return layout;
}

} // namespace

StatusOr<CentroidIndex> CentroidIndex::build(CentroidBlock leaves,
                                             const CentroidIndexOptions& options,
                                             Counters& counters) {
    if (options.branching_factor < 2U) {
        return Status{StatusCode::invalid_argument, "branching_factor must be at least 2"};
    }
    if (leaves.rows == 0U || leaves.dimension == 0U || leaves.stride < leaves.dimension ||
        (leaves.stride % dimension_multiple) != 0U) {
        return Status{StatusCode::invalid_argument, "invalid leaf centroid block"};
    }
    if (leaves.rows > std::numeric_limits<std::size_t>::max() / leaves.stride ||
        leaves.data.size() < leaves.rows * static_cast<std::size_t>(leaves.stride)) {
        return Status{StatusCode::invalid_argument, "leaf centroid buffer too small"};
    }

    const std::size_t k = leaves.rows;
    const std::size_t bf = options.branching_factor;
    const std::size_t p = (k + bf - 1U) / bf;
    const std::uint32_t dim = leaves.dimension;
    const std::uint32_t stride = leaves.stride;

    CentroidIndex index;
    index.leaf_count_ = k;
    index.parent_count_ = p;
    index.dimension_ = dim;
    index.stride_ = stride;
    index.leaves_ = leaves;
    index.parent_centroids_.assign(p * static_cast<std::size_t>(stride), 0.0F);
    index.offsets_.resize(p + 1U, 0U);
    index.entries_.resize(k);

    // Deterministically sample `p` distinct initial parent centroids via Fisher-Yates prefix.
    std::vector<std::size_t> perm(k);
    std::iota(perm.begin(), perm.end(), std::size_t{0});
    std::uint64_t rng = options.seed;
    for (std::size_t i = 0; i < p; ++i) {
        const std::size_t j = i + static_cast<std::size_t>(splitmix64(rng) % (k - i));
        std::swap(perm[i], perm[j]);
        const float* src = leaves.data.data() + perm[i] * stride;
        std::memcpy(index.parent_centroids_.data() + i * stride, src, stride * sizeof(float));
    }

    std::vector<std::size_t> assignments(k, 0U);
    std::vector<CentroidDistance> dist_matrix(k * p, 0.0F);
    std::vector<std::size_t> counts(p, 0U);
    std::vector<double> accum(p * static_cast<std::size_t>(stride), 0.0);

    const std::uint32_t iters = p == 1U ? 1U : std::max<std::uint32_t>(1U, options.max_iterations);
    for (std::uint32_t iter = 0; iter < iters; ++iter) {
        const CentroidBlock parents_block{
            .data = index.parent_centroids_,
            .rows = p,
            .dimension = dim,
            .stride = stride,
        };
        if (const Status s =
                distance::l2_many_to_many(leaves, parents_block, dist_matrix, counters);
            !s.ok()) {
            return s;
        }

        std::fill(counts.begin(), counts.end(), std::size_t{0});
        std::fill(accum.begin(), accum.end(), 0.0);

        for (std::size_t leaf = 0; leaf < k; ++leaf) {
            const float* row_dists = dist_matrix.data() + leaf * p;
            std::size_t best_p = 0;
            float best_d = row_dists[0];
            for (std::size_t pid = 1; pid < p; ++pid) {
                if (row_dists[pid] < best_d) {
                    best_d = row_dists[pid];
                    best_p = pid;
                }
            }
            assignments[leaf] = best_p;
            ++counts[best_p];

            const float* leaf_vec = leaves.data.data() + leaf * stride;
            double* dst = accum.data() + best_p * stride;
            for (std::uint32_t d = 0; d < dim; ++d) {
                dst[d] += static_cast<double>(leaf_vec[d]);
            }
        }

        for (std::size_t pid = 0; pid < p; ++pid) {
            if (counts[pid] == 0U) {
                continue;
            }
            const double inv = 1.0 / static_cast<double>(counts[pid]);
            const double* src = accum.data() + pid * stride;
            float* dst = index.parent_centroids_.data() + pid * stride;
            for (std::uint32_t d = 0; d < dim; ++d) {
                dst[d] = static_cast<float>(src[d] * inv);
            }
        }
    }

    // Build CSR offsets and entries in ascending leaf-ID order.
    for (std::size_t pid = 0; pid < p; ++pid) {
        index.offsets_[pid + 1U] = index.offsets_[pid] + counts[pid];
        index.max_children_per_parent_ = std::max(index.max_children_per_parent_, counts[pid]);
    }
    std::vector<std::uint64_t> cursor = index.offsets_;
    for (std::size_t leaf = 0; leaf < k; ++leaf) {
        const std::size_t pid = assignments[leaf];
        index.entries_[cursor[pid]++] = static_cast<NodeId>(leaf);
    }

    return index;
}

CentroidBlock CentroidIndex::parents() const noexcept {
    return CentroidBlock{
        .data = parent_centroids_,
        .rows = parent_count_,
        .dimension = dimension_,
        .stride = stride_,
    };
}

CsrView<NodeId> CentroidIndex::children_csr() const noexcept {
    return CsrView<NodeId>{
        .offsets = offsets_,
        .entries = entries_,
    };
}

std::size_t CentroidIndex::scratch_bytes(std::size_t /*probes*/) const noexcept {
    if (leaf_count_ == 0U || parent_count_ == 0U) {
        return 0U;
    }
    return compute_probe_layout(ProbeDims{parent_count_, leaf_count_, stride_}).total_bytes;
}

std::size_t CentroidIndex::max_probe_candidates(std::size_t probes) const noexcept {
    const std::size_t effective_probes = std::min(probes, parent_count_);
    return std::min(leaf_count_, effective_probes * max_children_per_parent_);
}

StatusOr<std::size_t> CentroidIndex::probe(VectorView query, std::size_t probes,
                                           std::span<Candidate> out, std::span<std::byte> scratch,
                                           Counters& counters) const {
    if (probes == 0U || out.empty()) {
        return Status{StatusCode::invalid_argument, "probes and output buffer must be positive"};
    }
    if (leaf_count_ == 0U || parent_count_ == 0U) {
        return Status{StatusCode::failed_precondition, "CentroidIndex is not built"};
    }
    if (query.size() != stride_) {
        return Status{StatusCode::invalid_argument,
                      "query size does not match CentroidIndex stride"};
    }

    const ProbeLayout layout = compute_probe_layout(ProbeDims{parent_count_, leaf_count_, stride_});
    if (scratch.size() < layout.total_bytes ||
        (reinterpret_cast<std::uintptr_t>(scratch.data()) % block_alignment) != 0U) {
        return Status{StatusCode::invalid_argument, "scratch buffer undersized or unaligned"};
    }

    auto* parent_dists_ptr =
        reinterpret_cast<CentroidDistance*>(scratch.data() + layout.parent_distances_offset);
    auto* parent_cands_ptr =
        reinterpret_cast<Candidate*>(scratch.data() + layout.parent_candidates_offset);
    auto* child_dists_ptr =
        reinterpret_cast<CentroidDistance*>(scratch.data() + layout.child_distances_offset);
    auto* child_cands_ptr =
        reinterpret_cast<Candidate*>(scratch.data() + layout.child_candidates_offset);
    auto* gather_ptr = reinterpret_cast<float*>(scratch.data() + layout.gather_offset);

    std::span<CentroidDistance> parent_dists(parent_dists_ptr, parent_count_);
    if (const Status s = distance::l2_one_to_many(query, parents(), parent_dists, counters);
        !s.ok()) {
        return s;
    }

    for (std::size_t p = 0; p < parent_count_; ++p) {
        parent_cands_ptr[p] = Candidate{static_cast<PostingId>(p), parent_dists_ptr[p]};
    }

    const std::size_t keep_parents = std::min(probes, parent_count_);
    std::partial_sort(parent_cands_ptr, parent_cands_ptr + keep_parents,
                      parent_cands_ptr + parent_count_, candidate_less);

    std::size_t child_count = 0;
    for (std::size_t i = 0; i < keep_parents; ++i) {
        const PostingId pid = parent_cands_ptr[i].posting;
        const std::uint64_t begin = offsets_[pid];
        const std::uint64_t end = offsets_[pid + 1U];
        for (std::uint64_t pos = begin; pos < end; ++pos) {
            child_cands_ptr[child_count++] = Candidate{entries_[pos], 0.0F};
        }
    }

    if (child_count == 0U) {
        return std::size_t{0};
    }

    std::span<CentroidDistance> child_dists(child_dists_ptr, layout.gather_rows);
    for (std::size_t base = 0; base < child_count; base += layout.gather_rows) {
        const std::size_t batch = std::min(layout.gather_rows, child_count - base);
        for (std::size_t i = 0; i < batch; ++i) {
            const float* src =
                leaves_.data.data() +
                static_cast<std::size_t>(child_cands_ptr[base + i].posting) * stride_;
            std::memcpy(gather_ptr + i * stride_, src, stride_ * sizeof(float));
        }

        const CentroidBlock block{
            .data = std::span<const float>(gather_ptr, batch * stride_),
            .rows = batch,
            .dimension = dimension_,
            .stride = stride_,
        };
        if (const Status s =
                distance::l2_one_to_many(query, block, child_dists.subspan(0, batch), counters);
            !s.ok()) {
            return s;
        }
        for (std::size_t i = 0; i < batch; ++i) {
            child_cands_ptr[base + i].distance = child_dists[i];
        }
    }

    const std::size_t written = std::min(out.size(), child_count);
    std::partial_sort(child_cands_ptr, child_cands_ptr + written, child_cands_ptr + child_count,
                      candidate_less);
    std::copy_n(child_cands_ptr, written, out.data());
    return written;
}

} // namespace vdb::routing
