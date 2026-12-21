#pragma once

#include "vdb/config.hpp"
#include "vdb/counters.hpp"
#include "vdb/routing.hpp"
#include "vdb/status.hpp"
#include "vdb/types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vdb::routing {

struct CentroidIndexOptions {
    std::uint32_t branching_factor = 16;
    std::uint32_t max_iterations = 10;
    std::uint64_t seed = 0;
};

// Two-stage assignment index: scores ceil(K / branching_factor) parent centroids,
// then scores the leaf children of the top `probes` parents.
class CentroidIndex {
  public:
    static StatusOr<CentroidIndex> build(CentroidBlock leaves,
                                         const CentroidIndexOptions& options,
                                         Counters& counters);

    [[nodiscard]] std::size_t leaf_count() const noexcept { return leaf_count_; }
    [[nodiscard]] std::size_t parent_count() const noexcept { return parent_count_; }
    [[nodiscard]] std::uint32_t dimension() const noexcept { return dimension_; }
    [[nodiscard]] std::uint32_t stride() const noexcept { return stride_; }

    [[nodiscard]] CentroidBlock parents() const noexcept;
    [[nodiscard]] CsrView<NodeId> children_csr() const noexcept;

    [[nodiscard]] std::size_t scratch_bytes(std::size_t probes) const noexcept;
    [[nodiscard]] std::size_t max_probe_candidates(std::size_t probes) const noexcept;

    // Allocation-free. Requires probes > 0, query.size() == stride(), non-empty out,
    // and 64-byte-aligned scratch of at least scratch_bytes(probes) bytes.
    // Returns leaf candidates sorted by (distance, posting).
    StatusOr<std::size_t> probe(VectorView query, std::size_t probes, std::span<Candidate> out,
                                std::span<std::byte> scratch, Counters& counters) const;

  private:
    std::size_t leaf_count_ = 0;
    std::size_t parent_count_ = 0;
    std::uint32_t dimension_ = 0;
    std::uint32_t stride_ = 0;
    CentroidBlock leaves_{};
    std::vector<float> parent_centroids_;
    std::vector<std::uint64_t> offsets_;
    std::vector<NodeId> entries_;
    std::size_t max_children_per_parent_ = 0;
};

} // namespace vdb::routing
