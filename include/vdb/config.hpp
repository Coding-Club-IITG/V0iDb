#pragma once

#include "vdb/status.hpp"
#include "vdb/types.hpp"

#include <cstddef>
#include <cstdint>

namespace vdb {

struct Baseline {
    static constexpr std::uint32_t target_posting_size = 300;
    static constexpr std::uint32_t split_threshold = 450; // split when count > 450
    static constexpr float capacity_weight = 0.25F;
    static constexpr float overlap_tolerance = 0.2F;
    static constexpr std::uint32_t assignment_probes = 16;
};

enum class Durability { unspecified, sync_on_write, explicit_flush };
enum class Backpressure { unspecified, block_inserts, reject_inserts };

struct Config {
    std::uint32_t dimension = 0;
    std::uint64_t seal_threshold = 0;
    Durability durability = Durability::unspecified;
    Backpressure backpressure = Backpressure::unspecified;
    std::uint32_t branching_factor = 16;
    std::uint32_t merge_factor = 2;
    std::uint32_t foreground_threads = 1;
    std::uint32_t background_threads = 1;
    std::uint32_t max_pending_merges = 1;
    std::size_t metadata_size_cap = std::size_t{64} * 1024;
    std::uint64_t seed = 0;
};

struct SearchParams {
    std::uint32_t posting_budget = 0;
};

[[nodiscard]] Status validate(const Config& config);
[[nodiscard]] Status validate(const SearchParams& params, int k);
// Rejects dimensions outside [1, max_dimension].
[[nodiscard]] StatusOr<std::uint32_t> padded_dimension(std::uint32_t dimension);

} // namespace vdb
