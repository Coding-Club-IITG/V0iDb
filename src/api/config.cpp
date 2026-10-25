#include "vdb/config.hpp"

namespace vdb {

StatusOr<std::uint32_t> padded_dimension(std::uint32_t dimension) {
    if (dimension == 0 || dimension > max_dimension) {
        return Status{StatusCode::invalid_argument, "dimension must be in [1, 33024]"};
    }
    return ((dimension + dimension_multiple - 1) / dimension_multiple) * dimension_multiple;
}

Status validate(const Config& config) {
    const auto dimension = padded_dimension(config.dimension);
    if (!dimension.ok()) {
        return dimension.status();
    }
    if (config.seal_threshold == 0) {
        return {StatusCode::invalid_argument, "seal_threshold must be selected explicitly"};
    }
    if (config.durability != Durability::sync_on_write &&
        config.durability != Durability::explicit_flush) {
        return {StatusCode::invalid_argument, "select sync_on_write or explicit_flush durability"};
    }
    if (config.backpressure != Backpressure::block_inserts &&
        config.backpressure != Backpressure::reject_inserts) {
        return {StatusCode::invalid_argument,
                "select block_inserts or reject_inserts backpressure"};
    }
    if (config.branching_factor < 2 || config.merge_factor < 2) {
        return {StatusCode::invalid_argument, "branching_factor and merge_factor must be >= 2"};
    }
    if (config.foreground_threads == 0 || config.background_threads == 0) {
        return {StatusCode::invalid_argument, "both pools need at least one worker"};
    }
    if (config.max_pending_merges == 0) {
        return {StatusCode::invalid_argument, "max_pending_merges must be positive"};
    }
    return {};
}

Status validate(const SearchParams& params, int k) {
    if (k <= 0) {
        return {StatusCode::invalid_argument, "k must be positive"};
    }
    if (params.posting_budget == 0) {
        return {StatusCode::invalid_argument, "posting_budget must be positive"};
    }
    return {};
}

} // namespace vdb
