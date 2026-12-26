#include "active_state.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace vdb::inplace {

Status validate(const Params& p) {
    if (p.dimension == 0 || p.dimension > max_dimension) {
        return {StatusCode::invalid_argument, "dimension must be in [1, max_dimension]"};
    }
    if (p.target_size == 0) {
        return {StatusCode::invalid_argument, "target_size must be positive"};
    }
    if (p.split_threshold < 2) {
        return {StatusCode::invalid_argument, "split_threshold must be at least 2"};
    }
    if (!(p.overlap_tolerance >= 0.0F) || !(p.capacity_weight >= 0.0F)) {
        return {StatusCode::invalid_argument, "overlap_tolerance and capacity_weight must be >= 0"};
    }
    if (p.branching < 2) {
        return {StatusCode::invalid_argument, "branching must be at least 2"};
    }
    if (p.two_means_iterations == 0) {
        return {StatusCode::invalid_argument, "two_means_iterations must be positive"};
    }
    return {};
}

routing::HierarchyView Hierarchy::view() const noexcept {
    if (!snapshot) {
        return {};
    }
    return {snapshot->views};
}

ActiveState::ActiveState(const Params& params) : params_(params) {
    const std::uint32_t m = dimension_multiple;
    stride_ = ((params.dimension + m - 1) / m) * m;
    const float one_plus = 1.0F + params.overlap_tolerance;
    overlap_factor_ = one_plus * one_plus;
}

void ActiveState::reserve_rows(std::size_t capacity) {
    if (capacity > std::numeric_limits<RowId>::max() || stride_ == 0 ||
        capacity > vectors_.max_size() / stride_ || capacity > ids_.max_size() ||
        capacity > rows.max_size() || capacity > scratch_stamp.max_size() ||
        capacity > scratch_role.max_size()) {
        throw std::length_error("active segment row capacity out of range");
    }
    vectors_.reserve(capacity * stride_);
    ids_.reserve(capacity);
    rows.reserve(capacity);
    scratch_stamp.reserve(capacity);
    scratch_role.reserve(capacity);
}

RowId ActiveState::append_vector(std::span<const std::uint8_t> vector, VecId id) {
    // The segment row count must remain below 2^32.
    if (ids_.size() >= std::numeric_limits<RowId>::max()) {
        throw std::length_error("active segment row limit reached");
    }
    const RowId r = static_cast<RowId>(ids_.size());
    const auto offset = vectors_.size();
    vectors_.resize(offset + stride_, 0);
    std::copy_n(vector.begin(), std::min<std::size_t>(vector.size(), params_.dimension),
                vectors_.data() + offset);
    ids_.push_back(id);
    rows.emplace_back();
    scratch_stamp.push_back(0);
    scratch_role.push_back(0);
    return r;
}

void Posting::append_overlap(OverlapEntry entry) {
    overlap_rows.push_back(entry.row);
    try {
        overlap_distances.push_back(entry.distance);
    } catch (...) {
        overlap_rows.pop_back();
        throw;
    }
}

PostingView Posting::view(PostingId id) const noexcept {
    return {id, centroid, owned, overlap_rows, overlap_distances, std::sqrt(radius_sq)};
}

PostingId ActiveState::add_posting(std::span<const float> centroid) {
    Posting p;
    p.centroid.assign(stride_, 0.0F);
    std::copy_n(centroid.begin(), std::min<std::size_t>(centroid.size(), stride_),
                p.centroid.begin());
    postings.push_back(std::move(p));
    return static_cast<PostingId>(postings.size() - 1);
}

} // namespace vdb::inplace
