#include "mutable_segment.hpp"

#include "insert.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vdb::inplace {
namespace {

constexpr std::size_t chunk_size = 1024;
constexpr std::size_t route_grain = 64;
constexpr RoutingOptions insert_routing{RoutingMode::beam, Baseline::assignment_probes};

// Reduce even on a failed dispatch, after parallel_for has joined started tasks.
struct RouteWork {
    Counters& total;
    std::span<RoutingScratch> slots;

    ~RouteWork() {
        for (const auto& slot : slots) {
            add_work(total, slot.counters);
        }
    }
};

constexpr std::size_t initial_row_limit = 16'384;
constexpr std::size_t initial_vector_budget = std::size_t{16} * 1024 * 1024;

std::size_t grow(std::size_t capacity, std::size_t required, std::size_t limit) {
    if (required > limit) {
        throw std::length_error("segment capacity exceeded");
    }
    while (capacity < required) {
        capacity += std::min(std::max(capacity, std::size_t{1}), limit - capacity);
    }
    return capacity;
}

} // namespace

VectorStoreImpl::VectorStoreImpl(const ActiveState& state) : state_(state) {}

std::uint64_t VectorStoreImpl::size() const noexcept {
    return state_.row_count();
}
std::uint32_t VectorStoreImpl::dimension() const noexcept {
    return state_.params().dimension;
}
std::uint32_t VectorStoreImpl::stride() const noexcept {
    return state_.stride();
}

StatusOr<VectorView> VectorStoreImpl::at(RowId row) const {
    if (row >= size()) {
        return Status{StatusCode::invalid_argument, "vector row out of range"};
    }
    return VectorView{state_.row(row), stride()};
}

StatusOr<VectorBlock> VectorStoreImpl::block(RowId first, std::size_t count) const {
    if (first > size() || count > size() - first) {
        return Status{StatusCode::invalid_argument, "vector block out of range"};
    }
    // The range is within the allocated buffer, so count * stride fits size_t.
    // An empty store may have no backing allocation at all.
    VectorView bytes;
    if (count != 0) {
        bytes = {state_.row(first), count * stride()};
    }
    return VectorBlock{bytes, count, dimension(), stride()};
}

StatusOr<VecId> VectorStoreImpl::id(RowId row) const {
    if (row >= size()) {
        return Status{StatusCode::not_found, "unknown vector ID row"};
    }
    return state_.external_id(row);
}

MetadataStoreImpl::MetadataStoreImpl(const ActiveState& state) : state_(state) {}

MetadataEncoding MetadataStoreImpl::encoding() const noexcept {
    return offsets_.empty() ? MetadataEncoding::none : MetadataEncoding::dense;
}

StatusOr<Blob> MetadataStoreImpl::at(RowId row) const {
    if (row >= state_.row_count()) {
        return Status{StatusCode::not_found, "unknown metadata row"};
    }
    if (offsets_.empty()) {
        return Blob{};
    }
    const auto start = static_cast<std::size_t>(offsets_[row]);
    const auto end = static_cast<std::size_t>(offsets_[row + 1]);
    return Blob(bytes_).subspan(start, end - start);
}

Status MetadataStoreImpl::prepare_append(std::size_t rows, std::span<const Blob> metadata) {
    auto total = bytes_.size();
    for (const auto blob : metadata) {
        if (blob.size() > bytes_.max_size() - total) {
            return {StatusCode::resource_exhausted, "metadata byte limit exceeded"};
        }
        total += blob.size();
    }
    if (total == 0) {
        return {};
    }
    if (rows >= offsets_.max_size()) {
        return {StatusCode::resource_exhausted, "metadata offset limit exceeded"};
    }
    offsets_.reserve(grow(offsets_.capacity(), rows + 1, offsets_.max_size()));
    bytes_.reserve(grow(bytes_.capacity(), total, bytes_.max_size()));
    return {};
}

void MetadataStoreImpl::append_prepared(Blob blob) {
    if (offsets_.empty()) {
        if (blob.empty()) {
            return;
        }
        // row_count already includes this row. Backfill its start and all prior offsets.
        offsets_.resize(state_.row_count(), 0);
    }
    if (!blob.empty()) {
        bytes_.insert(bytes_.end(), blob.begin(), blob.end());
    }
    offsets_.push_back(bytes_.size());
}

SegmentData::SegmentData(SegmentId id, const Params& params)
    : id_(id), state_(params), vectors_(state_), metadata_(state_) {}

SegmentReadImpl::SegmentReadImpl(std::shared_ptr<const SegmentData> data, Access access)
    : data_(std::move(data)), lock_(data_->mutex_, std::defer_lock) {
    if (access == Access::active) {
        lock_.lock();
    }
}

const VectorStore& SegmentReadImpl::vectors() const noexcept {
    return data_->vectors_;
}
const MetadataStore& SegmentReadImpl::metadata() const noexcept {
    return data_->metadata_;
}

routing::HierarchyView SegmentReadImpl::hierarchy() const noexcept {
    return data_->state_.hierarchy.view();
}

std::size_t SegmentReadImpl::posting_count() const noexcept {
    return data_->state_.posting_count();
}

StatusOr<PostingView> SegmentReadImpl::posting(PostingId id) const {
    if (id >= posting_count()) {
        return Status{StatusCode::not_found, "unknown posting"};
    }
    return data_->state_.postings[id].view(id);
}

SealedSegmentImpl::SealedSegmentImpl(std::shared_ptr<const SegmentData> data)
    : data_(std::move(data)) {}

SegmentId SealedSegmentImpl::id() const noexcept {
    return data_->id_;
}

StatusOr<std::unique_ptr<SegmentRead>> SealedSegmentImpl::read() const {
    return std::unique_ptr<SegmentRead>(
        new SegmentReadImpl(data_, SegmentReadImpl::Access::sealed));
}

StatusOr<std::shared_ptr<MutableSegment>> create_mutable_segment(SegmentId id, const Config& config,
                                                                 ExecutionContext& execution) {
    if (auto status = vdb::validate(config); !status.ok()) {
        return status;
    }
    if (config.seal_threshold > std::numeric_limits<RowId>::max()) {
        return Status{StatusCode::invalid_argument, "seal threshold exceeds segment row limit"};
    }
    Params params;
    params.dimension = config.dimension;
    params.branching = config.branching_factor;
    params.seed = config.seed;
    if (auto status = validate(params); !status.ok()) {
        return status;
    }
    return std::shared_ptr<MutableSegment>(
        new MutableSegmentImpl(id, params, config, execution.foreground));
}

MutableSegmentImpl::MutableSegmentImpl(SegmentId id, const Params& params, const Config& config,
                                       ThreadPool& foreground)
    : data_(std::make_shared<SegmentData>(id, params)), seal_threshold_(config.seal_threshold),
      metadata_size_cap_(config.metadata_size_cap), foreground_pool_(foreground) {
    row_capacity_ = std::min({static_cast<std::size_t>(seal_threshold_), initial_row_limit,
                              initial_vector_budget / data_->state_.stride()});
    data_->state_.reserve_rows(row_capacity_);
    existing_ids_.reserve(row_capacity_);
}

SegmentId MutableSegmentImpl::id() const noexcept {
    return data_->id_;
}

StatusOr<std::unique_ptr<SegmentRead>> MutableSegmentImpl::read() const {
    return std::unique_ptr<SegmentRead>(
        new SegmentReadImpl(data_, SegmentReadImpl::Access::active));
}

void MutableSegmentImpl::reserve_rows(std::size_t required) {
    if (required > row_capacity_) {
        const auto capacity =
            grow(row_capacity_, required, static_cast<std::size_t>(seal_threshold_));
        data_->state_.reserve_rows(capacity);
        existing_ids_.reserve(capacity);
        row_capacity_ = capacity;
    }
}

Status MutableSegmentImpl::validate_batch(VectorView vectors, std::span<const VecId> ids,
                                          std::span<const Blob> metadata) const {
    const auto& state = data_->state_;
    const auto dim = state.params().dimension;
    if (ids.size() > std::numeric_limits<std::size_t>::max() / dim ||
        vectors.size() != ids.size() * dim ||
        (!metadata.empty() && metadata.size() != ids.size())) {
        return {StatusCode::invalid_argument, "batch vector or metadata shape mismatch"};
    }
    for (const auto blob : metadata) {
        if (blob.size() > metadata_size_cap_) {
            return {StatusCode::invalid_argument, "metadata exceeds configured cap"};
        }
    }
    if (ids.size() > seal_threshold_ - state.row_count()) {
        return {StatusCode::resource_exhausted, "batch exceeds remaining segment capacity"};
    }
    if (ids.size() > 1) {
        std::vector<VecId> sorted(ids.begin(), ids.end());
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
            return {StatusCode::already_exists, "duplicate ID in batch"};
        }
    }
    for (const auto id : ids) {
        if (existing_ids_.contains(id)) {
            return {StatusCode::already_exists, "ID already exists in segment"};
        }
    }
    return {};
}

Status MutableSegmentImpl::insert(VectorView vector, VecId id, Blob metadata, Counters& counters) {
    return insert_batch(vector, {&id, 1}, {&metadata, 1}, counters);
}

Status MutableSegmentImpl::insert_batch(VectorView vectors, std::span<const VecId> ids,
                                        std::span<const Blob> metadata, Counters& counters) {
    std::lock_guard writer(writer_mutex_);
    if (sealed_) {
        return {StatusCode::failed_precondition, "segment is sealed"};
    }
    if (auto status = validate_batch(vectors, ids, metadata); !status.ok() || ids.empty()) {
        return status;
    }

    auto& state = data_->state_;
    const auto rows = state.row_count() + ids.size();
    const auto dim = state.params().dimension;
    const auto input = [&](std::size_t i) { return vectors.subspan(i * dim, dim); };
    const auto blob = [&](std::size_t i) { return metadata.empty() ? Blob{} : metadata[i]; };
    std::size_t first = 0;
    {
        std::unique_lock lock(data_->mutex_);
        reserve_rows(rows);
        if (auto s = data_->metadata_.prepare_append(rows, metadata); !s.ok()) {
            return s;
        }
        if (state.row_count() == 0) {
            if (auto s = commit_row(input(0), ids[0], blob(0), nullptr, counters); !s.ok()) {
                return s;
            }
            first = 1;
        } else if (ids.size() == 1) {
            if (routes_.empty()) {
                routes_.resize(1);
            }
            if (auto s = route_one(input(0), routes_[0], counters); !s.ok()) {
                return s;
            }
            return commit_row(input(0), ids[0], blob(0), &routes_[0], counters);
        }
    }

    while (first < ids.size()) {
        const auto n = std::min(chunk_size, ids.size() - first);
        const auto tasks = (n + route_grain - 1) / route_grain;
        routes_.resize(std::max(routes_.size(), n));
        scratch_.resize(std::max(scratch_.size(), tasks));
        const auto version = hierarchy_version_;
        {
            std::shared_lock lock(data_->mutex_);
            const RoutingView view{state.hierarchy, state.posting_count()};
            auto slots = std::span{scratch_}.first(tasks);
            if (auto s = prepare_scratch(view, insert_routing, slots); !s.ok()) {
                return s;
            }
            RouteWork count{counters, slots};
            auto task = [&](std::size_t begin, std::size_t end, std::size_t index) -> Status {
                try {
                    for (auto i = begin; i < end; ++i) {
                        auto s = route_row(view, input(first + i), insert_routing, slots[index],
                                           routes_[i]);
                        if (!s.ok()) {
                            return s;
                        }
                    }
                    return {};
                } catch (const std::bad_alloc&) {
                    return {StatusCode::resource_exhausted, {}};
                } catch (const std::length_error&) {
                    return {StatusCode::resource_exhausted, {}};
                }
            };
            if (auto s = foreground_pool_.parallel_for(n, route_grain, task); !s.ok()) {
                return s;
            }
        }
        std::unique_lock lock(data_->mutex_);
        for (std::size_t i = 0; i < n; ++i) {
            const auto j = first + i;
            // Keep the captured version fixed. Every remaining cached route
            // predates the first successful split, even if this row reroutes.
            if (version != hierarchy_version_) {
                if (auto s = route_one(input(j), routes_[i], counters); !s.ok()) {
                    return s;
                }
            }
            if (auto s = commit_row(input(j), ids[j], blob(j), &routes_[i], counters); !s.ok()) {
                return s;
            }
        }
        first += n;
    }
    return {};
}

Status MutableSegmentImpl::route_one(VectorView input, RouteResult& result, Counters& counters) {
    const auto& state = data_->state_;
    const RoutingView view{state.hierarchy, state.posting_count()};
    if (scratch_.empty()) {
        scratch_.resize(1);
    }
    auto slot = std::span{scratch_}.first(1);
    if (auto s = prepare_scratch(view, insert_routing, slot); !s.ok()) {
        return s;
    }
    RouteWork count{counters, slot};
    return route_row(view, input, insert_routing, scratch_[0], result);
}

Status MutableSegmentImpl::commit_row(VectorView input, VecId id, Blob metadata,
                                      const RouteResult* route, Counters& counters) {
    auto& state = data_->state_;
    auto prepare = [&]() -> StatusOr<PreparedInsert> {
        if (!route) {
            return bootstrap_row(state, input);
        }
        auto plan = plan_insert(state, route->candidates);
        if (!plan.ok()) {
            return plan.status();
        }
        SplitOptions options;
        options.repair.routing = insert_routing;
        options.repair.pool = &foreground_pool_;
        return apply_row(state, input, std::move(plan).value(), options, counters);
    };
    auto prepared = prepare();
    if (!prepared.ok()) {
        return prepared.status();
    }
    auto& change = prepared.value();
    // Node allocation is the last fallible operation. All row, list, child and
    // metadata storage is now reserved, and no worker can still be running.
    if (!existing_ids_.insert(id).second) {
        return {StatusCode::already_exists, "ID already exists in segment"};
    }
    change.publish(state, input, id, counters);
    data_->metadata_.append_prepared(metadata);
    if (change.seed || change.splits != 0) {
        ++hierarchy_version_;
    }
    return {};
}

StatusOr<std::shared_ptr<const Segment>> MutableSegmentImpl::finalize() {
    std::lock_guard writer(writer_mutex_);
    if (sealed_) {
        return Status{StatusCode::failed_precondition, "segment already sealed"};
    }
    if (data_->state_.row_count() == 0) {
        return Status{StatusCode::failed_precondition, "cannot seal an empty segment"};
    }
    std::shared_ptr<const Segment> sealed(new SealedSegmentImpl(data_));
    sealed_ = true;
    std::vector<RoutingScratch>().swap(scratch_);
    std::vector<RouteResult>().swap(routes_);
    return sealed;
}

} // namespace vdb::inplace
