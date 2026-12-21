#include "internals/scan.h"

#include "internals/page_counter.h"
#include "vdb/distance.hpp"

#include <cmath>
#include <limits>
#include <span>

namespace vdb::scan {

namespace {

constexpr std::uint32_t kNoStamp = 0U;

[[nodiscard]] CentroidDistance centroid_distance(VectorView query, std::span<const float> centroid,
                                                 std::uint32_t dimension) noexcept {
    float accumulator = 0.0F;
    for (std::uint32_t i = 0; i < dimension; ++i) {
        const float difference = static_cast<float>(query[i]) - centroid[i];
        accumulator += difference * difference;
    }
    return accumulator;
}

[[nodiscard]] Status scan_rows(std::span<const RowId> rows, const char* out_of_range,
                               VectorView query, const VectorStore& store, SeenSet& seen,
                               Counters& counters, TopK& out) {
    for (const RowId row : rows) {
        if (row >= store.size()) {
            return Status(StatusCode::corrupt_data, out_of_range);
        }
        if (seen.test_and_set(row)) {
            continue;
        }
        (void)internals::exchange_tls_pages_touched();
        auto vector_or = store.at(row);
        internals::flush_tls_pages_touched(counters);
        if (!vector_or.ok()) {
            return vector_or.status();
        }
        auto id_or = store.id(row);
        if (!id_or.ok()) {
            return id_or.status();
        }
        const VectorBlock single{vector_or.value(), 1U, store.dimension(), store.stride()};
        ScanDistance distance = 0;
        std::span<ScanDistance> sink(&distance, 1U);
        if (Status status = distance::l2_one_to_many(query, single, sink, counters); !status.ok()) {
            return status;
        }
        if (Status status = out.push(Result{id_or.value(), distance}); !status.ok()) {
            return status;
        }
    }
    return {};
}

} // namespace

void SeenSet::reset(std::size_t row_count) {
    stamps_.assign(row_count, kNoStamp);
    epoch_ = 1U;
}

void SeenSet::clear() noexcept {
    if (epoch_ == std::numeric_limits<std::uint32_t>::max()) {
        for (auto& stamp : stamps_) {
            stamp = kNoStamp;
        }
        epoch_ = 1U;
        return;
    }
    ++epoch_;
}

bool SeenSet::contains(RowId row) const noexcept {
    const auto index = static_cast<std::size_t>(row);
    return index < stamps_.size() && stamps_[index] == epoch_;
}

bool SeenSet::test_and_set(RowId row) noexcept {
    const auto index = static_cast<std::size_t>(row);
    if (index >= stamps_.size()) {
        return false;
    }
    if (stamps_[index] == epoch_) {
        return true;
    }
    stamps_[index] = epoch_;
    return false;
}

Status posting(VectorView query, const VectorStore& store, const PostingView& posting,
               SeenSet& seen, Counters& counters, TopK& out, const Options& options) {
    if (query.size() != store.stride()) {
        return Status(StatusCode::invalid_argument, "Query length must equal store stride");
    }
    if (!posting.centroid.empty() && posting.centroid.size() < store.dimension()) {
        return Status(StatusCode::invalid_argument,
                      "Posting centroid length must be at least store dimension");
    }
    if (posting.overlap_rows.size() != posting.overlap_distances.size()) {
        return Status(StatusCode::invalid_argument,
                      "Posting overlap rows and distances must have equal length");
    }
    if (seen.row_count() < store.size()) {
        return Status(StatusCode::failed_precondition,
                      "SeenSet must be reset to at least the store row count");
    }

    bool prune_owned = false;
    if (options.distance_budget > 0 && !posting.centroid.empty()) {
        const CentroidDistance centroid_squared =
            centroid_distance(query, posting.centroid, store.dimension());
        const double centroid_dist = std::sqrt(static_cast<double>(centroid_squared));
        const double closest = centroid_dist - static_cast<double>(posting.radius);
        if (closest > 0.0) {
            const double budget = std::sqrt(static_cast<double>(options.distance_budget));
            if (closest > budget) {
                prune_owned = true;
            }
        }
        ++counters.boundary_checks;
    }

    if (prune_owned && posting.overlap_rows.empty()) {
        ++counters.boundary_misses;
        return {};
    }

    if (!prune_owned) {
        if (Status status = scan_rows(posting.owned, "Posting owned row is outside the store",
                                      query, store, seen, counters, out);
            !status.ok()) {
            return status;
        }
    }

    if (Status status = scan_rows(posting.overlap_rows, "Posting overlap row is outside the store",
                                  query, store, seen, counters, out);
        !status.ok()) {
        return status;
    }

    ++counters.postings_scanned;
    return {};
}

} // namespace vdb::scan