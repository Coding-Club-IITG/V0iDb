#include "segment_builder.hpp"

#include "assign.hpp"
#include "internals/segment_store.hpp"
#include "minibatch_kmeans.hpp"
#include "routing/hierarchy_build.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <vector>

namespace vdb::clustering {
namespace {

// Several epochs let the blended counts settle, so the capacity penalty balances postings.
constexpr std::uint32_t fitting_epochs = 5;

struct PackedSegment {
    std::vector<std::uint8_t> vectors;
    std::vector<VecId> ids;
    std::vector<Blob> metadata;
    std::vector<float> centroids;
    std::vector<float> radii;
    std::vector<std::uint64_t> owned_offsets{0};
    std::vector<RowId> owned_rows;
    std::vector<std::uint64_t> overlap_offsets{0};
    std::vector<RowId> overlap_rows;
    std::vector<CentroidDistance> overlap_distances;
};

Status pack_rows(const VectorStore& vectors, const MetadataStore& metadata,
                 std::span<const RowId> owned, bool clustered, PackedSegment& packed) {
    const auto stride = vectors.stride();
    packed.vectors.resize(owned.size() * stride);
    packed.ids.resize(owned.size());
    const bool has_metadata = metadata.encoding() != MetadataEncoding::none;
    if (has_metadata) {
        packed.metadata.resize(owned.size());
    }
    for (std::size_t target = 0; target < owned.size(); ++target) {
        const auto row = clustered ? owned[target] : static_cast<RowId>(target);
        auto values = vectors.at(row);
        if (!values.ok()) {
            return values.status();
        }
        if (values.value().size() != stride) {
            return {StatusCode::invalid_argument, "vector row size does not match stride"};
        }
        std::ranges::copy(values.value(),
                          std::span(packed.vectors).subspan(target * stride).begin());
        auto id = vectors.id(row);
        if (!id.ok()) {
            return id.status();
        }
        packed.ids[target] = id.value();
        if (has_metadata) {
            auto blob = metadata.at(row);
            if (!blob.ok()) {
                return blob.status();
            }
            packed.metadata[target] = blob.value();
        }
    }
    return {};
}

double squared_distance(VectorView row, std::span<const float> centroid) {
    double squared = 0;
    for (std::size_t d = 0; d < centroid.size(); ++d) {
        const auto difference = static_cast<double>(row[d]) - centroid[d];
        squared += difference * difference;
    }
    return squared;
}

void pack_postings(const KMeansResult& fitting, const AssignmentResult& assignment, bool clustered,
                   PackedSegment& packed, Counters& counters) {
    const auto stride = fitting.stride;
    const auto row_count = assignment.row_count;
    std::vector<RowId> new_row(row_count);
    packed.owned_rows.resize(row_count);
    for (std::size_t i = 0; i < row_count; ++i) {
        const auto source = assignment.owned_entries[i];
        const auto target = clustered ? static_cast<RowId>(i) : source;
        new_row[source] = target;
        packed.owned_rows[i] = target;
    }

    std::vector<OverlapEntry> remapped;
    for (std::size_t posting = 0; posting < assignment.posting_count; ++posting) {
        const auto first = assignment.owned_offsets[posting];
        const auto last = assignment.owned_offsets[posting + 1];
        // A fitted center can receive no owners, including for identical input rows.
        if (first == last) {
            continue;
        }
        const auto centroid = std::span(fitting.centroids).subspan(posting * stride, stride);
        packed.centroids.insert(packed.centroids.end(), centroid.begin(), centroid.end());
        packed.owned_offsets.push_back(last);
        double max_squared = 0;
        for (auto i = first; i < last; ++i) {
            const auto row =
                std::span(packed.vectors)
                    .subspan(static_cast<std::size_t>(packed.owned_rows[i]) * stride, stride);
            max_squared =
                std::max(max_squared, squared_distance(row, centroid.first(fitting.dimension)));
        }
        counters.centroid_distances += last - first;
        const auto radius = std::sqrt(max_squared);
        const auto stored = static_cast<float>(radius);
        // Keep the float radius large enough to bound every owned row.
        packed.radii.push_back(stored < radius
                                   ? std::nextafter(stored, std::numeric_limits<float>::infinity())
                                   : stored);

        const auto overlap_first = assignment.overlap_offsets[posting];
        const auto overlap_last = assignment.overlap_offsets[posting + 1];
        remapped.clear();
        remapped.reserve(overlap_last - overlap_first);
        for (auto i = overlap_first; i < overlap_last; ++i) {
            remapped.push_back(
                {new_row[assignment.overlap_rows[i]], assignment.overlap_distances[i]});
        }
        std::ranges::sort(remapped, {}, &OverlapEntry::row);
        for (const auto& entry : remapped) {
            packed.overlap_rows.push_back(entry.row);
            packed.overlap_distances.push_back(entry.distance);
        }
        packed.overlap_offsets.push_back(packed.overlap_rows.size());
    }
}

StatusOr<PackedSegment> build_postings(const VectorStore& vectors, const MetadataStore& metadata,
                                       const SegmentBuildOptions& options,
                                       ExecutionContext& execution, BuildCounters& counters) {
    const auto& config = options.config;
    const auto rows = static_cast<std::size_t>(vectors.size());
    const auto count = std::max(std::size_t{1}, rows / Baseline::target_posting_size);
    // RandomState accepts one uint32 seed. Fold both halves of Config's seed for fitting.
    const auto capacity_weight = scaled_capacity_weight(vectors, execution);
    if (!capacity_weight.ok()) {
        return capacity_weight.status();
    }
    const KMeansOptions fit_options{
        .centroid_count = static_cast<std::uint32_t>(count),
        .epochs = fitting_epochs,
        .seed = static_cast<std::uint32_t>(config.seed ^ (config.seed >> 32U)),
        .capacity_weight = capacity_weight.value()};
    const auto fitting = fit_minibatch_kmeans(vectors, fit_options, execution, counters.fit);
    if (!fitting.ok()) {
        return fitting.status();
    }
    const AssignOptions assign_options{.branching_factor = config.branching_factor,
                                       .seed = config.seed,
                                       .capacity_weight =
                                           static_cast<float>(capacity_weight.value())};
    const auto assignment =
        assign_vectors(vectors, fitting.value(), assign_options, execution, counters.assign);
    if (!assignment.ok()) {
        return assignment.status();
    }
    if (rows > std::numeric_limits<std::uint64_t>::max() - counters.assign.centroid_distances) {
        return Status{StatusCode::resource_exhausted, "posting radius counter would overflow"};
    }

    PackedSegment packed;
    const bool clustered = options.level != 0;
    if (auto status =
            pack_rows(vectors, metadata, assignment.value().owned_entries, clustered, packed);
        !status.ok()) {
        return status;
    }
    pack_postings(fitting.value(), assignment.value(), clustered, packed, counters.assign);
    return packed;
}

Status write_staged_segment(const VectorStore& vectors, const MetadataStore& metadata,
                            const SegmentBuildOptions& options, ExecutionContext& execution,
                            BuildCounters& counters) {
    const auto packed = build_postings(vectors, metadata, options, execution, counters);
    if (!packed.ok()) {
        return packed.status();
    }
    const auto& data = packed.value();
    const auto dimension = vectors.dimension();
    const auto stride = vectors.stride();
    const CentroidBlock leaves{data.centroids, data.radii.size(), dimension, stride};
    const routing::CentroidIndexOptions hierarchy_options{
        .branching_factor = options.config.branching_factor, .seed = options.config.seed};
    const auto upper =
        routing::build_hierarchy(leaves, hierarchy_options, execution, counters.hierarchy);
    if (!upper.ok()) {
        return upper.status();
    }
    std::vector<routing::HierarchyLevelView> levels{{leaves, {}, {}}};
    levels.reserve(upper.value().size() + 1);
    for (const auto& level : upper.value()) {
        levels.push_back(level.view(leaves));
    }
    const segment_io::SegmentWriteInput input{
        .postings = {.vectors = {data.vectors, data.ids.size(), dimension, stride},
                     .ids = data.ids,
                     .owned = {data.owned_offsets, data.owned_rows},
                     .overlap_rows = {data.overlap_offsets, data.overlap_rows},
                     .overlap_distances = data.overlap_distances,
                     .centroids = leaves,
                     .radii = data.radii,
                     .rows_clustered = options.level != 0},
        .hierarchy = {levels},
        .metadata = data.metadata};
    return segment_io::write_segment(options.directory, input,
                                     {options.id, options.level, options.config});
}

} // namespace

StatusOr<std::shared_ptr<const Segment>>
StaticSegmentBuilder::build(const VectorStore& vectors, const MetadataStore& metadata,
                            const SegmentBuildOptions& options, ExecutionContext& execution,
                            BuildCounters& counters) {
    if (const auto status = validate(options.config); !status.ok()) {
        return status;
    }
    const auto stride = padded_dimension(options.config.dimension).value();
    const auto rows = vectors.size();
    if (options.directory.empty() || vectors.dimension() != options.config.dimension ||
        vectors.stride() != stride || rows == 0 || rows > std::numeric_limits<RowId>::max()) {
        return Status{StatusCode::invalid_argument, "invalid static segment directory or shape"};
    }
    if (rows > std::vector<std::uint8_t>().max_size() / stride) {
        return Status{StatusCode::resource_exhausted,
                      "packed segment vectors exceed address space"};
    }
    try {
        if (auto status = write_staged_segment(vectors, metadata, options, execution, counters);
            !status.ok()) {
            return status;
        }
        return segment_io::open_segment(options.directory);
    } catch (const std::bad_alloc&) {
        return Status{StatusCode::resource_exhausted, "static segment allocation failed"};
    } catch (const std::length_error&) {
        return Status{StatusCode::resource_exhausted, "static segment storage is too large"};
    }
}

} // namespace vdb::clustering
