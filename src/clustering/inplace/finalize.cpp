#include "finalize.hpp"

#include "hierarchy_patch.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>

namespace vdb::inplace {
namespace {

Status bad_arg(const std::string& message) {
    return {StatusCode::invalid_argument, "finalize: " + message};
}

Status precondition(const std::string& message) {
    return {StatusCode::failed_precondition, "finalize: " + message};
}

Status internal_err(const std::string& message) {
    return {StatusCode::internal, "finalize: " + message};
}

} // namespace

Status validate_for_finalize(const ActiveState& state, const FinalizeOptions& options) {
    if (Status s = validate(options.config); !s.ok()) {
        return s;
    }
    if (options.staging_directory.empty()) {
        return bad_arg("staging_directory must be nonempty");
    }
    const std::size_t n = state.row_count();
    const std::size_t k = state.posting_count();
    if (n == 0 || k == 0) {
        return precondition("cannot finalize an empty active segment");
    }
    if (n > std::numeric_limits<RowId>::max()) {
        return precondition("active segment exceeds RowId limit");
    }
    if (state.rows.size() != n) {
        return {StatusCode::internal, "finalize: state.rows size does not match row_count()"};
    }
    if (state.params().dimension != options.config.dimension) {
        return bad_arg("active segment dimension does not match config");
    }
    if (state.hierarchy.root == invalid_node) {
        return precondition("routing hierarchy is not initialized");
    }

    std::size_t total_owned = 0;
    for (std::size_t p = 0; p < k; ++p) {
        const Posting& post = state.postings[p];
        if (post.owned.empty()) {
            return precondition("posting " + std::to_string(p) + " has no owned rows");
        }
        if (post.overlap_rows.size() != post.overlap_distances.size()) {
            return internal_err("posting " + std::to_string(p) + " has misaligned overlap arrays");
        }
        if (!std::isfinite(post.radius_sq) || post.radius_sq < 0.0F) {
            return {StatusCode::internal,
                    "finalize: posting " + std::to_string(p) + " has invalid radius_sq"};
        }
        if (post.centroid.size() != state.stride()) {
            return {StatusCode::internal,
                    "finalize: posting " + std::to_string(p) + " centroid stride mismatch"};
        }
        total_owned += post.owned.size();
    }
    if (total_owned != n) {
        return {StatusCode::internal, "finalize: owned row count (" + std::to_string(total_owned) +
                                          ") does not match row_count (" + std::to_string(n) + ")"};
    }
    return {};
}

Status ensure_hierarchy_ready(ActiveState& state) {
    if (state.hierarchy.root == invalid_node) {
        return precondition("routing hierarchy is not initialized");
    }
    if (!state.hierarchy.snapshot || state.hierarchy.view().levels.empty() ||
        state.hierarchy.view().levels[0].centroids.rows != state.posting_count()) {
        hierarchy_export(state);
    }
    const routing::HierarchyView view = state.hierarchy.view();
    if (view.levels.empty()) {
        return {StatusCode::internal, "finalize: exported hierarchy has no levels"};
    }
    if (view.levels[0].centroids.rows != state.posting_count()) {
        return {StatusCode::internal,
                "finalize: hierarchy level-0 centroid count does not match posting_count"};
    }
    return {};
}

StatusOr<FlattenedSegment> pack_for_finalize(const ActiveState& state,
                                             std::span<const Blob> metadata) {
    const std::size_t n = state.row_count();
    const std::size_t k = state.posting_count();
    if (!metadata.empty() && metadata.size() != n) {
        return bad_arg("metadata span must be empty or match row_count()");
    }

    std::size_t total_owned = 0;
    std::size_t total_overlap = 0;
    for (std::size_t p = 0; p < k; ++p) {
        const Posting& post = state.postings[p];
        if (post.overlap_rows.size() != post.overlap_distances.size()) {
            return internal_err("posting " + std::to_string(p) + " has misaligned overlap arrays");
        }
        total_owned += post.owned.size();
        total_overlap += post.overlap_rows.size();
    }

    FlattenedSegment flat;
    flat.ids.resize(n);
    for (std::size_t r = 0; r < n; ++r) {
        flat.ids[r] = state.external_id(static_cast<RowId>(r));
    }

    flat.owned_offsets.reserve(k + 1);
    flat.owned_rows.reserve(total_owned);
    flat.overlap_offsets.reserve(k + 1);
    flat.overlap_rows.reserve(total_overlap);
    flat.overlap_distances.reserve(total_overlap);
    flat.radii.reserve(k);

    flat.owned_offsets.push_back(0);
    flat.overlap_offsets.push_back(0);
    for (std::size_t p = 0; p < k; ++p) {
        const Posting& post = state.postings[p];
        flat.owned_rows.insert(flat.owned_rows.end(), post.owned.begin(), post.owned.end());
        flat.owned_offsets.push_back(static_cast<std::uint64_t>(flat.owned_rows.size()));

        flat.overlap_rows.insert(flat.overlap_rows.end(), post.overlap_rows.begin(),
                                 post.overlap_rows.end());
        flat.overlap_distances.insert(flat.overlap_distances.end(), post.overlap_distances.begin(),
                                      post.overlap_distances.end());
        flat.overlap_offsets.push_back(static_cast<std::uint64_t>(flat.overlap_rows.size()));

        // ActiveState stores squared radii; segment_io::PostingDataView expects unsquared radii.
        flat.radii.push_back(std::sqrt(post.radius_sq));
    }

    if (!metadata.empty()) {
        flat.metadata.assign(metadata.begin(), metadata.end());
    }
    return flat;
}

StatusOr<FlattenedSegment> pack_for_finalize(const ActiveState& state,
                                             const MetadataStore* metadata) {
    if (metadata == nullptr || metadata->encoding() == MetadataEncoding::none) {
        return pack_for_finalize(state, std::span<const Blob>{});
    }
    const std::size_t n = state.row_count();
    std::vector<Blob> blobs;
    blobs.reserve(n);
    for (std::size_t r = 0; r < n; ++r) {
        auto blob = metadata->at(static_cast<RowId>(r));
        if (!blob.ok()) {
            return blob.status();
        }
        blobs.push_back(blob.value());
    }
    return pack_for_finalize(state, std::span<const Blob>(blobs));
}

StatusOr<segment_io::SegmentWriteInput> make_segment_write_input(const ActiveState& state,
                                                                 const FlattenedSegment& flat) {
    const std::size_t n = state.row_count();
    const std::size_t k = state.posting_count();
    if (n == 0 || k == 0) {
        return precondition("cannot build SegmentWriteInput for an empty active segment");
    }
    const routing::HierarchyView hierarchy = state.hierarchy.view();
    if (hierarchy.levels.empty() || hierarchy.levels[0].centroids.rows != k) {
        return precondition("hierarchy snapshot is missing or stale; call ensure_hierarchy_ready");
    }

    const std::uint32_t dim = state.params().dimension;
    const std::uint32_t stride = state.stride();
    if (n > std::numeric_limits<std::size_t>::max() / stride) {
        return internal_err("vector byte span overflow");
    }
    // ActiveState stores padded rows contiguously; state.row(0) is the base pointer when n > 0.
    const std::span<const std::uint8_t> vector_data(state.row(0), n * stride);

    segment_io::SegmentWriteInput input;
    input.postings.vectors = VectorBlock{vector_data, n, dim, stride};
    input.postings.ids = flat.ids;
    input.postings.owned = CsrView<RowId>{flat.owned_offsets, flat.owned_rows};
    input.postings.overlap_rows = CsrView<RowId>{flat.overlap_offsets, flat.overlap_rows};
    input.postings.overlap_distances = flat.overlap_distances;
    // Reuse the exact level-0 centroid block exported by the hierarchy so centroids.bin and
    // hierarchy.bin agree bit-for-bit (docs/inplace_split_repair.md).
    input.postings.centroids = hierarchy.levels[0].centroids;
    input.postings.radii = flat.radii;
    // Level-0 finalized segments preserve insertion order; static merges set true.
    input.postings.rows_clustered = false;
    input.hierarchy = hierarchy;
    input.metadata = flat.metadata;
    return input;
}

StatusOr<std::shared_ptr<const Segment>> finalize_active_segment(ActiveState& state,
                                                                 std::span<const Blob> metadata,
                                                                 const FinalizeOptions& options) {
    if (Status s = validate_for_finalize(state, options); !s.ok()) {
        return s;
    }
    if (Status s = ensure_hierarchy_ready(state); !s.ok()) {
        return s;
    }

    auto flat = pack_for_finalize(state, metadata);
    if (!flat.ok()) {
        return flat.status();
    }
    auto input = make_segment_write_input(state, flat.value());
    if (!input.ok()) {
        return input.status();
    }

    segment_io::SegmentWriteOptions write_options;
    write_options.id = options.segment_id;
    write_options.level = options.level;
    write_options.config = options.config;

    Status write_status =
        options.files != nullptr
            ? segment_io::write_segment(options.staging_directory, input.value(), write_options,
                                        *options.files)
            : segment_io::write_segment(options.staging_directory, input.value(), write_options);
    if (!write_status.ok()) {
        return write_status;
    }

    return options.files != nullptr
               ? segment_io::open_segment(options.staging_directory, *options.files)
               : segment_io::open_segment(options.staging_directory);
}

StatusOr<std::shared_ptr<const Segment>> finalize_active_segment(ActiveState& state,
                                                                 const MetadataStore* metadata,
                                                                 const FinalizeOptions& options) {
    if (metadata == nullptr || metadata->encoding() == MetadataEncoding::none) {
        return finalize_active_segment(state, std::span<const Blob>{}, options);
    }
    if (Status s = validate_for_finalize(state, options); !s.ok()) {
        return s;
    }
    const std::size_t n = state.row_count();
    std::vector<Blob> blobs;
    blobs.reserve(n);
    for (std::size_t r = 0; r < n; ++r) {
        auto blob = metadata->at(static_cast<RowId>(r));
        if (!blob.ok()) {
            return blob.status();
        }
        blobs.push_back(blob.value());
    }
    return finalize_active_segment(state, std::span<const Blob>(blobs), options);
}

} // namespace vdb::inplace
