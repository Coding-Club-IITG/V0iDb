#include "finalize.hpp"

#include "segment_store.hpp"
#include "vdb/storage.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace vdb::inplace {
namespace {

// The write input borrows these arrays. Blob contents, vectors and hierarchy
// descriptors are borrowed directly from the read guard.
struct FlattenedSegment {
    std::vector<VecId> ids;
    std::vector<std::uint64_t> owned_offsets{0};
    std::vector<RowId> owned_rows;
    std::vector<std::uint64_t> overlap_offsets{0};
    std::vector<RowId> overlap_rows;
    std::vector<CentroidDistance> overlap_distances;
    std::vector<float> radii;
    std::vector<Blob> metadata;
};

Status pack_postings(const SegmentRead& read, CentroidBlock leaves, std::size_t rows,
                     FlattenedSegment& flat) {
    flat.owned_offsets.reserve(leaves.rows + 1);
    flat.overlap_offsets.reserve(leaves.rows + 1);
    flat.owned_rows.reserve(rows);
    flat.radii.reserve(leaves.rows);

    for (std::size_t i = 0; i < leaves.rows; ++i) {
        auto result = read.posting(static_cast<PostingId>(i));
        if (!result.ok()) {
            return result.status();
        }
        const auto& posting = result.value();
        const auto centroid = leaves.data.subspan(i * leaves.stride, leaves.stride);
        if (posting.id != i || !std::ranges::equal(posting.centroid, centroid)) {
            return {StatusCode::failed_precondition, "posting disagrees with hierarchy leaf"};
        }
        if (posting.owned.empty() || posting.owned.size() > rows - flat.owned_rows.size()) {
            return {StatusCode::failed_precondition, "invalid owned row count"};
        }
        if (posting.overlap_rows.size() != posting.overlap_distances.size()) {
            return {StatusCode::failed_precondition, "misaligned posting overlap arrays"};
        }
        if (!std::isfinite(posting.radius) || posting.radius < 0) {
            return {StatusCode::failed_precondition, "invalid posting radius"};
        }

        flat.owned_rows.insert(flat.owned_rows.end(), posting.owned.begin(), posting.owned.end());
        flat.owned_offsets.push_back(flat.owned_rows.size());
        flat.overlap_rows.insert(flat.overlap_rows.end(), posting.overlap_rows.begin(),
                                 posting.overlap_rows.end());
        flat.overlap_distances.insert(flat.overlap_distances.end(),
                                      posting.overlap_distances.begin(),
                                      posting.overlap_distances.end());
        flat.overlap_offsets.push_back(flat.overlap_rows.size());
        flat.radii.push_back(posting.radius); // PostingView already exposes Euclidean radii.
    }
    if (flat.owned_rows.size() != rows) {
        return {StatusCode::failed_precondition, "owned row count does not match vector count"};
    }
    return {};
}

StatusOr<segment_io::SegmentWriteInput>
make_segment_write_input(const SegmentRead& read, const Config& config, FlattenedSegment& flat) {
    const auto& vectors = read.vectors();
    const auto n = vectors.size();
    const auto k = read.posting_count();
    if (n == 0 || n > std::numeric_limits<RowId>::max() || k == 0 || k > n) {
        return Status{StatusCode::failed_precondition, "invalid segment row or posting count"};
    }
    if (vectors.dimension() != config.dimension) {
        return Status{StatusCode::invalid_argument, "segment dimension does not match config"};
    }
    const auto stride = padded_dimension(config.dimension);
    if (!stride.ok()) {
        return stride.status();
    }
    if (vectors.stride() != stride.value() ||
        n > std::numeric_limits<std::size_t>::max() / stride.value()) {
        return Status{StatusCode::failed_precondition, "invalid vector store shape"};
    }
    const auto rows = static_cast<std::size_t>(n);
    const auto hierarchy = read.hierarchy();
    if (hierarchy.levels.empty() || hierarchy.levels.back().centroids.rows != 1) {
        return Status{StatusCode::failed_precondition, "hierarchy must have a single root"};
    }
    const auto& leaves = hierarchy.levels.front().centroids;
    if (leaves.rows != k || leaves.dimension != config.dimension ||
        leaves.stride != stride.value() || leaves.data.size() != k * leaves.stride) {
        return Status{StatusCode::failed_precondition, "invalid hierarchy leaf shape"};
    }

    auto block = vectors.block(0, rows);
    if (!block.ok()) {
        return block.status();
    }
    const auto& data = block.value();
    if (data.rows != rows || data.dimension != config.dimension || data.stride != stride.value() ||
        data.data.size() != rows * data.stride) {
        return Status{StatusCode::failed_precondition, "block disagrees with vector store"};
    }
    if (auto status = pack_postings(read, leaves, rows, flat); !status.ok()) {
        return status;
    }

    const auto& metadata = read.metadata();
    const bool has_metadata = metadata.encoding() != MetadataEncoding::none;
    flat.ids.reserve(rows);
    if (has_metadata) {
        flat.metadata.reserve(rows);
    }
    for (std::size_t i = 0; i < rows; ++i) {
        const auto row = static_cast<RowId>(i);
        auto id = vectors.id(row);
        if (!id.ok()) {
            return id.status();
        }
        flat.ids.push_back(id.value());
        if (has_metadata) {
            auto blob = metadata.at(row);
            if (!blob.ok()) {
                return blob.status();
            }
            flat.metadata.push_back(blob.value());
        }
    }

    segment_io::SegmentWriteInput input;
    input.postings.vectors = data;
    input.postings.ids = flat.ids;
    input.postings.owned = {flat.owned_offsets, flat.owned_rows};
    input.postings.overlap_rows = {flat.overlap_offsets, flat.overlap_rows};
    input.postings.overlap_distances = flat.overlap_distances;
    input.postings.centroids = leaves; // The encoder requires the exact level-zero block.
    input.postings.radii = flat.radii;
    input.postings.rows_clustered = false;
    input.hierarchy = hierarchy;
    input.metadata = flat.metadata;
    return input;
}

// Keep the guard and packed arrays alive through the write, then release them
// before mapping the persisted files.
Status write_staged_segment(const Segment& segment, const FinalizeOptions& options) {
    const auto id = segment.id();
    if (id != options.segment_id) {
        return Status{StatusCode::invalid_argument, "segment ID does not match options"};
    }
    if (options.level != 0) {
        return Status{StatusCode::invalid_argument, "only level-zero persistence is supported"};
    }
    if (options.staging_directory.empty()) {
        return Status{StatusCode::invalid_argument, "staging_directory must be nonempty"};
    }
    if (auto status = validate(options.config); !status.ok()) {
        return status;
    }

    auto guard = segment.read();
    if (!guard.ok()) {
        return guard.status();
    }
    if (!guard.value()) {
        return Status{StatusCode::internal, "null segment read guard"};
    }
    FlattenedSegment flat;
    auto input = make_segment_write_input(*guard.value(), options.config, flat);
    if (!input.ok()) {
        return input.status();
    }

    const auto& directory = options.staging_directory;
    const segment_io::SegmentWriteOptions write_options{id, options.level, options.config};
    return options.files
               ? segment_io::write_segment(directory, input.value(), write_options, *options.files)
               : segment_io::write_segment(directory, input.value(), write_options);
}

} // namespace

StatusOr<std::shared_ptr<const Segment>> persist_segment(const Segment& segment,
                                                         const FinalizeOptions& options) {
    if (auto status = write_staged_segment(segment, options); !status.ok()) {
        return status;
    }
    const auto& directory = options.staging_directory;
    return options.files ? segment_io::open_segment(directory, *options.files)
                         : segment_io::open_segment(directory);
}

} // namespace vdb::inplace
