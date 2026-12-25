#pragma once

// Sealing the active segment into an immutable Level-0 Segment (insert side, Shridhar).
//
// GOLDEN RULE (TeamLayoutAndPlan, docs/interfaces.md):
//   finalize() writes the sealed segment files + manifest, marks the segment
//   immutable, and hands a read-only Segment handle to LSM. It computes ZERO
//   distances and performs ZERO clustering or centroid/radius recomputation.
//
// Responsibilities:
//   - Validate ActiveState shape and hierarchy readiness without computing math.
//   - Pack per-posting vectors into flat CSR arrays and convert stored squared
//     radii (Posting::radius_sq) to unsquared Euclidean radii for centroids.bin.
//   - Export using the exact level-0 centroid block from hierarchy.view() with
//     rows_clustered = false (Level-0 segments retain insertion order).
//   - Persist via vdb::segment_io::write_segment into LSM's unpublished staging
//     directory, then reopen read-only via vdb::segment_io::open_segment.
//
// Caller contract (MutableSegment::finalize):
//   - Acquire the active segment's exclusive write lock before calling.
//   - Reject if already sealed (seal once, never twice).
//   - Only flip `sealed_ = true` after finalize_active_segment() returns ok().
//   - Keep ActiveState storage alive while any pre-existing SegmentRead guards
//     remain open; LSM owns directory fsync, atomic manifest swap, and cleanup.

#include "active_state.hpp"

#include "segment_store.hpp"

#include "vdb/config.hpp"
#include "vdb/segment.hpp"
#include "vdb/status.hpp"
#include "vdb/storage.hpp"
#include "vdb/types.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace vdb::inplace {

struct FinalizeOptions {
    SegmentId segment_id = 0;
    std::uint32_t level = 0;                 // Newly sealed active segments enter at level 0.
    Config config;                           // Persistent DB configuration recorded in manifest.
    std::filesystem::path staging_directory; // Unpublished directory on the index filesystem.
    // Optional test seam (in-memory FileAccess); nullptr uses production platform files.
    segment_io::FileAccess* files = nullptr;
};

// Owns the flat CSR buffers, external ID copy, unsquared radii, and borrowed
// metadata spans needed by segment_io::SegmentWriteInput during serialization.
// Kept alive for the duration of segment_io::write_segment().
struct FlattenedSegment {
    std::vector<VecId> ids;
    std::vector<std::uint64_t> owned_offsets;
    std::vector<RowId> owned_rows;
    std::vector<std::uint64_t> overlap_offsets;
    std::vector<RowId> overlap_rows;
    std::vector<CentroidDistance> overlap_distances;
    std::vector<float> radii; // Unsquared Euclidean radii: sqrt(Posting::radius_sq).
    std::vector<Blob> metadata;
};

// Validates ActiveState shape and options before touching the filesystem.
// Rejects empty segments, mismatched dimensions, misaligned overlap arrays, or
// non-finite radii. Computes zero distances.
[[nodiscard]] Status validate_for_finalize(const ActiveState& state,
                                           const FinalizeOptions& options);

// Ensures state.hierarchy.view() has an up-to-date exported snapshot matching
// state.posting_count() before serialization. Calls hierarchy_export() if needed.
[[nodiscard]] Status ensure_hierarchy_ready(ActiveState& state);

// Packs ActiveState's per-posting vectors into flat CSR arrays and converts
// squared radii to unsquared Euclidean radii. Pure copy/sqrt — zero distances.
// Passing an empty `metadata` span produces MetadataEncoding::none (no files).
[[nodiscard]] StatusOr<FlattenedSegment> pack_for_finalize(const ActiveState& state,
                                                           std::span<const Blob> metadata = {});

// Convenience overload that collects borrowed Blob spans from a MetadataStore
// (returns empty metadata when `metadata == nullptr` or encoding is `none`).
[[nodiscard]] StatusOr<FlattenedSegment> pack_for_finalize(const ActiveState& state,
                                                           const MetadataStore* metadata);

// Assembles the non-owning SegmentWriteInput referencing `state` and `flat`.
// Both `state` and `flat` must outlive the returned view.
// Uses the exact level-0 centroid block from state.hierarchy.view() and sets
// rows_clustered = false.
[[nodiscard]] StatusOr<segment_io::SegmentWriteInput>
make_segment_write_input(const ActiveState& state, const FlattenedSegment& flat);

// Main sealing entry point called by MutableSegment::finalize() under the active
// segment's exclusive write lock. Validates, packs, writes + verifies CRCs into
// options.staging_directory, and returns the opened immutable read-only Segment.
// Reads no vectors for math and computes zero distances.
[[nodiscard]] StatusOr<std::shared_ptr<const Segment>>
finalize_active_segment(ActiveState& state, std::span<const Blob> metadata,
                        const FinalizeOptions& options);

// Convenience overload accepting a MetadataStore* (nullable for MetadataEncoding::none).
[[nodiscard]] StatusOr<std::shared_ptr<const Segment>>
finalize_active_segment(ActiveState& state, const MetadataStore* metadata,
                        const FinalizeOptions& options);

} // namespace vdb::inplace
