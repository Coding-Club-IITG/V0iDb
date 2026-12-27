#include "merge.hpp"

#include "internals/platform/platform.h"
#include "internals/segment_store.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <new>
#include <system_error>
#include <unordered_set>
#include <utility>

namespace vdb::lsm {
namespace {

void accumulate_counters(Counters& dst, const Counters& src) noexcept {
    dst.scan_distances += src.scan_distances;
    dst.centroid_distances += src.centroid_distances;
    dst.pages_touched += src.pages_touched;
    dst.vectors_scanned += src.vectors_scanned;
    dst.postings_scanned += src.postings_scanned;
    dst.displaced_vectors += src.displaced_vectors;
    dst.splits += src.splits;
    dst.repair_candidates += src.repair_candidates;
    dst.boundary_checks += src.boundary_checks;
    dst.boundary_misses += src.boundary_misses;
    dst.retained_candidates_exhausted += src.retained_candidates_exhausted;
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
Status validate_segment_dir_cleanly_moved(const std::filesystem::path& staging_dir,
                                          const std::filesystem::path& final_dir) {
    std::error_code ec;
    if (std::filesystem::exists(final_dir, ec)) {
        std::filesystem::remove_all(final_dir, ec);
    }
    std::filesystem::rename(staging_dir, final_dir, ec);
    if (ec) {
        return {StatusCode::io_error, "failed to promote staged segment: " + ec.message()};
    }
    if (!final_dir.parent_path().empty()) {
        if (auto st = vdb::internals::platform::sync_directory(final_dir.parent_path()); !st.ok()) {
            return st;
        }
    }
    return {};
}

class PlatformFileAccess final : public vdb::segment_io::FileAccess {
  public:
    StatusOr<std::unique_ptr<WritableFile>> create_new(const std::filesystem::path& path) override {
        return WritableFile::create_new(path);
    }
    StatusOr<std::unique_ptr<MappedFile>>
    open_readonly(const std::filesystem::path& path) override {
        return MappedFile::open_readonly(path);
    }
};

} // namespace

CompositeVectorStore::CompositeVectorStore(
    Layout layout, std::shared_ptr<const std::vector<std::unique_ptr<SegmentRead>>> guards,
    std::shared_ptr<const std::vector<SurvivingRowRef>> rows, std::size_t max_scratch_bytes)
    : dimension_(layout.dimension), stride_(layout.stride), max_scratch_bytes_(max_scratch_bytes),
      guards_(std::move(guards)), rows_(std::move(rows)) {}

std::uint64_t CompositeVectorStore::size() const noexcept {
    return rows_->size();
}

std::uint32_t CompositeVectorStore::dimension() const noexcept {
    return dimension_;
}

std::uint32_t CompositeVectorStore::stride() const noexcept {
    return stride_;
}

StatusOr<VectorView> CompositeVectorStore::at(RowId row) const {
    if (row >= rows_->size()) {
        return Status{StatusCode::not_found, "composite row out of range"};
    }
    const SurvivingRowRef& ref = (*rows_)[row];
    return (*guards_)[ref.guard_index]->vectors().at(ref.local_row);
}

StatusOr<VectorBlock> CompositeVectorStore::block(RowId first, std::size_t count) const {
    if (std::size_t{first} > rows_->size() || count > rows_->size() - std::size_t{first}) {
        return Status{StatusCode::not_found, "composite block out of range"};
    }
    if (count == 0U) {
        return VectorBlock{{}, 0U, dimension_, stride_};
    }

    // Zero-copy fast path when the requested range is strictly contiguous in one input segment.
    const SurvivingRowRef& head = (*rows_)[first];
    bool contiguous = true;
    for (std::size_t i = 1; i < count; ++i) {
        const SurvivingRowRef& cur = (*rows_)[std::size_t{first} + i];
        if (cur.guard_index != head.guard_index ||
            cur.local_row != static_cast<RowId>(head.local_row + i)) {
            contiguous = false;
            break;
        }
    }
    if (contiguous) {
        return (*guards_)[head.guard_index]->vectors().block(head.local_row, count);
    }

    const BlockKey key{first, count};
    if (count > std::numeric_limits<std::size_t>::max() / stride_) {
        return Status{StatusCode::resource_exhausted, "composite block byte size overflow"};
    }
    const std::size_t total_bytes = count * stride_;
    if (total_bytes > std::numeric_limits<std::size_t>::max() - block_alignment) {
        return Status{StatusCode::resource_exhausted, "composite block alignment overflow"};
    }
    const std::size_t alloc_bytes = total_bytes + block_alignment;

    {
        std::lock_guard<std::mutex> lock(scratch_mu_);
        if (const auto it = scratch_index_.find(key); it != scratch_index_.end()) {
            return VectorBlock{it->second->aligned_view, count, dimension_, stride_};
        }
        // Account for both committed and in-flight allocations before allocating so concurrent
        // callers cannot exceed max_scratch_bytes_. Backing storage is never evicted while this
        // store lives, keeping every returned VectorBlock span valid.
        if (alloc_bytes > max_scratch_bytes_ ||
            current_scratch_bytes_ > max_scratch_bytes_ - alloc_bytes ||
            reserved_scratch_bytes_ > max_scratch_bytes_ - alloc_bytes - current_scratch_bytes_) {
            return Status{StatusCode::resource_exhausted,
                          "composite block scratch budget exceeded"};
        }
        reserved_scratch_bytes_ += alloc_bytes;
    }

    struct ScratchReservation {
        std::mutex& mu;
        std::size_t& reserved;
        std::size_t bytes;
        bool active = true;
        void release_locked() noexcept {
            if (active) {
                reserved -= bytes;
                active = false;
            }
        }
        ~ScratchReservation() {
            if (!active) {
                return;
            }
            try {
                std::lock_guard<std::mutex> lock(mu);
                release_locked();
            } catch (...) { // NOLINT(bugprone-empty-catch)
                // Unwinding cleanup must not terminate.
            }
        }
    } reservation{scratch_mu_, reserved_scratch_bytes_, alloc_bytes, true};

    try {
        auto buf = std::make_unique<AlignedBlockBuffer>();
        buf->key = key;
        buf->storage.resize(alloc_bytes);
        const auto raw_addr = reinterpret_cast<std::uintptr_t>(buf->storage.data());
        const std::size_t misalign = raw_addr % block_alignment;
        const std::size_t shift = misalign == 0U ? 0U : (block_alignment - misalign);
        std::uint8_t* aligned_ptr = buf->storage.data() + shift;

        std::size_t offset_rows = 0;
        while (offset_rows < count) {
            const SurvivingRowRef& run_head = (*rows_)[std::size_t{first} + offset_rows];
            std::size_t run_len = 1;
            while (offset_rows + run_len < count) {
                const SurvivingRowRef& next_ref =
                    (*rows_)[std::size_t{first} + offset_rows + run_len];
                if (next_ref.guard_index != run_head.guard_index ||
                    next_ref.local_row != static_cast<RowId>(run_head.local_row + run_len)) {
                    break;
                }
                ++run_len;
            }
            auto run_blk_or =
                (*guards_)[run_head.guard_index]->vectors().block(run_head.local_row, run_len);
            if (!run_blk_or.ok()) {
                return run_blk_or.status();
            }
            const std::size_t expected_run_bytes = run_len * stride_;
            if (run_blk_or.value().data.size() != expected_run_bytes) {
                return Status{StatusCode::invalid_argument,
                              "composite source run size does not match stride"};
            }
            std::copy(run_blk_or.value().data.begin(), run_blk_or.value().data.end(),
                      aligned_ptr + static_cast<std::ptrdiff_t>(offset_rows * stride_));
            offset_rows += run_len;
        }
        buf->aligned_view = std::span<const std::uint8_t>(aligned_ptr, total_bytes);

        std::lock_guard<std::mutex> lock(scratch_mu_);
        reservation.release_locked();
        if (const auto existing = scratch_index_.find(key); existing != scratch_index_.end()) {
            return VectorBlock{existing->second->aligned_view, count, dimension_, stride_};
        }
        const AlignedBlockBuffer* raw_ptr = buf.get();
        const std::size_t entry_bytes = buf->storage.size();
        scratch_blocks_.push_back(std::move(buf));
        try {
            scratch_index_.emplace(key, raw_ptr);
        } catch (...) {
            scratch_blocks_.pop_back();
            throw;
        }
        current_scratch_bytes_ += entry_bytes;
        return VectorBlock{raw_ptr->aligned_view, count, dimension_, stride_};
    } catch (const std::bad_alloc&) {
        return Status{StatusCode::resource_exhausted, "unable to allocate composite block"};
    }
}

std::size_t CompositeVectorStore::cached_block_count() const {
    std::lock_guard<std::mutex> lock(scratch_mu_);
    return scratch_blocks_.size();
}

std::size_t CompositeVectorStore::cached_scratch_bytes() const {
    std::lock_guard<std::mutex> lock(scratch_mu_);
    return current_scratch_bytes_;
}

StatusOr<VecId> CompositeVectorStore::id(RowId row) const {
    if (row >= rows_->size()) {
        return Status{StatusCode::not_found, "composite row out of range"};
    }
    return (*rows_)[row].external_id;
}

CompositeMetadataStore::CompositeMetadataStore(
    MetadataEncoding encoding,
    std::shared_ptr<const std::vector<std::unique_ptr<SegmentRead>>> guards,
    std::shared_ptr<const std::vector<SurvivingRowRef>> rows)
    : encoding_(encoding), guards_(std::move(guards)), rows_(std::move(rows)) {}

MetadataEncoding CompositeMetadataStore::encoding() const noexcept {
    return encoding_;
}

StatusOr<Blob> CompositeMetadataStore::at(RowId row) const {
    if (row >= rows_->size()) {
        return Status{StatusCode::not_found, "composite metadata row out of range"};
    }
    const SurvivingRowRef& ref = (*rows_)[row];
    return (*guards_)[ref.guard_index]->metadata().at(ref.local_row);
}

StatusOr<CompositeMergeView> CompositeMergeView::create(std::span<const MergeInputSegment> inputs,
                                                        const Tombstones* tombstones,
                                                        std::uint32_t expected_dimension) {
    if (inputs.empty()) {
        return Status{StatusCode::invalid_argument, "merge requires at least one input segment"};
    }
    const auto expected_stride_or = lsm_padded_dimension(expected_dimension);
    if (!expected_stride_or.ok()) {
        return expected_stride_or.status();
    }
    const std::uint32_t expected_stride = expected_stride_or.value();

    try {
        auto guards = std::make_shared<std::vector<std::unique_ptr<SegmentRead>>>();
        guards->reserve(inputs.size());
        auto surviving_rows = std::make_shared<std::vector<SurvivingRowRef>>();

        std::vector<VecId> reclaimed;
        std::unordered_set<VecId> seen_surviving_ids;
        std::uint64_t metadata_populated = 0;

        for (std::size_t idx = 0; idx < inputs.size(); ++idx) {
            const MergeInputSegment& input = inputs[idx];
            if (!input.segment) {
                return Status{StatusCode::invalid_argument, "merge input segment is null"};
            }
            auto read_or = input.segment->read();
            if (!read_or.ok()) {
                return read_or.status();
            }
            guards->push_back(std::move(read_or).value());
            const SegmentRead& guard = *guards->back();
            const VectorStore& vecs = guard.vectors();
            const MetadataStore& metas = guard.metadata();

            if (vecs.dimension() != expected_dimension || vecs.stride() != expected_stride) {
                return Status{StatusCode::invalid_argument,
                              "merge input dimension or stride mismatch"};
            }
            if (vecs.size() > std::numeric_limits<RowId>::max()) {
                return Status{StatusCode::invalid_argument, "merge input row count exceeds RowId"};
            }

            const auto guard_idx = static_cast<std::uint32_t>(idx);
            for (std::uint64_t r = 0; r < vecs.size(); ++r) {
                const auto row = static_cast<RowId>(r);
                auto ext_id_or = vecs.id(row);
                if (!ext_id_or.ok()) {
                    return ext_id_or.status();
                }
                const VecId ext_id = ext_id_or.value();
                if (tombstones != nullptr && tombstones->contains(ext_id)) {
                    reclaimed.push_back(ext_id);
                    continue;
                }
                if (!seen_surviving_ids.insert(ext_id).second) {
                    return Status{StatusCode::corrupt_data,
                                  "duplicate surviving vector id across merge inputs"};
                }
                if (surviving_rows->size() >= std::numeric_limits<RowId>::max()) {
                    return Status{StatusCode::resource_exhausted,
                                  "merged segment row count exceeds 2^32 - 1"};
                }
                if (metas.encoding() != MetadataEncoding::none) {
                    auto meta_or = metas.at(row);
                    if (!meta_or.ok()) {
                        return meta_or.status();
                    }
                    if (!meta_or.value().empty()) {
                        ++metadata_populated;
                    }
                }
                surviving_rows->push_back(SurvivingRowRef{
                    .guard_index = guard_idx,
                    .local_row = row,
                    .external_id = ext_id,
                });
            }
        }

        const std::uint64_t total_surviving = surviving_rows->size();
        const MetadataEncoding meta_mode =
            metadata_populated == 0U ? MetadataEncoding::none
                                     : (metadata_populated >= total_surviving - metadata_populated
                                            ? MetadataEncoding::dense
                                            : MetadataEncoding::sparse);

        CompositeMergeView view;
        view.surviving_count = total_surviving;
        view.reclaimed_ids = std::move(reclaimed);
        view.vectors = std::make_unique<CompositeVectorStore>(
            CompositeVectorStore::Layout{expected_dimension, expected_stride}, guards,
            surviving_rows);
        view.metadata = std::make_unique<CompositeMetadataStore>(meta_mode, std::move(guards),
                                                                 std::move(surviving_rows));
        return view;
    } catch (const std::bad_alloc&) {
        return Status{StatusCode::resource_exhausted, "unable to prepare composite merge view"};
    }
}

PersistentMergeBackend::PersistentMergeBackend(PersistentMergeBackendOptions options)
    : options_(std::move(options)) {}

StatusOr<std::shared_ptr<PersistentMergeBackend>>
PersistentMergeBackend::create(PersistentMergeBackendOptions options) {
    if (auto st = validate_lsm_config(options.config); !st.ok()) {
        return st;
    }
    if (!options.builder) {
        return Status{StatusCode::invalid_argument, "segment builder is required"};
    }
    if (options.foreground_pool == nullptr || options.background_pool == nullptr) {
        return Status{StatusCode::invalid_argument, "foreground and background pools are required"};
    }
    if (!options.coordinator) {
        return Status{StatusCode::invalid_argument, "persistence coordinator is required"};
    }
    return std::shared_ptr<PersistentMergeBackend>(new PersistentMergeBackend(std::move(options)));
}

MergeTaskResult PersistentMergeBackend::execute(const MergeTaskSpec& spec) {
    MergeTaskResult result;
    auto view_or =
        CompositeMergeView::create(spec.inputs, spec.tombstones.get(), options_.config.dimension);
    if (!view_or.ok()) {
        result.state = MergeOutcomeState::failed_before_commit;
        result.status = view_or.status();
        return result;
    }
    CompositeMergeView view = std::move(view_or).value();
    result.reclaimed_ids = std::move(view.reclaimed_ids);
    result.reclaimed_through_lsn = spec.snapshot_wal_lsn;

    std::vector<SegmentId> retired_ids;
    retired_ids.reserve(spec.inputs.size());
    for (const auto& in : spec.inputs) {
        retired_ids.push_back(in.id);
    }

    if (view.surviving_count == 0U) {
        MergePublishRequest req;
        req.job_id = spec.job_id;
        req.retired_input_ids = std::move(retired_ids);
        req.reclaimed_ids = result.reclaimed_ids;
        req.reclaimed_through_lsn = spec.snapshot_wal_lsn;
        req.next_segment_id_hint = spec.output_id + 1U;
        const MergeCommitResult commit_res = options_.coordinator->commit_merge_with_outcome(req);
        if (!commit_res.status.ok()) {
            result.state = commit_res.outcome;
            result.status = commit_res.status;
            return result;
        }
        result.state = MergeOutcomeState::succeeded_committed;
        result.empty_replacement = true;
        return result;
    }

    const std::uint64_t attempt = staging_attempt_.fetch_add(1U, std::memory_order_relaxed);
    const std::filesystem::path staging_dir =
        options_.coordinator->index_dir() / "staging" /
        ("seg_" + std::to_string(spec.output_id) + "_" + std::to_string(attempt));
    auto cleanup_dir = [](const std::filesystem::path& p) {
        std::error_code ec;
        std::filesystem::remove_all(p, ec);
    };

    std::error_code dir_ec;
    std::filesystem::create_directories(staging_dir, dir_ec);
    if (dir_ec) {
        result.state = MergeOutcomeState::failed_before_commit;
        result.status = {StatusCode::io_error,
                         "failed to create merge staging directory: " + dir_ec.message()};
        return result;
    }

    SegmentBuildOptions build_opts;
    build_opts.config = options_.config;
    build_opts.id = spec.output_id;
    build_opts.level = spec.output_level;
    build_opts.directory = staging_dir;

    ExecutionContext exec{*options_.foreground_pool, *options_.background_pool};
    BuildCounters build_counters;
    auto built_or =
        options_.builder->build(*view.vectors, *view.metadata, build_opts, exec, build_counters);
    if (!built_or.ok()) {
        cleanup_dir(staging_dir);
        result.state = MergeOutcomeState::failed_before_commit;
        result.status = built_or.status();
        return result;
    }

    std::shared_ptr<const Segment> replacement = std::move(built_or).value();
    if (!replacement || replacement->id() != spec.output_id) {
        cleanup_dir(staging_dir);
        result.state = MergeOutcomeState::failed_before_commit;
        result.status = {StatusCode::internal, "builder returned invalid replacement segment"};
        return result;
    }

    const std::filesystem::path final_dir = options_.coordinator->segment_path(spec.output_id);
    const bool has_on_disk_segment = std::filesystem::exists(staging_dir / "manifest.json", dir_ec);
    std::filesystem::path tracked_dir;

    if (has_on_disk_segment) {
        if (options_.verify_on_disk_output || options_.require_on_disk_segments) {
            PlatformFileAccess files;
            if (auto st = vdb::segment_io::verify_segment_files(staging_dir, files); !st.ok()) {
                cleanup_dir(staging_dir);
                result.state = MergeOutcomeState::failed_before_commit;
                result.status = st;
                return result;
            }
        }
        // Release the builder's Segment handle before promoting/reopening on Windows.
        replacement.reset();
        if (auto st = validate_segment_dir_cleanly_moved(staging_dir, final_dir); !st.ok()) {
            cleanup_dir(staging_dir);
            result.state = MergeOutcomeState::failed_before_commit;
            result.status = st;
            return result;
        }
        auto reopened_or = vdb::segment_io::open_segment(final_dir);
        if (!reopened_or.ok()) {
            cleanup_dir(final_dir);
            result.state = MergeOutcomeState::failed_before_commit;
            result.status = reopened_or.status();
            return result;
        }
        replacement = std::move(reopened_or).value();
        tracked_dir = final_dir;
    } else if (options_.require_on_disk_segments) {
        cleanup_dir(staging_dir);
        result.state = MergeOutcomeState::failed_before_commit;
        result.status = {StatusCode::failed_precondition,
                         "production merge requires builder to write on-disk segment files"};
        return result;
    } else {
        cleanup_dir(staging_dir);
    }

    replacement = options_.coordinator->track_segment_lifetime(std::move(replacement), tracked_dir);

    MergePublishRequest req;
    req.job_id = spec.job_id;
    req.retired_input_ids = std::move(retired_ids);
    req.reclaimed_ids = result.reclaimed_ids;
    req.reclaimed_through_lsn = spec.snapshot_wal_lsn;
    req.next_segment_id_hint = spec.output_id + 1U;
    req.replacement = GlobalSegmentEntry{
        .id = spec.output_id,
        .level = spec.output_level,
        .vector_count = view.surviving_count,
        .live_vectors = view.surviving_count,
        .relative_dir = options_.coordinator->segment_relative_dir(spec.output_id),
    };

    const MergeCommitResult commit_res = options_.coordinator->commit_merge_with_outcome(req);
    if (!commit_res.status.ok()) {
        if (commit_res.outcome == MergeOutcomeState::failed_before_commit && !tracked_dir.empty()) {
            replacement.reset();
            cleanup_dir(tracked_dir);
        }
        result.state = commit_res.outcome;
        result.status = commit_res.status;
        return result;
    }

    {
        std::lock_guard<std::mutex> lock(stats_mu_);
        accumulate_counters(cumulative_counters_.fit, build_counters.fit);
        accumulate_counters(cumulative_counters_.assign, build_counters.assign);
        accumulate_counters(cumulative_counters_.hierarchy, build_counters.hierarchy);
        ++completed_builds_;
    }

    result.state = MergeOutcomeState::succeeded_committed;
    result.replacement = std::move(replacement);
    return result;
}

BuildCounters PersistentMergeBackend::cumulative_build_counters() const {
    std::lock_guard<std::mutex> lock(stats_mu_);
    return cumulative_counters_;
}

std::uint64_t PersistentMergeBackend::completed_builds() const {
    std::lock_guard<std::mutex> lock(stats_mu_);
    return completed_builds_;
}

} // namespace vdb::lsm
