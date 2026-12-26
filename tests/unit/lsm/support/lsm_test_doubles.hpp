#pragma once

// Shared deterministic test doubles for LSM unit, integration, differential,
// and benchmark suites (Jay's shared-mock track).
//
// Provides reusable mocks for:
//   VectorStore, MetadataStore, SegmentRead, Segment, MutableSegment,
//   SegmentBuilder, Wal / WalReplay, ThreadPool, and MergeBackend.

#include "lsm_index.hpp"

#include "vdb/clustering.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vdb::lsm::test {

inline constexpr std::uint32_t compute_padded_stride(std::uint32_t dim) noexcept {
    if (dim == 0U) {
        return 0U;
    }
    const std::uint64_t padded =
        ((static_cast<std::uint64_t>(dim) + dimension_multiple - 1U) / dimension_multiple) *
        dimension_multiple;
    return padded > std::numeric_limits<std::uint32_t>::max() ? 0U
                                                              : static_cast<std::uint32_t>(padded);
}

struct StoredRow {
    VecId id = 0;
    std::vector<std::uint8_t> vec; // Padded to stride with zero-filled tail.
    std::vector<std::byte> meta;
};

class FakeVectorStore final : public VectorStore {
  public:
    FakeVectorStore(std::uint32_t dim, std::uint32_t stride,
                    std::shared_ptr<const std::vector<StoredRow>> rows)
        : dim_(dim), stride_(stride), rows_(std::move(rows)) {
        flat_.reserve(rows_->size() * stride_);
        for (const auto& r : *rows_) {
            flat_.insert(flat_.end(), r.vec.begin(), r.vec.end());
        }
    }

    std::uint64_t size() const noexcept override { return rows_->size(); }
    std::uint32_t dimension() const noexcept override { return dim_; }
    std::uint32_t stride() const noexcept override { return stride_; }

    StatusOr<VectorView> at(RowId row) const override {
        if (row >= rows_->size()) {
            return Status{StatusCode::not_found, "row out of range"};
        }
        return VectorView{flat_.data() + std::size_t{row} * stride_, stride_};
    }

    StatusOr<VectorBlock> block(RowId first, std::size_t count) const override {
        if (std::size_t{first} > rows_->size() || count > rows_->size() - std::size_t{first}) {
            return Status{StatusCode::not_found, "block out of range"};
        }
        return VectorBlock{std::span<const std::uint8_t>{
                               flat_.data() + std::size_t{first} * stride_, count * stride_},
                           count, dim_, stride_};
    }

    StatusOr<VecId> id(RowId row) const override {
        if (row >= rows_->size()) {
            return Status{StatusCode::not_found, "row out of range"};
        }
        return (*rows_)[row].id;
    }

  private:
    std::uint32_t dim_;
    std::uint32_t stride_;
    std::shared_ptr<const std::vector<StoredRow>> rows_;
    std::vector<std::uint8_t> flat_;
};

class FakeMetadataStore final : public MetadataStore {
  public:
    explicit FakeMetadataStore(std::shared_ptr<const std::vector<StoredRow>> rows)
        : rows_(std::move(rows)) {
        for (const auto& r : *rows_) {
            if (!r.meta.empty()) {
                encoding_ = MetadataEncoding::dense;
                break;
            }
        }
    }

    MetadataEncoding encoding() const noexcept override { return encoding_; }

    StatusOr<Blob> at(RowId row) const override {
        if (row >= rows_->size()) {
            return Status{StatusCode::not_found, "row out of range"};
        }
        const auto& bytes = (*rows_)[row].meta;
        return Blob{bytes.data(), bytes.size()};
    }

  private:
    MetadataEncoding encoding_ = MetadataEncoding::none;
    std::shared_ptr<const std::vector<StoredRow>> rows_;
};

class FakeSegmentRead final : public SegmentRead {
  public:
    FakeSegmentRead(std::uint32_t dim, std::uint32_t stride,
                    std::shared_ptr<const std::vector<StoredRow>> rows,
                    std::shared_lock<std::shared_mutex> lock = {})
        : lock_(std::move(lock)), vectors_(dim, stride, rows), metadata_(std::move(rows)) {}

    const VectorStore& vectors() const noexcept override { return vectors_; }
    const MetadataStore& metadata() const noexcept override { return metadata_; }
    routing::HierarchyView hierarchy() const noexcept override { return {}; }
    std::size_t posting_count() const noexcept override { return 0; }
    StatusOr<PostingView> posting(PostingId) const override {
        return Status{StatusCode::not_found, "no postings in fake segment"};
    }

  private:
    std::shared_lock<std::shared_mutex> lock_;
    FakeVectorStore vectors_;
    FakeMetadataStore metadata_;
};

class FakeImmutableSegment final : public Segment {
  public:
    FakeImmutableSegment(SegmentId id, std::uint32_t dim, std::uint32_t stride,
                         std::vector<StoredRow> rows)
        : id_(id), dim_(dim), stride_(stride),
          rows_(std::make_shared<std::vector<StoredRow>>(std::move(rows))) {}

    SegmentId id() const noexcept override { return id_; }

    StatusOr<std::unique_ptr<SegmentRead>> read() const override {
        return std::unique_ptr<SegmentRead>(new FakeSegmentRead(dim_, stride_, rows_));
    }

    const std::vector<StoredRow>& rows() const noexcept { return *rows_; }
    std::uint32_t dimension() const noexcept { return dim_; }
    std::uint32_t stride() const noexcept { return stride_; }

  private:
    SegmentId id_;
    std::uint32_t dim_;
    std::uint32_t stride_;
    std::shared_ptr<const std::vector<StoredRow>> rows_;
};

class FakeMutableSegment final : public MutableSegment {
  public:
    FakeMutableSegment(SegmentId id, std::uint32_t dim)
        : id_(id), dim_(dim), stride_(compute_padded_stride(dim)) {}

    SegmentId id() const noexcept override { return id_; }

    StatusOr<std::unique_ptr<SegmentRead>> read() const override {
        std::shared_lock<std::shared_mutex> lock(rw_mu_);
        auto copy = std::make_shared<std::vector<StoredRow>>(rows_);
        return std::unique_ptr<SegmentRead>(
            new FakeSegmentRead(dim_, stride_, std::move(copy), std::move(lock)));
    }

    Status insert(VectorView vector, VecId id, Blob metadata, Counters& counters) override {
        std::unique_lock<std::shared_mutex> lock(rw_mu_);
        ++insert_calls_;
        if (fail_insert_) {
            return {StatusCode::io_error, "injected mutable insert failure"};
        }
        if (finalized_) {
            return {StatusCode::failed_precondition, "segment already finalized"};
        }
        if (dim_ == 0U || stride_ < dim_) {
            return {StatusCode::invalid_argument, "dimension must be positive"};
        }
        if (vector.size() != dim_) {
            return {StatusCode::invalid_argument, "dimension mismatch"};
        }
        StoredRow row;
        row.id = id;
        row.vec.assign(stride_, 0);
        std::copy(vector.begin(), vector.end(), row.vec.begin());
        row.meta.assign(metadata.begin(), metadata.end());
        rows_.push_back(std::move(row));
        ++counters.boundary_checks;
        return {};
    }

    Status insert_batch(std::span<const std::uint8_t> vectors, std::span<const VecId> ids,
                        std::span<const Blob> metadata, Counters& counters) override {
        if (dim_ == 0U || stride_ < dim_) {
            return {StatusCode::invalid_argument, "dimension must be positive"};
        }
        if (ids.empty()) {
            if (!vectors.empty() || !metadata.empty()) {
                return {StatusCode::invalid_argument,
                        "empty batch must have empty vectors and metadata"};
            }
            return {};
        }
        if (ids.size() > std::numeric_limits<std::size_t>::max() / dim_ ||
            vectors.size() != ids.size() * dim_) {
            return {StatusCode::invalid_argument, "vectors size mismatch"};
        }
        if (!metadata.empty() && metadata.size() != ids.size()) {
            return {StatusCode::invalid_argument, "metadata size mismatch"};
        }
        std::unordered_map<VecId, bool> seen;
        seen.reserve(ids.size());
        for (const VecId id : ids) {
            if (!seen.emplace(id, true).second) {
                return {StatusCode::invalid_argument, "duplicate id in batch"};
            }
        }
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const Blob meta = metadata.empty() ? Blob{} : metadata[i];
            if (auto st = insert(vectors.subspan(i * dim_, dim_), ids[i], meta, counters);
                !st.ok()) {
                return st;
            }
        }
        return {};
    }

    StatusOr<std::shared_ptr<const Segment>> finalize() override {
        std::unique_lock<std::shared_mutex> lock(rw_mu_);
        if (fail_finalize_) {
            return Status{StatusCode::io_error, "injected finalize failure"};
        }
        if (finalized_) {
            return Status{StatusCode::failed_precondition, "already finalized"};
        }
        finalized_ = true;
        ++finalize_count_;
        // Deliberately copies rows without computing any distances.
        return std::shared_ptr<const Segment>(
            std::make_shared<FakeImmutableSegment>(id_, dim_, stride_, rows_));
    }

    void set_fail_insert(bool fail) {
        std::unique_lock<std::shared_mutex> lock(rw_mu_);
        fail_insert_ = fail;
    }
    void set_fail_finalize(bool fail) {
        std::unique_lock<std::shared_mutex> lock(rw_mu_);
        fail_finalize_ = fail;
    }
    std::size_t finalize_count() const {
        std::shared_lock<std::shared_mutex> lock(rw_mu_);
        return finalize_count_;
    }
    std::size_t insert_calls() const {
        std::shared_lock<std::shared_mutex> lock(rw_mu_);
        return insert_calls_;
    }

  private:
    SegmentId id_;
    std::uint32_t dim_;
    std::uint32_t stride_;
    mutable std::shared_mutex rw_mu_;
    std::vector<StoredRow> rows_;
    bool finalized_ = false;
    bool fail_insert_ = false;
    bool fail_finalize_ = false;
    std::size_t finalize_count_ = 0;
    std::size_t insert_calls_ = 0;
};

struct RecordedBuild {
    SegmentId segment_id = 0;
    std::uint32_t level = 0;
    std::filesystem::path directory;
    std::uint64_t row_count = 0;
    std::uint32_t dimension = 0;
    std::uint32_t stride = 0;
};

// Mock SegmentBuilder that concatenates input vectors and metadata in row order
// without clustering, preserving external IDs, padding, and metadata alignment.
class FakeSegmentBuilder final : public SegmentBuilder {
  public:
    StatusOr<std::shared_ptr<const Segment>> build(const VectorStore& vectors,
                                                   const MetadataStore& metadata,
                                                   const SegmentBuildOptions& options,
                                                   ExecutionContext& execution,
                                                   BuildCounters& counters) override {
        (void)execution;
        Status injected_error;
        std::function<void()> hook;
        {
            std::lock_guard<std::mutex> lock(mu_);
            ++build_calls_;
            if (fail_next_build_) {
                fail_next_build_ = false;
                injected_error = next_error_;
            }
            hook = std::exchange(before_return_hook_, {});
        }
        if (!injected_error.ok()) {
            return injected_error;
        }

        const std::uint64_t count = vectors.size();
        if (count == 0U) {
            return Status{StatusCode::invalid_argument, "cannot build empty segment"};
        }
        if (count > std::numeric_limits<RowId>::max()) {
            return Status{StatusCode::invalid_argument, "segment row count exceeds RowId"};
        }
        const std::uint32_t dim = vectors.dimension();
        const std::uint32_t stride = vectors.stride();
        if (options.config.dimension != 0U && dim != options.config.dimension) {
            return Status{StatusCode::invalid_argument, "vector store dimension mismatch"};
        }
        if (dim == 0U || stride < dim || (stride % dimension_multiple) != 0U) {
            return Status{StatusCode::invalid_argument, "invalid vector store shape"};
        }

        std::vector<StoredRow> rows;
        rows.reserve(static_cast<std::size_t>(count));
        for (std::uint64_t r = 0; r < count; ++r) {
            const auto row_id = static_cast<RowId>(r);
            auto ext_id_or = vectors.id(row_id);
            if (!ext_id_or.ok()) {
                return ext_id_or.status();
            }
            auto vec_or = vectors.at(row_id);
            if (!vec_or.ok()) {
                return vec_or.status();
            }
            if (vec_or.value().size() != stride) {
                return Status{StatusCode::invalid_argument, "row view size does not match stride"};
            }
            auto meta_or = metadata.at(row_id);
            if (!meta_or.ok()) {
                return meta_or.status();
            }

            StoredRow out;
            out.id = ext_id_or.value();
            out.vec.assign(vec_or.value().begin(), vec_or.value().end());
            // Ensure zero-filled tail even if caller left stray bytes in padding.
            std::fill(out.vec.begin() + static_cast<std::ptrdiff_t>(dim), out.vec.end(),
                      std::uint8_t{0});
            out.meta.assign(meta_or.value().begin(), meta_or.value().end());
            rows.push_back(std::move(out));
        }

        if (hook) {
            hook();
        }

        counters.assign.vectors_scanned += count;
        {
            std::lock_guard<std::mutex> lock(mu_);
            total_rows_built_ += count;
            recorded_builds_.push_back(RecordedBuild{
                .segment_id = options.id,
                .level = options.level,
                .directory = options.directory,
                .row_count = count,
                .dimension = dim,
                .stride = stride,
            });
        }
        return std::shared_ptr<const Segment>(
            std::make_shared<FakeImmutableSegment>(options.id, dim, stride, std::move(rows)));
    }

    void fail_next_build(Status status = Status{StatusCode::io_error, "injected build failure"}) {
        std::lock_guard<std::mutex> lock(mu_);
        fail_next_build_ = true;
        next_error_ = std::move(status);
    }

    void set_before_return_hook(std::function<void()> hook) {
        std::lock_guard<std::mutex> lock(mu_);
        before_return_hook_ = std::move(hook);
    }

    std::size_t build_calls() const {
        std::lock_guard<std::mutex> lock(mu_);
        return build_calls_;
    }

    std::uint64_t total_rows_built() const {
        std::lock_guard<std::mutex> lock(mu_);
        return total_rows_built_;
    }

    std::vector<RecordedBuild> recorded_builds() const {
        std::lock_guard<std::mutex> lock(mu_);
        return recorded_builds_;
    }

  private:
    mutable std::mutex mu_;
    std::size_t build_calls_ = 0;
    std::uint64_t total_rows_built_ = 0;
    bool fail_next_build_ = false;
    Status next_error_;
    std::function<void()> before_return_hook_;
    std::vector<RecordedBuild> recorded_builds_;
};

struct OwnedWalRecord {
    Lsn sequence = 0;
    WalOperation operation = WalOperation::insert;
    VecId id = 0;
    std::vector<std::uint8_t> vector;
    std::vector<std::byte> metadata;
};

class FakeWalReplay final : public WalReplay {
  public:
    FakeWalReplay(std::vector<OwnedWalRecord> records,
                  std::optional<std::size_t> corrupt_at = std::nullopt,
                  Status corrupt_status = Status{StatusCode::corrupt_data,
                                                 "injected wal corruption"})
        : records_(std::move(records)), corrupt_at_(corrupt_at),
          corrupt_status_(std::move(corrupt_status)) {}

    StatusOr<std::optional<WalRecordView>> next() override {
        if (corrupt_at_.has_value() && index_ == *corrupt_at_) {
            ++index_;
            return corrupt_status_;
        }
        if (index_ >= records_.size()) {
            return std::optional<WalRecordView>{std::nullopt};
        }
        const auto& rec = records_[index_++];
        WalRecordView view;
        view.sequence = rec.sequence;
        view.operation = rec.operation;
        view.id = rec.id;
        view.vector = rec.vector;
        view.metadata = rec.metadata;
        return std::optional<WalRecordView>{view};
    }

  private:
    std::vector<OwnedWalRecord> records_;
    std::optional<std::size_t> corrupt_at_;
    Status corrupt_status_;
    std::size_t index_ = 0;
};

class FakeWal final : public Wal {
  public:
    StatusOr<Lsn> append(const WalRecordView& record) override {
        std::lock_guard<std::mutex> lock(mu_);
        if (fail_next_append_) {
            fail_next_append_ = false;
            return Status{StatusCode::io_error, "injected wal append failure"};
        }
        if (record.operation == WalOperation::remove &&
            (!record.vector.empty() || !record.metadata.empty())) {
            return Status{StatusCode::invalid_argument,
                          "remove WAL record must not carry vector or metadata"};
        }
        OwnedWalRecord owned;
        owned.sequence = next_lsn_++;
        owned.operation = record.operation;
        owned.id = record.id;
        owned.vector.assign(record.vector.begin(), record.vector.end());
        owned.metadata.assign(record.metadata.begin(), record.metadata.end());
        const Lsn assigned = owned.sequence;
        records_.push_back(std::move(owned));
        ++append_count_;
        return assigned;
    }

    Status flush(Lsn through) override {
        std::lock_guard<std::mutex> lock(mu_);
        if (fail_next_flush_) {
            fail_next_flush_ = false;
            return {StatusCode::io_error, "injected wal flush failure"};
        }
        flushed_through_ = std::max(flushed_through_, through);
        ++flush_count_;
        return {};
    }

    StatusOr<std::unique_ptr<WalReplay>> replay(Lsn after) const override {
        std::lock_guard<std::mutex> lock(mu_);
        if (fail_next_replay_) {
            fail_next_replay_ = false;
            return Status{StatusCode::corrupt_data, "injected wal replay open failure"};
        }
        std::vector<OwnedWalRecord> snap;
        for (const auto& rec : records_) {
            if (rec.sequence > after) {
                snap.push_back(rec);
            }
        }
        const auto corrupt_at = replay_corrupt_at_;
        const Status corrupt_status = replay_corrupt_status_;
        replay_corrupt_at_.reset();
        return std::unique_ptr<WalReplay>(
            new FakeWalReplay(std::move(snap), corrupt_at, corrupt_status));
    }

    Status truncate(Lsn through) override {
        std::lock_guard<std::mutex> lock(mu_);
        if (fail_next_truncate_) {
            fail_next_truncate_ = false;
            return {StatusCode::io_error, "injected wal truncate failure"};
        }
        truncated_through_ = std::max(truncated_through_, through);
        std::erase_if(records_,
                      [through](const OwnedWalRecord& r) { return r.sequence <= through; });
        ++truncate_count_;
        return {};
    }

    void fail_next_append() {
        std::lock_guard<std::mutex> lock(mu_);
        fail_next_append_ = true;
    }
    void fail_next_flush() {
        std::lock_guard<std::mutex> lock(mu_);
        fail_next_flush_ = true;
    }
    void fail_next_truncate() {
        std::lock_guard<std::mutex> lock(mu_);
        fail_next_truncate_ = true;
    }
    void fail_next_replay() {
        std::lock_guard<std::mutex> lock(mu_);
        fail_next_replay_ = true;
    }
    void inject_replay_corruption_at(std::size_t record_index,
                                     Status status = Status{StatusCode::corrupt_data,
                                                            "injected wal corruption"}) {
        std::lock_guard<std::mutex> lock(mu_);
        replay_corrupt_at_ = record_index;
        replay_corrupt_status_ = std::move(status);
    }

    std::vector<OwnedWalRecord> records_snapshot() const {
        std::lock_guard<std::mutex> lock(mu_);
        return records_;
    }
    Lsn next_lsn() const {
        std::lock_guard<std::mutex> lock(mu_);
        return next_lsn_;
    }
    Lsn flushed_through() const {
        std::lock_guard<std::mutex> lock(mu_);
        return flushed_through_;
    }
    Lsn truncated_through() const {
        std::lock_guard<std::mutex> lock(mu_);
        return truncated_through_;
    }
    std::size_t append_count() const {
        std::lock_guard<std::mutex> lock(mu_);
        return append_count_;
    }
    std::size_t flush_count() const {
        std::lock_guard<std::mutex> lock(mu_);
        return flush_count_;
    }
    std::size_t truncate_count() const {
        std::lock_guard<std::mutex> lock(mu_);
        return truncate_count_;
    }

  private:
    mutable std::mutex mu_;
    std::vector<OwnedWalRecord> records_;
    Lsn next_lsn_ = 1;
    Lsn flushed_through_ = 0;
    Lsn truncated_through_ = 0;
    std::size_t append_count_ = 0;
    std::size_t flush_count_ = 0;
    std::size_t truncate_count_ = 0;
    bool fail_next_append_ = false;
    bool fail_next_flush_ = false;
    bool fail_next_truncate_ = false;
    mutable bool fail_next_replay_ = false;
    mutable std::optional<std::size_t> replay_corrupt_at_;
    mutable Status replay_corrupt_status_;
};

class ManualExecutor final : public ThreadPool {
  public:
    explicit ManualExecutor(bool inline_mode = false) : inline_mode_(inline_mode) {}

    Status parallel_for(std::size_t count, std::size_t grain, const ChunkTask& task) override {
        if (grain == 0U) {
            return {StatusCode::invalid_argument, "grain must be positive"};
        }
        if (count > 0U && !task) {
            return {StatusCode::invalid_argument, "chunk task is null"};
        }
        // Run all chunks and return the lowest-index error to match the ThreadPool contract.
        Status first_error;
        std::size_t chunk_index = 0;
        for (std::size_t begin = 0; begin < count;) {
            const std::size_t end = begin + std::min(grain, count - begin);
            const Status st = task(begin, end, chunk_index++);
            if (!st.ok() && first_error.ok()) {
                first_error = st;
            }
            begin = end;
        }
        return first_error;
    }

    StatusOr<std::future<Status>> submit(Task task) override {
        bool run_inline = false;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (fail_next_submit_) {
                fail_next_submit_ = false;
                return Status{StatusCode::unavailable, "injected submit failure"};
            }
            run_inline = inline_mode_;
        }
        std::packaged_task<Status()> packaged(std::move(task));
        std::future<Status> future = packaged.get_future();
        if (run_inline) {
            packaged();
            return future;
        }
        std::function<void()> after_enqueue;
        {
            std::lock_guard<std::mutex> lock(mu_);
            queue_.push_back(std::move(packaged));
            after_enqueue = std::exchange(after_enqueue_hook_, {});
        }
        if (after_enqueue) {
            after_enqueue();
        }
        return future;
    }

    std::size_t size() const noexcept override { return 1; }

    bool run_next() {
        std::packaged_task<Status()> next;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (queue_.empty()) {
                return false;
            }
            next = std::move(queue_.front());
            queue_.pop_front();
        }
        next();
        return true;
    }

    bool run_last() {
        std::packaged_task<Status()> next;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (queue_.empty()) {
                return false;
            }
            next = std::move(queue_.back());
            queue_.pop_back();
        }
        next();
        return true;
    }

    bool run_at(std::size_t index) {
        std::packaged_task<Status()> chosen;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (index >= queue_.size()) {
                return false;
            }
            auto it = queue_.begin() + static_cast<std::ptrdiff_t>(index);
            chosen = std::move(*it);
            queue_.erase(it);
        }
        chosen();
        return true;
    }

    std::size_t run_all() {
        std::size_t ran = 0;
        while (run_next()) {
            ++ran;
        }
        return ran;
    }

    std::size_t queued() const {
        std::lock_guard<std::mutex> lock(mu_);
        return queue_.size();
    }

    void set_inline_mode(bool inline_mode) {
        std::lock_guard<std::mutex> lock(mu_);
        inline_mode_ = inline_mode;
    }
    void fail_next_submit() {
        std::lock_guard<std::mutex> lock(mu_);
        fail_next_submit_ = true;
    }
    void set_after_enqueue_hook(std::function<void()> hook) {
        std::lock_guard<std::mutex> lock(mu_);
        after_enqueue_hook_ = std::move(hook);
    }

  private:
    bool inline_mode_ = false;
    mutable std::mutex mu_;
    std::deque<std::packaged_task<Status()>> queue_;
    bool fail_next_submit_ = false;
    std::function<void()> after_enqueue_hook_;
};

class FakeMergeBackend final : public MergeBackend {
  public:
    explicit FakeMergeBackend(std::uint32_t dim) : dim_(dim), stride_(compute_padded_stride(dim)) {}

    MergeTaskResult execute(const MergeTaskSpec& spec) override {
        MergeOutcomeState forced = MergeOutcomeState::succeeded_committed;
        std::function<void()> hook;
        {
            std::lock_guard<std::mutex> lock(mu_);
            ++execute_calls_;
            if (fail_next_before_commit_) {
                fail_next_before_commit_ = false;
                forced = MergeOutcomeState::failed_before_commit;
            } else if (fail_next_after_commit_) {
                fail_next_after_commit_ = false;
                forced = MergeOutcomeState::failed_after_commit;
            }
            hook = std::exchange(before_return_hook_, {});
        }

        if (forced != MergeOutcomeState::succeeded_committed) {
            MergeTaskResult res;
            res.state = forced;
            res.status = {StatusCode::io_error, forced == MergeOutcomeState::failed_before_commit
                                                    ? "injected pre-commit merge failure"
                                                    : "injected post-commit merge failure"};
            return res;
        }

        MergeTaskResult result;
        if (dim_ == 0U || stride_ < dim_) {
            result.state = MergeOutcomeState::failed_before_commit;
            result.status = {StatusCode::invalid_argument, "invalid merge backend dimension"};
            return result;
        }
        std::vector<StoredRow> surviving;
        for (const auto& input : spec.inputs) {
            if (!input.segment) {
                result.state = MergeOutcomeState::failed_before_commit;
                result.status = {StatusCode::invalid_argument, "merge input segment is null"};
                return result;
            }
            auto read_or = input.segment->read();
            if (!read_or.ok()) {
                result.state = MergeOutcomeState::failed_before_commit;
                result.status = read_or.status();
                return result;
            }
            const auto& guard = read_or.value();
            const VectorStore& vectors = guard->vectors();
            const MetadataStore& metadata = guard->metadata();
            if (vectors.dimension() != dim_ || vectors.stride() != stride_) {
                result.state = MergeOutcomeState::failed_before_commit;
                result.status = {StatusCode::invalid_argument,
                                 "merge input dimension or stride mismatch"};
                return result;
            }
            if (vectors.size() > std::numeric_limits<RowId>::max()) {
                result.state = MergeOutcomeState::failed_before_commit;
                result.status = {StatusCode::invalid_argument,
                                 "merge input row count exceeds RowId"};
                return result;
            }
            for (std::uint64_t r = 0; r < vectors.size(); ++r) {
                const auto row = static_cast<RowId>(r);
                const auto id_or = vectors.id(row);
                if (!id_or.ok()) {
                    result.state = MergeOutcomeState::failed_before_commit;
                    result.status = id_or.status();
                    return result;
                }
                const VecId ext_id = id_or.value();
                if (spec.tombstones && spec.tombstones->contains(ext_id)) {
                    result.reclaimed_ids.push_back(ext_id);
                    continue;
                }
                const auto vec_or = vectors.at(row);
                const auto meta_or = metadata.at(row);
                if (!vec_or.ok() || !meta_or.ok()) {
                    result.state = MergeOutcomeState::failed_before_commit;
                    result.status = !vec_or.ok() ? vec_or.status() : meta_or.status();
                    return result;
                }
                if (vec_or.value().size() != stride_) {
                    result.state = MergeOutcomeState::failed_before_commit;
                    result.status = {StatusCode::invalid_argument,
                                     "merge input row view size does not match stride"};
                    return result;
                }
                StoredRow out;
                out.id = ext_id;
                out.vec.assign(vec_or.value().begin(), vec_or.value().end());
                out.meta.assign(meta_or.value().begin(), meta_or.value().end());
                surviving.push_back(std::move(out));
            }
        }

        if (hook) {
            hook();
        }

        result.state = MergeOutcomeState::succeeded_committed;
        if (surviving.empty()) {
            result.empty_replacement = true;
            return result;
        }
        result.replacement = std::make_shared<FakeImmutableSegment>(spec.output_id, dim_, stride_,
                                                                    std::move(surviving));
        return result;
    }

    void fail_next_before_commit() {
        std::lock_guard<std::mutex> lock(mu_);
        fail_next_before_commit_ = true;
    }
    void fail_next_after_commit() {
        std::lock_guard<std::mutex> lock(mu_);
        fail_next_after_commit_ = true;
    }
    void set_before_return_hook(std::function<void()> hook) {
        std::lock_guard<std::mutex> lock(mu_);
        before_return_hook_ = std::move(hook);
    }
    std::size_t execute_calls() const {
        std::lock_guard<std::mutex> lock(mu_);
        return execute_calls_;
    }

  private:
    std::uint32_t dim_;
    std::uint32_t stride_;
    mutable std::mutex mu_;
    std::size_t execute_calls_ = 0;
    bool fail_next_before_commit_ = false;
    bool fail_next_after_commit_ = false;
    std::function<void()> before_return_hook_;
};

// MergeBackend adapter that filters tombstoned rows and delegates output creation
// to any vdb::SegmentBuilder (for example, FakeSegmentBuilder) via ExecutionContext.
class BuilderMergeBackend final : public MergeBackend {
  public:
    BuilderMergeBackend(Config config, std::shared_ptr<SegmentBuilder> builder,
                        ThreadPool& foreground, ThreadPool& background,
                        std::filesystem::path staging_root = "staging")
        : config_(config), stride_(compute_padded_stride(config.dimension)),
          builder_(std::move(builder)), foreground_(foreground), background_(background),
          staging_root_(std::move(staging_root)) {}

    MergeTaskResult execute(const MergeTaskSpec& spec) override {
        MergeTaskResult result;
        if (!builder_) {
            result.state = MergeOutcomeState::failed_before_commit;
            result.status = {StatusCode::failed_precondition, "segment builder is null"};
            return result;
        }
        if (config_.dimension == 0U || stride_ < config_.dimension) {
            result.state = MergeOutcomeState::failed_before_commit;
            result.status = {StatusCode::invalid_argument, "invalid builder backend dimension"};
            return result;
        }

        auto surviving = std::make_shared<std::vector<StoredRow>>();
        for (const auto& input : spec.inputs) {
            if (!input.segment) {
                result.state = MergeOutcomeState::failed_before_commit;
                result.status = {StatusCode::invalid_argument, "merge input segment is null"};
                return result;
            }
            auto read_or = input.segment->read();
            if (!read_or.ok()) {
                result.state = MergeOutcomeState::failed_before_commit;
                result.status = read_or.status();
                return result;
            }
            const auto& guard = read_or.value();
            const VectorStore& vectors = guard->vectors();
            const MetadataStore& metadata = guard->metadata();
            if (vectors.dimension() != config_.dimension || vectors.stride() != stride_) {
                result.state = MergeOutcomeState::failed_before_commit;
                result.status = {StatusCode::invalid_argument,
                                 "merge input dimension or stride mismatch"};
                return result;
            }
            if (vectors.size() > std::numeric_limits<RowId>::max()) {
                result.state = MergeOutcomeState::failed_before_commit;
                result.status = {StatusCode::invalid_argument,
                                 "merge input row count exceeds RowId"};
                return result;
            }
            for (std::uint64_t r = 0; r < vectors.size(); ++r) {
                const auto row = static_cast<RowId>(r);
                const auto id_or = vectors.id(row);
                if (!id_or.ok()) {
                    result.state = MergeOutcomeState::failed_before_commit;
                    result.status = id_or.status();
                    return result;
                }
                const VecId ext_id = id_or.value();
                if (spec.tombstones && spec.tombstones->contains(ext_id)) {
                    result.reclaimed_ids.push_back(ext_id);
                    continue;
                }
                const auto vec_or = vectors.at(row);
                const auto meta_or = metadata.at(row);
                if (!vec_or.ok() || !meta_or.ok()) {
                    result.state = MergeOutcomeState::failed_before_commit;
                    result.status = !vec_or.ok() ? vec_or.status() : meta_or.status();
                    return result;
                }
                if (vec_or.value().size() != stride_) {
                    result.state = MergeOutcomeState::failed_before_commit;
                    result.status = {StatusCode::invalid_argument,
                                     "merge input row view size does not match stride"};
                    return result;
                }
                StoredRow out;
                out.id = ext_id;
                out.vec.assign(vec_or.value().begin(), vec_or.value().end());
                out.meta.assign(meta_or.value().begin(), meta_or.value().end());
                surviving->push_back(std::move(out));
            }
        }

        if (surviving->empty()) {
            result.state = MergeOutcomeState::succeeded_committed;
            result.empty_replacement = true;
            return result;
        }

        FakeVectorStore union_vectors(config_.dimension, stride_, surviving);
        FakeMetadataStore union_metadata(surviving);
        SegmentBuildOptions build_opts;
        build_opts.config = config_;
        build_opts.id = spec.output_id;
        build_opts.level = spec.output_level;
        build_opts.directory = staging_root_ / ("seg_" + std::to_string(spec.output_id));

        ExecutionContext exec{foreground_, background_};
        BuildCounters local_counters;
        auto built_or =
            builder_->build(union_vectors, union_metadata, build_opts, exec, local_counters);
        if (!built_or.ok()) {
            result.state = MergeOutcomeState::failed_before_commit;
            result.status = built_or.status();
            return result;
        }

        {
            std::lock_guard<std::mutex> lock(mu_);
            total_vectors_written_ += surviving->size();
            ++completed_builds_;
        }
        result.state = MergeOutcomeState::succeeded_committed;
        result.replacement = std::move(built_or).value();
        return result;
    }

    std::uint64_t total_vectors_written() const {
        std::lock_guard<std::mutex> lock(mu_);
        return total_vectors_written_;
    }

    std::size_t completed_builds() const {
        std::lock_guard<std::mutex> lock(mu_);
        return completed_builds_;
    }

  private:
    Config config_;
    std::uint32_t stride_;
    std::shared_ptr<SegmentBuilder> builder_;
    ThreadPool& foreground_;
    ThreadPool& background_;
    std::filesystem::path staging_root_;
    mutable std::mutex mu_;
    std::uint64_t total_vectors_written_ = 0;
    std::size_t completed_builds_ = 0;
};

} // namespace vdb::lsm::test
