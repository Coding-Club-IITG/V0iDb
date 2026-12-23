#pragma once

// Test-only deterministic doubles for CoreLsmIndex unit tests.
// Permanent shared mocks belong to Jay's coordination track; keep these local
// to tests/unit/lsm/support/ until shared fixtures are agreed upon.

#include "lsm_index.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace vdb::lsm::test {

struct StoredRow {
    VecId id = 0;
    std::vector<std::uint8_t> vec; // Padded to stride.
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

  private:
    SegmentId id_;
    std::uint32_t dim_;
    std::uint32_t stride_;
    std::shared_ptr<const std::vector<StoredRow>> rows_;
};

class FakeMutableSegment final : public MutableSegment {
  public:
    FakeMutableSegment(SegmentId id, std::uint32_t dim)
        : id_(id), dim_(dim),
          stride_(((dim + dimension_multiple - 1) / dimension_multiple) * dimension_multiple) {}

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

struct OwnedWalRecord {
    Lsn sequence = 0;
    WalOperation operation = WalOperation::insert;
    VecId id = 0;
    std::vector<std::uint8_t> vector;
    std::vector<std::byte> metadata;
};

class FakeWalReplay final : public WalReplay {
  public:
    explicit FakeWalReplay(std::vector<OwnedWalRecord> records) : records_(std::move(records)) {}

    StatusOr<std::optional<WalRecordView>> next() override {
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
        std::vector<OwnedWalRecord> snap;
        for (const auto& rec : records_) {
            if (rec.sequence > after) {
                snap.push_back(rec);
            }
        }
        return std::unique_ptr<WalReplay>(new FakeWalReplay(std::move(snap)));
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
};

class ManualExecutor final : public ThreadPool {
  public:
    explicit ManualExecutor(bool inline_mode = false) : inline_mode_(inline_mode) {}

    Status parallel_for(std::size_t count, std::size_t grain, const ChunkTask& task) override {
        if (grain == 0) {
            return {StatusCode::invalid_argument, "grain must be positive"};
        }
        std::size_t chunk_index = 0;
        for (std::size_t begin = 0; begin < count; begin += grain) {
            const std::size_t end = std::min(begin + grain, count);
            if (auto st = task(begin, end, chunk_index++); !st.ok()) {
                return st;
            }
        }
        return {};
    }

    StatusOr<std::future<Status>> submit(Task task) override {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (fail_next_submit_) {
                fail_next_submit_ = false;
                return Status{StatusCode::unavailable, "injected submit failure"};
            }
        }
        std::packaged_task<Status()> packaged(std::move(task));
        std::future<Status> future = packaged.get_future();
        if (inline_mode_) {
            packaged();
            return future;
        }
        std::function<void()> after_enqueue;
        {
            std::lock_guard<std::mutex> lock(mu_);
            queue_.push_back(std::move(packaged));
            after_enqueue = std::move(after_enqueue_hook_);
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
    explicit FakeMergeBackend(std::uint32_t dim)
        : dim_(dim),
          stride_(((dim + dimension_multiple - 1) / dimension_multiple) * dimension_multiple) {}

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
            hook = std::move(before_return_hook_);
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
        std::vector<StoredRow> surviving;
        for (const auto& input : spec.inputs) {
            auto read_or = input.segment->read();
            if (!read_or.ok()) {
                result.state = MergeOutcomeState::failed_before_commit;
                result.status = read_or.status();
                return result;
            }
            const auto& guard = read_or.value();
            const VectorStore& vectors = guard->vectors();
            const MetadataStore& metadata = guard->metadata();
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

} // namespace vdb::lsm::test
