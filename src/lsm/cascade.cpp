#include "cascade.hpp"

#include <algorithm>
#include <limits>
#include <string>

namespace vdb::lsm {
namespace {

bool would_overflow_add(std::uint64_t a, std::uint64_t b) noexcept {
    return std::numeric_limits<std::uint64_t>::max() - a < b;
}

std::size_t count_unreserved(const std::vector<CascadeEntry>& entries) noexcept {
    std::size_t count = 0;
    for (const auto& entry : entries) {
        if (entry.reserved_by == 0) {
            ++count;
        }
    }
    return count;
}

} // namespace

StatusOr<Cascade> Cascade::create(const CascadeOptions& options) {
    if (options.merge_factor < 2) {
        return Status{StatusCode::invalid_argument, "merge_factor must be >= 2"};
    }
    if (options.max_pending_jobs == 0) {
        return Status{StatusCode::invalid_argument, "max_pending_jobs must be positive"};
    }
    return Cascade{options};
}

Status Cascade::check_can_insert_id(SegmentId id) const {
    if (id_to_level_.contains(id)) {
        return {StatusCode::already_exists, "duplicate live segment id " + std::to_string(id)};
    }
    if (next_seq_ == std::numeric_limits<std::uint64_t>::max()) {
        return {StatusCode::resource_exhausted, "registration sequence exhausted"};
    }
    return {};
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
Status Cascade::register_sealed(SegmentId id, std::uint64_t vector_count) {
    if (auto status = check_can_insert_id(id); !status.ok()) {
        return status;
    }
    if (would_overflow_add(metrics_.sealed_segments, 1) ||
        would_overflow_add(metrics_.sealed_vectors, vector_count)) {
        return {StatusCode::resource_exhausted, "cascade seal metrics overflow"};
    }

    auto& level_entries = levels_[0];
    CascadeEntry entry;
    entry.id = id;
    entry.level = 0;
    entry.vector_count = vector_count;
    entry.reserved_by = 0;
    entry.registration_seq = next_seq_;

    id_to_level_.emplace(id, 0U);
    level_entries.push_back(entry);
    ++next_seq_;
    ++metrics_.sealed_segments;
    metrics_.sealed_vectors += vector_count;
    return {};
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
Status Cascade::restore_segment(SegmentId id, std::uint32_t level, std::uint64_t vector_count) {
    if (auto status = check_can_insert_id(id); !status.ok()) {
        return status;
    }
    if (would_overflow_add(metrics_.restored_segments, 1)) {
        return {StatusCode::resource_exhausted, "cascade restored segment counter overflow"};
    }

    auto& level_entries = levels_[level];
    CascadeEntry entry;
    entry.id = id;
    entry.level = level;
    entry.vector_count = vector_count;
    entry.reserved_by = 0;
    entry.registration_seq = next_seq_;

    id_to_level_.emplace(id, level);
    level_entries.push_back(entry);
    ++next_seq_;
    ++metrics_.restored_segments;
    return {};
}

StatusOr<std::optional<MergeJob>> Cascade::reserve_next_merge() {
    if (pending_jobs_.size() >= options_.max_pending_jobs) {
        return std::optional<MergeJob>{};
    }

    const std::size_t required = options_.merge_factor;
    for (auto& [level, entries] : levels_) {
        if (count_unreserved(entries) < required) {
            continue;
        }
        if (level == std::numeric_limits<std::uint32_t>::max()) {
            return Status{StatusCode::resource_exhausted, "cannot merge at maximum uint32 level"};
        }
        if (next_job_id_ == 0 || next_job_id_ == std::numeric_limits<MergeJobId>::max()) {
            return Status{StatusCode::resource_exhausted, "merge job id space exhausted"};
        }

        const MergeJobId job_id = next_job_id_;
        MergeJob job;
        job.job_id = job_id;
        job.kind = JobKind::merge;
        job.input_level = level;
        job.output_level = level + 1;
        job.input_ids.reserve(required);

        // entries is maintained in ascending registration_seq order.
        for (auto& entry : entries) {
            if (entry.reserved_by == 0) {
                entry.reserved_by = job_id;
                job.input_ids.push_back(entry.id);
                if (job.input_ids.size() == required) {
                    break;
                }
            }
        }

        pending_jobs_.emplace(job_id, job);
        ++next_job_id_;
        return std::optional<MergeJob>{std::move(job)};
    }

    return std::optional<MergeJob>{};
}

StatusOr<MergeJob> Cascade::reserve_single(SegmentId id) {
    if (pending_jobs_.size() >= options_.max_pending_jobs) {
        return Status{StatusCode::unavailable, "pending job limit reached"};
    }
    const auto level_it = id_to_level_.find(id);
    if (level_it == id_to_level_.end()) {
        return Status{StatusCode::not_found, "segment id not found: " + std::to_string(id)};
    }
    const std::uint32_t level = level_it->second;
    auto bucket_it = levels_.find(level);
    if (bucket_it == levels_.end()) {
        return Status{StatusCode::internal, "cascade level index out of sync"};
    }

    auto& entries = bucket_it->second;
    const auto entry_it = std::find_if(entries.begin(), entries.end(),
                                       [id](const CascadeEntry& e) { return e.id == id; });
    if (entry_it == entries.end()) {
        return Status{StatusCode::internal, "cascade entry missing from level bucket"};
    }
    if (entry_it->reserved_by != 0) {
        return Status{StatusCode::failed_precondition,
                      "segment id already reserved: " + std::to_string(id)};
    }
    if (next_job_id_ == 0 || next_job_id_ == std::numeric_limits<MergeJobId>::max()) {
        return Status{StatusCode::resource_exhausted, "merge job id space exhausted"};
    }

    const MergeJobId job_id = next_job_id_;
    entry_it->reserved_by = job_id;
    MergeJob job;
    job.job_id = job_id;
    job.kind = JobKind::vacuum;
    job.input_ids.push_back(id);
    job.input_level = level;
    job.output_level = level;

    pending_jobs_.emplace(job_id, job);
    ++next_job_id_;
    return job;
}

StatusOr<std::uint64_t> Cascade::compute_input_vectors(const MergeJob& job) const {
    const auto bucket_it = levels_.find(job.input_level);
    if (bucket_it == levels_.end()) {
        return Status{StatusCode::internal, "pending job input level missing"};
    }
    const auto& entries = bucket_it->second;
    std::uint64_t total = 0;
    for (const SegmentId input_id : job.input_ids) {
        const auto entry_it =
            std::find_if(entries.begin(), entries.end(),
                         [input_id](const CascadeEntry& e) { return e.id == input_id; });
        if (entry_it == entries.end() || entry_it->reserved_by != job.job_id) {
            return Status{StatusCode::internal, "pending job reservation invariant violated"};
        }
        if (would_overflow_add(total, entry_it->vector_count)) {
            return Status{StatusCode::resource_exhausted, "merged vector count overflow"};
        }
        total += entry_it->vector_count;
    }
    return total;
}

void Cascade::erase_inputs_locked(const MergeJob& job) {
    auto bucket_it = levels_.find(job.input_level);
    if (bucket_it != levels_.end()) {
        auto& entries = bucket_it->second;
        std::erase_if(entries, [&job](const CascadeEntry& e) {
            return std::find(job.input_ids.begin(), job.input_ids.end(), e.id) !=
                   job.input_ids.end();
        });
        if (entries.empty()) {
            levels_.erase(bucket_it);
        }
    }
    for (const SegmentId input_id : job.input_ids) {
        id_to_level_.erase(input_id);
    }
}

Status Cascade::commit_job(const CommitRequest& request) {
    const auto job_it = pending_jobs_.find(request.job_id);
    if (job_it == pending_jobs_.end()) {
        return {StatusCode::not_found,
                "stale or unknown merge job id " + std::to_string(request.job_id)};
    }
    const MergeJob& job = job_it->second;
    if (request.output_level != job.output_level) {
        return {StatusCode::invalid_argument, "replacement output_level does not match job"};
    }
    if (job.input_ids.empty()) {
        return {StatusCode::internal, "pending job has no inputs"};
    }
    if (auto status = check_can_insert_id(request.replacement_id); !status.ok()) {
        return status;
    }

    const auto input_total_or = compute_input_vectors(job);
    if (!input_total_or.ok()) {
        return input_total_or.status();
    }
    const std::uint64_t input_total = input_total_or.value();
    if (would_overflow_add(metrics_.committed_merges, 1) ||
        would_overflow_add(metrics_.input_vectors_merged, input_total) ||
        would_overflow_add(metrics_.output_vectors_written, request.replacement_vectors)) {
        return {StatusCode::resource_exhausted, "cascade commit metrics overflow"};
    }

    const auto input_bucket_it = levels_.find(job.input_level);
    if (input_bucket_it == levels_.end()) {
        return {StatusCode::internal, "pending job input level missing"};
    }
    for (const SegmentId input_id : job.input_ids) {
        if (!id_to_level_.contains(input_id)) {
            return {StatusCode::internal, "pending job input missing from id map"};
        }
    }
    const auto first_owner_it = id_to_level_.find(job.input_ids.front());
    if (first_owner_it == id_to_level_.end()) {
        return {StatusCode::internal, "pending job input missing from id map"};
    }

    // Perform destination bucket allocation and vector reservation before mutating any existing
    // entry. If try_emplace() or reserve() throws, BucketRollback removes a newly inserted empty
    // bucket so Cascade stays unchanged.
    auto [out_bucket_it, inserted_bucket] = levels_.try_emplace(request.output_level);
    struct BucketRollback {
        std::map<std::uint32_t, std::vector<CascadeEntry>>& levels;
        std::map<std::uint32_t, std::vector<CascadeEntry>>::iterator it;
        bool active;
        ~BucketRollback() {
            if (active) {
                levels.erase(it);
            }
        }
    } bucket_rollback{levels_, out_bucket_it, inserted_bucket};

    out_bucket_it->second.reserve(out_bucket_it->second.size() + 1);

    CascadeEntry replacement;
    replacement.id = request.replacement_id;
    replacement.level = request.output_level;
    replacement.vector_count = request.replacement_vectors;
    replacement.reserved_by = 0;
    replacement.registration_seq = next_seq_;

    // Commit phase: vector capacity is already reserved and an existing id_to_level_ node is
    // reused via extract()/insert(), avoiding new node allocations and bucket rehashing (size
    // stays <= old size). Note: std::unordered_map::erase(key) and insert(node_type&&) are not
    // declared unconditionally noexcept by C++20 because generic hash/equality functors may throw;
    // SegmentId uses std::hash/std::equal_to on std::uint64_t.
    out_bucket_it->second.push_back(replacement);
    bucket_rollback.active = false;

    auto& input_entries = input_bucket_it->second;
    std::erase_if(input_entries, [&job](const CascadeEntry& e) {
        return std::find(job.input_ids.begin(), job.input_ids.end(), e.id) != job.input_ids.end();
    });
    if (job.input_level != request.output_level && input_entries.empty()) {
        levels_.erase(input_bucket_it);
    }

    auto reused_node = id_to_level_.extract(first_owner_it);
    for (std::size_t i = 1; i < job.input_ids.size(); ++i) {
        id_to_level_.erase(job.input_ids[i]);
    }
    reused_node.key() = request.replacement_id;
    reused_node.mapped() = request.output_level;
    if (const auto ins = id_to_level_.insert(std::move(reused_node)); !ins.inserted) {
        return {StatusCode::internal, "failed to publish replacement id in cascade"};
    }
    pending_jobs_.erase(job_it);

    ++next_seq_;
    ++metrics_.committed_merges;
    metrics_.input_vectors_merged += input_total;
    metrics_.output_vectors_written += request.replacement_vectors;
    return {};
}

Status Cascade::commit_empty_replacement(MergeJobId job_id) {
    const auto job_it = pending_jobs_.find(job_id);
    if (job_it == pending_jobs_.end()) {
        return {StatusCode::not_found, "stale or unknown merge job id " + std::to_string(job_id)};
    }
    const MergeJob& job = job_it->second;
    const auto input_total_or = compute_input_vectors(job);
    if (!input_total_or.ok()) {
        return input_total_or.status();
    }
    const std::uint64_t input_total = input_total_or.value();
    if (would_overflow_add(metrics_.committed_merges, 1) ||
        would_overflow_add(metrics_.empty_replacements, 1) ||
        would_overflow_add(metrics_.input_vectors_merged, input_total)) {
        return {StatusCode::resource_exhausted, "cascade empty commit metrics overflow"};
    }

    erase_inputs_locked(job);
    pending_jobs_.erase(job_it);

    ++metrics_.committed_merges;
    ++metrics_.empty_replacements;
    metrics_.input_vectors_merged += input_total;
    return {};
}

Status Cascade::abort_job(MergeJobId job_id) {
    const auto job_it = pending_jobs_.find(job_id);
    if (job_it == pending_jobs_.end()) {
        return {StatusCode::not_found, "stale or unknown merge job id " + std::to_string(job_id)};
    }
    const MergeJob job = job_it->second;
    auto bucket_it = levels_.find(job.input_level);
    if (bucket_it == levels_.end()) {
        return {StatusCode::internal, "pending job input level missing"};
    }

    auto& entries = bucket_it->second;
    std::vector<CascadeEntry*> matched;
    matched.reserve(job.input_ids.size());
    for (const SegmentId input_id : job.input_ids) {
        const auto entry_it =
            std::find_if(entries.begin(), entries.end(),
                         [input_id](const CascadeEntry& e) { return e.id == input_id; });
        if (entry_it == entries.end() || entry_it->reserved_by != job.job_id) {
            return {StatusCode::internal, "pending job reservation invariant violated"};
        }
        matched.push_back(&(*entry_it));
    }

    for (CascadeEntry* entry : matched) {
        entry->reserved_by = 0;
    }
    pending_jobs_.erase(job_it);
    ++metrics_.aborted_merges;
    return {};
}

std::size_t Cascade::level_count(std::uint32_t level) const noexcept {
    const auto it = levels_.find(level);
    return it == levels_.end() ? 0 : it->second.size();
}

bool Cascade::contains(SegmentId id) const noexcept {
    return id_to_level_.contains(id);
}

bool Cascade::has_eligible_merge() const noexcept {
    const std::size_t required = options_.merge_factor;
    for (const auto& [level, entries] : levels_) {
        if (level == std::numeric_limits<std::uint32_t>::max()) {
            continue;
        }
        if (count_unreserved(entries) >= required) {
            return true;
        }
    }
    return false;
}

bool Cascade::has_level_overflow() const noexcept {
    const auto it = levels_.find(std::numeric_limits<std::uint32_t>::max());
    return it != levels_.end() && count_unreserved(it->second) >= options_.merge_factor;
}

std::vector<CascadeEntry> Cascade::live_entries() const {
    std::vector<CascadeEntry> out;
    out.reserve(id_to_level_.size());
    for (const auto& [level, entries] : levels_) {
        (void)level;
        out.insert(out.end(), entries.begin(), entries.end());
    }
    return out;
}

std::vector<MergeJob> Cascade::pending_jobs() const {
    std::vector<MergeJob> out;
    out.reserve(pending_jobs_.size());
    for (const auto& [job_id, job] : pending_jobs_) {
        (void)job_id;
        out.push_back(job);
    }
    return out;
}

std::optional<MergeJob> Cascade::find_pending(MergeJobId job_id) const {
    const auto it = pending_jobs_.find(job_id);
    if (it == pending_jobs_.end()) {
        return std::nullopt;
    }
    return it->second;
}

} // namespace vdb::lsm
