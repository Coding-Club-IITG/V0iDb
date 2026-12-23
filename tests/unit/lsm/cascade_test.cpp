#include "cascade.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <vector>

namespace vdb::lsm {
namespace {

// Overflow-safe closed-form integer oracle for cumulative rewrites (excluding initial writes):
//   sum_{i >= 1} floor(s / T^i) * T^i * M
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
std::uint64_t expected_rewrites(std::uint64_t seals, std::uint32_t merge_factor,
                                std::uint64_t seal_size) {
    std::uint64_t total = 0;
    std::uint64_t power = 1;
    while (power <= seals / merge_factor) {
        power *= merge_factor;
        total += (seals / power) * power * seal_size;
    }
    return total;
}

std::map<std::uint32_t, std::size_t> expected_base_digits(std::uint64_t seals,
                                                          std::uint32_t merge_factor) {
    std::map<std::uint32_t, std::size_t> digits;
    std::uint32_t level = 0;
    while (seals > 0) {
        const auto digit = static_cast<std::size_t>(seals % merge_factor);
        if (digit > 0) {
            digits[level] = digit;
        }
        seals /= merge_factor;
        ++level;
    }
    return digits;
}

// Completely independent oracle tracking disjoint sets of original seal indices.
struct DifferentialOracle {
    std::uint32_t merge_factor = 2;
    std::map<std::uint32_t, std::vector<std::set<std::uint64_t>>> levels;
    std::uint64_t seal_size = 1;
    std::uint64_t total_rewrites = 0;

    void on_seal(std::uint64_t seal_index) { levels[0].push_back({seal_index}); }

    void settle_against(Cascade& cascade, SegmentId& next_id) {
        while (true) {
            auto job_or = cascade.reserve_next_merge();
            ASSERT_TRUE(job_or.ok()) << job_or.status().message();
            const auto& maybe_job = job_or.value();
            if (!maybe_job.has_value()) {
                break;
            }
            const MergeJob& job = *maybe_job;
            ASSERT_EQ(job.input_ids.size(), merge_factor);
            ASSERT_EQ(job.output_level, job.input_level + 1);

            auto& bucket = levels[job.input_level];
            ASSERT_GE(bucket.size(), merge_factor);
            std::set<std::uint64_t> union_seals;
            for (std::uint32_t i = 0; i < merge_factor; ++i) {
                union_seals.insert(bucket[i].begin(), bucket[i].end());
            }
            bucket.erase(bucket.begin(), bucket.begin() + merge_factor);
            if (bucket.empty()) {
                levels.erase(job.input_level);
            }
            const std::uint64_t output_vectors = union_seals.size() * seal_size;
            total_rewrites += output_vectors;
            levels[job.output_level].push_back(std::move(union_seals));

            ASSERT_TRUE(cascade
                            .commit_job(CommitRequest{job.job_id, next_id++, job.output_level,
                                                      output_vectors})
                            .ok());
        }
    }

    void verify(const Cascade& cascade, std::uint64_t seals_so_far) const {
        const auto digits = expected_base_digits(seals_so_far, merge_factor);
        std::size_t expected_total = 0;
        std::set<std::uint64_t> seen_seals;

        for (const auto& [level, groups] : levels) {
            ASSERT_EQ(cascade.level_count(level), groups.size()) << "level=" << level;
            const auto digit_it = digits.find(level);
            ASSERT_NE(digit_it, digits.end());
            EXPECT_EQ(groups.size(), digit_it->second) << "level=" << level;
            expected_total += groups.size();
            for (const auto& group : groups) {
                for (const std::uint64_t s : group) {
                    EXPECT_TRUE(seen_seals.insert(s).second) << "duplicate seal " << s;
                }
            }
        }
        EXPECT_EQ(seen_seals.size(), seals_so_far);
        EXPECT_EQ(cascade.total_live_segments(), expected_total);
        EXPECT_EQ(cascade.pending_count(), 0U);
        EXPECT_EQ(cascade.metrics().output_vectors_written, total_rewrites);
        EXPECT_EQ(cascade.metrics().input_vectors_merged, total_rewrites);
        EXPECT_EQ(cascade.metrics().output_vectors_written,
                  expected_rewrites(seals_so_far, merge_factor, seal_size));
    }
};

void drain_all(Cascade& cascade, SegmentId& next_id, std::uint64_t nominal_vectors) {
    while (true) {
        auto job_or = cascade.reserve_next_merge();
        ASSERT_TRUE(job_or.ok()) << job_or.status().message();
        const auto& maybe_job = job_or.value();
        if (!maybe_job.has_value()) {
            break;
        }
        const MergeJob& job = *maybe_job;
        std::uint64_t input_vectors = 0;
        const auto entries = cascade.live_entries();
        for (const auto& entry : entries) {
            if (entry.reserved_by == job.job_id) {
                input_vectors += entry.vector_count;
            }
        }
        if (nominal_vectors > 0) {
            EXPECT_EQ(input_vectors % nominal_vectors, 0U);
        }
        const Status st = cascade.commit_job(
            CommitRequest{job.job_id, next_id++, job.output_level, input_vectors});
        ASSERT_TRUE(st.ok()) << st.message();
    }
}

TEST(CascadeValidationTest, RejectsInvalidOptions) {
    EXPECT_EQ(Cascade::create({.merge_factor = 0, .max_pending_jobs = 1}).status().code(),
              StatusCode::invalid_argument);
    EXPECT_EQ(Cascade::create({.merge_factor = 1, .max_pending_jobs = 1}).status().code(),
              StatusCode::invalid_argument);
    EXPECT_EQ(Cascade::create({.merge_factor = 2, .max_pending_jobs = 0}).status().code(),
              StatusCode::invalid_argument);
}

TEST(CascadeValidationTest, AllowsSegmentIdZeroAndRejectsDuplicates) {
    auto cascade_or = Cascade::create({.merge_factor = 2, .max_pending_jobs = 2});
    ASSERT_TRUE(cascade_or.ok());
    Cascade cascade = std::move(cascade_or).value();

    ASSERT_TRUE(cascade.register_sealed(0, 10).ok());
    EXPECT_TRUE(cascade.contains(0));
    EXPECT_EQ(cascade.register_sealed(0, 10).code(), StatusCode::already_exists);
    EXPECT_EQ(cascade.restore_segment(0, 3, 10).code(), StatusCode::already_exists);
    EXPECT_EQ(cascade.total_live_segments(), 1U);

    ASSERT_TRUE(cascade.register_sealed(1, 10).ok());
    auto job_or = cascade.reserve_next_merge();
    ASSERT_TRUE(job_or.ok());
    const auto& maybe_job = job_or.value();
    if (!maybe_job.has_value()) {
        FAIL() << "expected merge job for segments {0, 1}";
    }
    const MergeJob& job = *maybe_job;
    EXPECT_EQ(job.input_ids, (std::vector<SegmentId>{0, 1}));

    // Reject reusing an input ID or wrong level without mutating state.
    EXPECT_EQ(cascade.commit_job(CommitRequest{job.job_id, 0, job.output_level, 20}).code(),
              StatusCode::already_exists);
    EXPECT_EQ(cascade.commit_job(CommitRequest{job.job_id, 2, job.output_level + 1, 20}).code(),
              StatusCode::invalid_argument);
    EXPECT_EQ(cascade.pending_count(), 1U);
    EXPECT_EQ(cascade.level_count(0), 2U);

    ASSERT_TRUE(cascade.commit_job(CommitRequest{job.job_id, 2, job.output_level, 20}).ok());
    EXPECT_EQ(cascade.total_live_segments(), 1U);
    EXPECT_EQ(cascade.level_count(1), 1U);
    EXPECT_FALSE(cascade.contains(0));
    EXPECT_FALSE(cascade.contains(1));
    EXPECT_TRUE(cascade.contains(2));
}

TEST(CascadeShapeTest, BaseTwoKnownSeals) {
    auto cascade_or = Cascade::create({.merge_factor = 2});
    ASSERT_TRUE(cascade_or.ok());
    Cascade cascade = std::move(cascade_or).value();
    SegmentId next_id = 1;
    const std::uint64_t m = 100;

    ASSERT_TRUE(cascade.register_sealed(next_id++, m).ok());
    drain_all(cascade, next_id, m);
    EXPECT_EQ(cascade.level_count(0), 1U);
    EXPECT_EQ(cascade.total_live_segments(), 1U);

    ASSERT_TRUE(cascade.register_sealed(next_id++, m).ok());
    drain_all(cascade, next_id, m);
    EXPECT_EQ(cascade.level_count(0), 0U);
    EXPECT_EQ(cascade.level_count(1), 1U);
    EXPECT_EQ(cascade.total_live_segments(), 1U);

    for (int s = 3; s <= 7; ++s) {
        ASSERT_TRUE(cascade.register_sealed(next_id++, m).ok());
        drain_all(cascade, next_id, m);
    }
    EXPECT_EQ(cascade.level_count(0), 1U);
    EXPECT_EQ(cascade.level_count(1), 1U);
    EXPECT_EQ(cascade.level_count(2), 1U);
    EXPECT_EQ(cascade.total_live_segments(), 3U);

    ASSERT_TRUE(cascade.register_sealed(next_id++, m).ok());
    drain_all(cascade, next_id, m);
    EXPECT_EQ(cascade.level_count(0), 0U);
    EXPECT_EQ(cascade.level_count(1), 0U);
    EXPECT_EQ(cascade.level_count(2), 0U);
    EXPECT_EQ(cascade.level_count(3), 1U);
    EXPECT_EQ(cascade.total_live_segments(), 1U);
}

TEST(CascadeShapeTest, BaseThreeKnownSeals) {
    auto cascade_or = Cascade::create({.merge_factor = 3});
    ASSERT_TRUE(cascade_or.ok());
    Cascade cascade = std::move(cascade_or).value();
    SegmentId next_id = 1;
    const std::uint64_t m = 50;

    for (int s = 1; s <= 17; ++s) {
        ASSERT_TRUE(cascade.register_sealed(next_id++, m).ok());
        drain_all(cascade, next_id, m);
    }
    EXPECT_EQ(cascade.level_count(0), 2U);
    EXPECT_EQ(cascade.level_count(1), 2U);
    EXPECT_EQ(cascade.level_count(2), 1U);
    EXPECT_EQ(cascade.total_live_segments(), 5U);

    for (int s = 18; s <= 26; ++s) {
        ASSERT_TRUE(cascade.register_sealed(next_id++, m).ok());
        drain_all(cascade, next_id, m);
    }
    EXPECT_EQ(cascade.level_count(0), 2U);
    EXPECT_EQ(cascade.level_count(1), 2U);
    EXPECT_EQ(cascade.level_count(2), 2U);
    EXPECT_EQ(cascade.total_live_segments(), 6U);

    ASSERT_TRUE(cascade.register_sealed(next_id++, m).ok());
    drain_all(cascade, next_id, m);
    EXPECT_EQ(cascade.level_count(0), 0U);
    EXPECT_EQ(cascade.level_count(1), 0U);
    EXPECT_EQ(cascade.level_count(2), 0U);
    EXPECT_EQ(cascade.level_count(3), 1U);
    EXPECT_EQ(cascade.total_live_segments(), 1U);
}

TEST(CascadeShapeTest, BaseTwoHundredSealsMatchesExactWriteAmplification) {
    auto cascade_or = Cascade::create({.merge_factor = 2});
    ASSERT_TRUE(cascade_or.ok());
    Cascade cascade = std::move(cascade_or).value();
    SegmentId next_id = 1;
    constexpr std::uint64_t m = 1000;

    for (int s = 1; s <= 100; ++s) {
        ASSERT_TRUE(cascade.register_sealed(next_id++, m).ok());
        drain_all(cascade, next_id, m);
    }
    EXPECT_EQ(cascade.level_count(2), 1U);
    EXPECT_EQ(cascade.level_count(5), 1U);
    EXPECT_EQ(cascade.level_count(6), 1U);
    EXPECT_EQ(cascade.total_live_segments(), 3U);

    EXPECT_EQ(cascade.metrics().sealed_segments, 100U);
    EXPECT_EQ(cascade.metrics().sealed_vectors, 100U * m);
    EXPECT_EQ(cascade.metrics().output_vectors_written, 552U * m);
    EXPECT_EQ(cascade.metrics().input_vectors_merged, 552U * m);
    EXPECT_DOUBLE_EQ(cascade.metrics().write_amplification(), 5.52);
    EXPECT_NE(cascade.metrics().write_amplification(), 6.64);
}

TEST(CascadeDifferentialTest, IndependentOracleAcrossMergeFactors) {
    for (const std::uint32_t merge_factor : {2U, 3U, 4U, 8U}) {
        SCOPED_TRACE(merge_factor);
        constexpr std::uint64_t seal_size = 37;
        auto cascade_or = Cascade::create({.merge_factor = merge_factor, .max_pending_jobs = 8});
        ASSERT_TRUE(cascade_or.ok());
        Cascade cascade = std::move(cascade_or).value();
        DifferentialOracle oracle;
        oracle.merge_factor = merge_factor;
        oracle.seal_size = seal_size;
        SegmentId next_id = 1;

        // Simple deterministic xorshift64 for varied seal-burst sizes.
        std::uint64_t rng = 0x9E3779B97F4A7C15ULL ^ merge_factor;
        auto next_rand = [&rng]() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            return rng;
        };

        std::uint64_t seals_done = 0;
        constexpr std::uint64_t target_seals = 160;
        while (seals_done < target_seals) {
            const std::uint64_t burst =
                std::min<std::uint64_t>(target_seals - seals_done, 1 + (next_rand() % 11));
            for (std::uint64_t i = 0; i < burst; ++i) {
                ASSERT_TRUE(cascade.register_sealed(next_id++, seal_size).ok());
                oracle.on_seal(seals_done);
                ++seals_done;
            }
            oracle.settle_against(cascade, next_id);
            oracle.verify(cascade, seals_done);
        }
    }
}

TEST(CascadeReservationTest, MoreThanTLiveEntriesAndPendingLimit) {
    auto cascade_or = Cascade::create({.merge_factor = 2, .max_pending_jobs = 1});
    ASSERT_TRUE(cascade_or.ok());
    Cascade cascade = std::move(cascade_or).value();

    // Register 3 segments at L0 (more than T=2).
    ASSERT_TRUE(cascade.register_sealed(10, 5).ok());
    ASSERT_TRUE(cascade.register_sealed(20, 5).ok());
    ASSERT_TRUE(cascade.register_sealed(30, 5).ok());

    auto job1_or = cascade.reserve_next_merge();
    ASSERT_TRUE(job1_or.ok());
    const auto& maybe_job1 = job1_or.value();
    if (!maybe_job1.has_value()) {
        FAIL() << "expected merge job for segments {10, 20}";
    }
    const MergeJob& job1 = *maybe_job1;
    EXPECT_EQ(job1.input_ids, (std::vector<SegmentId>{10, 20}));
    EXPECT_EQ(cascade.pending_count(), 1U);

    // At pending limit=1, another reserve returns nullopt cleanly.
    auto blocked_or = cascade.reserve_next_merge();
    ASSERT_TRUE(blocked_or.ok());
    EXPECT_FALSE(blocked_or.value().has_value());

    // Reserved entries remain live and searchable; segment 30 remains unreserved.
    const auto entries = cascade.live_entries();
    ASSERT_EQ(entries.size(), 3U);
    EXPECT_EQ(entries[0].reserved_by, job1.job_id);
    EXPECT_EQ(entries[1].reserved_by, job1.job_id);
    EXPECT_EQ(entries[2].id, 30U);
    EXPECT_EQ(entries[2].reserved_by, 0U);
}

TEST(CascadeReservationTest, DisjointJobsCompleteOutOfOrderWithoutDuplicateVisibility) {
    auto cascade_or = Cascade::create({.merge_factor = 2, .max_pending_jobs = 3});
    ASSERT_TRUE(cascade_or.ok());
    Cascade cascade = std::move(cascade_or).value();

    for (SegmentId id = 1; id <= 5; ++id) {
        ASSERT_TRUE(cascade.register_sealed(id, 10).ok());
    }

    auto job1_or = cascade.reserve_next_merge();
    auto job2_or = cascade.reserve_next_merge();
    auto job3_or = cascade.reserve_next_merge();
    ASSERT_TRUE(job1_or.ok());
    ASSERT_TRUE(job2_or.ok());
    ASSERT_TRUE(job3_or.ok());
    EXPECT_FALSE(job3_or.value().has_value()); // Only 1 unreserved entry left.

    const auto& maybe_job1 = job1_or.value();
    const auto& maybe_job2 = job2_or.value();
    if (!maybe_job1.has_value()) {
        FAIL() << "expected first disjoint merge job";
    }
    if (!maybe_job2.has_value()) {
        FAIL() << "expected second disjoint merge job";
    }
    const MergeJob& job1 = *maybe_job1;
    const MergeJob& job2 = *maybe_job2;
    EXPECT_EQ(job1.input_ids, (std::vector<SegmentId>{1, 2}));
    EXPECT_EQ(job2.input_ids, (std::vector<SegmentId>{3, 4}));

    // Complete job2 first (out of order).
    ASSERT_TRUE(cascade.commit_job(CommitRequest{job2.job_id, 102, 1, 20}).ok());
    EXPECT_EQ(cascade.pending_count(), 1U);
    EXPECT_FALSE(cascade.contains(3));
    EXPECT_FALSE(cascade.contains(4));
    EXPECT_TRUE(cascade.contains(102));
    EXPECT_TRUE(cascade.contains(1));
    EXPECT_TRUE(cascade.contains(2));
    EXPECT_TRUE(cascade.contains(5));
    EXPECT_EQ(cascade.total_live_segments(), 4U);

    // Duplicate completion token is rejected.
    EXPECT_EQ(cascade.commit_job(CommitRequest{job2.job_id, 999, 1, 20}).code(),
              StatusCode::not_found);

    // Now complete job1; L1 now holds {102, 101}, triggering a carry to L2.
    ASSERT_TRUE(cascade.commit_job(CommitRequest{job1.job_id, 101, 1, 20}).ok());
    EXPECT_EQ(cascade.level_count(0), 1U);
    EXPECT_EQ(cascade.level_count(1), 2U);
    EXPECT_TRUE(cascade.has_eligible_merge());

    auto carry_or = cascade.reserve_next_merge();
    ASSERT_TRUE(carry_or.ok());
    const auto& maybe_carry = carry_or.value();
    if (!maybe_carry.has_value()) {
        FAIL() << "expected carry merge job at L1";
    }
    const MergeJob& carry = *maybe_carry;
    EXPECT_EQ(carry.input_level, 1U);
    EXPECT_EQ(carry.output_level, 2U);
    EXPECT_EQ(carry.input_ids, (std::vector<SegmentId>{102, 101}));
}

TEST(CascadeFailureTest, AbortReleasesReservationsAndRejectsStaleTokens) {
    auto cascade_or = Cascade::create({.merge_factor = 2, .max_pending_jobs = 2});
    ASSERT_TRUE(cascade_or.ok());
    Cascade cascade = std::move(cascade_or).value();

    ASSERT_TRUE(cascade.register_sealed(1, 10).ok());
    ASSERT_TRUE(cascade.register_sealed(2, 10).ok());

    auto job_or = cascade.reserve_next_merge();
    ASSERT_TRUE(job_or.ok());
    const auto& maybe_job = job_or.value();
    if (!maybe_job.has_value()) {
        FAIL() << "expected merge job to abort";
    }
    const MergeJob& job = *maybe_job;

    ASSERT_TRUE(cascade.abort_job(job.job_id).ok());
    EXPECT_EQ(cascade.pending_count(), 0U);
    EXPECT_EQ(cascade.metrics().aborted_merges, 1U);
    EXPECT_EQ(cascade.abort_job(job.job_id).code(), StatusCode::not_found);
    EXPECT_EQ(cascade.commit_job(CommitRequest{job.job_id, 99, 1, 20}).code(),
              StatusCode::not_found);

    for (const auto& entry : cascade.live_entries()) {
        EXPECT_EQ(entry.reserved_by, 0U);
    }

    // Inputs are eligible again.
    auto retry_or = cascade.reserve_next_merge();
    ASSERT_TRUE(retry_or.ok());
    const auto& maybe_retry = retry_or.value();
    if (!maybe_retry.has_value()) {
        FAIL() << "expected retry merge job after abort";
    }
    EXPECT_NE(maybe_retry->job_id, job.job_id);
}

TEST(CascadeEdgeCasesTest, DeletionShrunkenInputsRemainEligible) {
    auto cascade_or = Cascade::create({.merge_factor = 2});
    ASSERT_TRUE(cascade_or.ok());
    Cascade cascade = std::move(cascade_or).value();

    ASSERT_TRUE(cascade.register_sealed(1, 0).ok());
    ASSERT_TRUE(cascade.register_sealed(2, 1).ok());

    auto job_or = cascade.reserve_next_merge();
    ASSERT_TRUE(job_or.ok());
    const auto& maybe_job = job_or.value();
    if (!maybe_job.has_value()) {
        FAIL() << "expected merge job for deletion-shrunken inputs";
    }
    const MergeJob& job = *maybe_job;
    ASSERT_TRUE(cascade.commit_job(CommitRequest{job.job_id, 3, 1, 1}).ok());
    EXPECT_EQ(cascade.level_count(1), 1U);
    EXPECT_EQ(cascade.metrics().input_vectors_merged, 1U);
    EXPECT_EQ(cascade.metrics().output_vectors_written, 1U);
}

TEST(CascadeEdgeCasesTest, DetectsLevelOverflowWithoutWrapping) {
    auto cascade_or = Cascade::create({.merge_factor = 2});
    ASSERT_TRUE(cascade_or.ok());
    Cascade cascade = std::move(cascade_or).value();

    constexpr std::uint32_t max_level = std::numeric_limits<std::uint32_t>::max();
    ASSERT_TRUE(cascade.restore_segment(1, max_level, 100).ok());
    ASSERT_TRUE(cascade.restore_segment(2, max_level, 100).ok());
    EXPECT_EQ(cascade.metrics().sealed_segments, 0U);
    EXPECT_EQ(cascade.metrics().restored_segments, 2U);
    EXPECT_FALSE(cascade.has_eligible_merge());
    EXPECT_TRUE(cascade.has_level_overflow());

    auto res = cascade.reserve_next_merge();
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().code(), StatusCode::resource_exhausted);
    EXPECT_EQ(cascade.level_count(max_level), 2U);
    EXPECT_EQ(cascade.level_count(0), 0U);
}

TEST(CascadeEdgeCasesTest, VacuumSharesReservationExclusionAndEmptyReplacement) {
    auto cascade_or = Cascade::create({.merge_factor = 2, .max_pending_jobs = 2});
    ASSERT_TRUE(cascade_or.ok());
    Cascade cascade = std::move(cascade_or).value();

    ASSERT_TRUE(cascade.register_sealed(1, 10).ok());
    ASSERT_TRUE(cascade.register_sealed(2, 10).ok());

    auto vac_or = cascade.reserve_single(1);
    ASSERT_TRUE(vac_or.ok());
    const MergeJob& vac = vac_or.value();
    EXPECT_EQ(vac.kind, JobKind::vacuum);
    EXPECT_EQ(vac.output_level, vac.input_level);

    // Merge cannot double-reserve segment 1; second vacuum on segment 1 also fails.
    auto merge_or = cascade.reserve_next_merge();
    ASSERT_TRUE(merge_or.ok());
    EXPECT_FALSE(merge_or.value().has_value());
    EXPECT_EQ(cascade.reserve_single(1).status().code(), StatusCode::failed_precondition);

    // Same-level vacuum replacement commits cleanly.
    ASSERT_TRUE(cascade.commit_job(CommitRequest{vac.job_id, 10, 0, 4}).ok());
    EXPECT_EQ(cascade.level_count(0), 2U);
    EXPECT_FALSE(cascade.contains(1));
    EXPECT_TRUE(cascade.contains(10));

    // Empty-replacement draft seam removes both inputs without adding a segment.
    auto merge2_or = cascade.reserve_next_merge();
    ASSERT_TRUE(merge2_or.ok());
    const auto& maybe_merge2 = merge2_or.value();
    if (!maybe_merge2.has_value()) {
        FAIL() << "expected merge job for empty replacement";
    }
    const MergeJob& merge2 = *maybe_merge2;
    ASSERT_TRUE(cascade.commit_empty_replacement(merge2.job_id).ok());
    EXPECT_TRUE(cascade.empty());
    EXPECT_EQ(cascade.metrics().empty_replacements, 1U);
    EXPECT_EQ(cascade.commit_empty_replacement(merge2.job_id).code(), StatusCode::not_found);
}

} // namespace
} // namespace vdb::lsm
