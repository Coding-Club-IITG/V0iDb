#pragma once

#include "nearest_index.hpp"
#include "split.hpp"

#include <algorithm>
#include <unordered_map>
#include <utility>

namespace vdb::inplace {

// A single split pass, including both recursive children. Reads see earlier staged
// changes. Only the serial phase writes the maps. The base owns disposable role
// stamps; the pending row gets a separate stamp until it has real storage.
class SplitStage {
  public:
    explicit SplitStage(ActiveState& state)
        : split_counter(state.split_counter), base_(state), working_(state.params()) {}

    void stage_input(VectorView input) {
        pending_.assign(stride(), 0);
        std::copy(input.begin(), input.end(), pending_.begin());
    }

    const Params& params() const noexcept { return base_.params(); }
    float overlap_factor() const noexcept { return base_.overlap_factor(); }
    std::uint32_t stride() const noexcept { return base_.stride(); }
    std::size_t row_count() const noexcept { return base_.row_count() + !pending_.empty(); }
    std::size_t posting_count() const noexcept { return base_.posting_count() + children_.size(); }

    const std::uint8_t* row(RowId r) const noexcept {
        return r == base_.row_count() ? pending_.data() : base_.row(r);
    }
    const VectorState& row_state(RowId r) const {
        const auto it = rows_.find(r);
        return it == rows_.end() ? base_.rows[r] : it->second;
    }
    void set_row(RowId r, VectorState value) { rows_.insert_or_assign(r, std::move(value)); }

    const Posting& posting(std::size_t p) const {
        if (p >= base_.posting_count()) {
            return children_[p - base_.posting_count()];
        }
        const auto it = changed_.find(static_cast<PostingId>(p));
        return it == changed_.end() ? base_.postings[p] : it->second;
    }
    Posting& edit(PostingId p) {
        if (p >= base_.posting_count()) {
            return children_[p - base_.posting_count()];
        }
        return changed_.try_emplace(p, base_.postings[p]).first->second;
    }
    PostingId add_child(Posting child) {
        const auto id = static_cast<PostingId>(posting_count());
        children_.push_back(std::move(child));
        return id;
    }

    const Hierarchy& hierarchy() const noexcept {
        return patched_ ? working_.hierarchy : base_.hierarchy;
    }
    void patch(PostingId a, PostingId b, Counters& counters);

    void begin_marks() {
        if (++base_.scratch_epoch == 0) {
            std::fill(base_.scratch_stamp.begin(), base_.scratch_stamp.end(), 0U);
            base_.scratch_epoch = 1;
        }
        pending_marked_ = false;
    }
    void mark(RowId r, std::uint8_t role) {
        if (r == base_.row_count()) {
            pending_marked_ = true;
        } else {
            base_.scratch_stamp[r] = base_.scratch_epoch;
            base_.scratch_role[r] = role;
        }
    }
    bool marked(RowId r) const noexcept {
        return r == base_.row_count() ? pending_marked_
                                      : base_.scratch_stamp[r] == base_.scratch_epoch;
    }

    // Reserve while failures are still allowed. For insertion, the caller appends
    // the pending vector to its pre-reserved storage immediately before publish.
    void reserve_publication();
    void publish() noexcept;

    std::uint64_t split_counter;

  private:
    ActiveState& base_;
    std::vector<std::uint8_t, detail::BlockAllocator<std::uint8_t>> pending_;
    ActiveState working_; // Only parameters and the privately patched hierarchy.
    bool patched_ = false;
    bool pending_marked_ = false;
    std::unordered_map<RowId, VectorState> rows_;
    std::unordered_map<PostingId, Posting> changed_;
    std::vector<Posting> children_;
};

bool needs_split(const Params& params, const Posting& posting, std::size_t owned) noexcept;
Status split_and_repair(SplitStage& stage, PostingId p, const SplitOptions& options,
                        SplitReport& report, Counters& counters);
Status repair_after_split(SplitStage& stage, const SplitEvent& event, const RepairOptions& options,
                          RepairStats& stats, Counters& counters);
Status nearest_index_apply_deltas(SplitStage& stage, std::vector<NearestDelta>& deltas);

} // namespace vdb::inplace
