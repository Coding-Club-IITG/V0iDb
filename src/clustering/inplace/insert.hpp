#pragma once

#include "split_stage.hpp"

#include <memory>

namespace vdb::inplace {

struct InsertPlan {
    VectorState row;
    CentroidDistance owner_distance = 0;
};

// All allocation, routing and repair precede admission of the ID. A simple
// append only needs its plan. A splitting row owns the private pass instead.
struct PreparedInsert {
    InsertPlan plan;
    std::unique_ptr<ActiveState> seed;
    std::unique_ptr<SplitStage> stage;
    std::size_t splits = 0;
    bool displaced = false;

    // Caller holds exclusive access and has reserved all row storage.
    void publish(ActiveState& state, VectorView input, VecId id, Counters& counters) noexcept;
};

[[nodiscard]] StatusOr<InsertPlan> plan_insert(const ActiveState& state,
                                               std::span<const routing::Candidate> candidates);
[[nodiscard]] StatusOr<PreparedInsert> bootstrap_row(const ActiveState& state, VectorView input);
[[nodiscard]] StatusOr<PreparedInsert> apply_row(ActiveState& state, VectorView input,
                                                 InsertPlan plan, const SplitOptions& options,
                                                 Counters& work);

} // namespace vdb::inplace
