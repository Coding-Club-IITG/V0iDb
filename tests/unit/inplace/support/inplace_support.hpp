#pragma once

// Test support for the in-place split-repair module.
//
//   shadow      full O(N*K) recomputation of every repaired field (the gate's reference)
//   consistency mirror invariants + stored-distance integrity + exact radii (any routing mode)
//   stub_insert insert path with FROZEN centroids (design note section 10: the gate runs
//               against a stub insert so it does not wait for the insert half)
//   TestPool    a vdb::ThreadPool with fixed-grain chunks (stand-in until Internals lands)
//   generators  deterministic integer-only data (identical bytes on every compiler)

#include "active_state.hpp"
#include "hierarchy_patch.hpp"
#include "repair.hpp"
#include "router.hpp"
#include "split.hpp"

#include "vdb/counters.hpp"
#include "vdb/status.hpp"
#include "vdb/threading.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace vdb::inplace::test {

// ---- shadow ------------------------------------------------------------------------------------
struct Expected {
    std::vector<VectorState> rows;
    std::vector<std::vector<RowId>> owned;
    std::vector<std::vector<OverlapEntry>> posting_overlap;
    std::vector<std::vector<RowId>> nearest_of;
    std::vector<CentroidDistance> radius_sq;
};

// Exhaustive semantics with owners taken from state.rows[r].owner and centroids as stored.
Expected full_recompute(const ActiveState& state);
// "" when every repaired field is bit-identical to full_recompute, else the first difference.
std::string compare_full(const ActiveState& state);
// Mirror invariants, stored distances == recomputed, exact radii. Holds in beam mode too.
std::string check_consistency(const ActiveState& state);
std::uint64_t state_hash(const ActiveState& state);

// ---- insert stub -------------------------------------------------------------------------------
struct InsertOptions {
    RoutingOptions routing;
    SplitOptions split;
};

Status stub_insert(ActiveState& state, std::span<const std::uint8_t> vector, VecId id,
                   const InsertOptions& options, SplitReport& report, Counters& counters);

// Loads vectors with given centroids and owners, computes every field exhaustively and builds
// a hierarchy. For hand-built cases.
void bulk_load(ActiveState& state, const std::vector<std::vector<std::uint8_t>>& vectors,
               const std::vector<std::vector<float>>& centroids,
               const std::vector<PostingId>& owners);

// ---- thread pool -------------------------------------------------------------------------------
class TestPool final : public ThreadPool {
  public:
    explicit TestPool(std::size_t threads) : threads_(threads == 0 ? 1 : threads) {}
    Status parallel_for(std::size_t count, std::size_t grain, const ChunkTask& task) override;
    StatusOr<std::future<Status>> submit(Task task) override;
    std::size_t size() const noexcept override { return threads_; }

  private:
    std::size_t threads_;
};

// ---- data --------------------------------------------------------------------------------------
class Rng {
  public:
    explicit Rng(std::uint64_t seed) : s_(seed) {}
    std::uint64_t next() noexcept;
    std::uint64_t below(std::uint64_t n) noexcept { return n == 0 ? 0 : next() % n; }

  private:
    std::uint64_t s_;
};

enum class DataKind { blobs, uniform, low_entropy, duplicates, sift_like };
const char* name(DataKind kind);

struct DataShape {
    std::size_t rows;
    std::uint32_t dimension;
};

// n vectors of `dim` uint8 values, row-major. Integer arithmetic only.
std::vector<std::uint8_t> make_data(DataKind kind, DataShape shape, std::uint64_t seed);

// Mean squared distance between random pairs: a scale for the capacity weight.
float typical_sq_distance(std::span<const std::uint8_t> data, std::uint32_t dim);

} // namespace vdb::inplace::test
