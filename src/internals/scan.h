#pragma once

#include "vdb/counters.hpp"
#include "vdb/segment.hpp"
#include "vdb/status.hpp"
#include "vdb/storage.hpp"
#include "vdb/topk.hpp"
#include "vdb/types.hpp"

#include <cstdint>
#include <vector>

namespace vdb::scan {
class SeenSet {
  public:
    void reset(std::size_t row_count);
    void clear() noexcept;
    [[nodiscard]] bool test_and_set(RowId row) noexcept;

    [[nodiscard]] bool contains(RowId row) const noexcept;

    [[nodiscard]] std::size_t row_count() const noexcept { return stamps_.size(); }

  private:
    std::vector<std::uint32_t> stamps_;
    std::uint32_t epoch_ = 0;
};

struct Options {
    ScanDistance distance_budget = 0;
};
Status posting(VectorView query, const VectorStore& store, const PostingView& posting,
               SeenSet& seen, Counters& counters, TopK& out, const Options& options = {});

}