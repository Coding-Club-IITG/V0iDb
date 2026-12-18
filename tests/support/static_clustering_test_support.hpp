#pragma once

#include "vdb/storage.hpp"
#include "vdb/threading.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <future>
#include <thread>
#include <vector>

// Test substitutes only. Production clustering uses the shared interfaces.
namespace vdb::clustering::test_support {

class TestPool final : public ThreadPool {
  public:
    TestPool(std::size_t workers, bool reverse = false) : workers_(workers), reverse_(reverse) {}

    Status parallel_for(std::size_t count, std::size_t grain, const ChunkTask& task) override {
        ++calls;
        if (grain != 4096) {
            return Status(StatusCode::internal, "unexpected clustering grain");
        }
        if (calls == fail_call) {
            return Status(StatusCode::unavailable, "injected scheduling failure");
        }
        const auto chunks = count / grain + (count % grain != 0);
        std::vector<Status> statuses(chunks);
        std::atomic<std::size_t> next{0};
        std::vector<std::jthread> workers;
        for (std::size_t w = 0; w < std::min(workers_, chunks); ++w) {
            workers.emplace_back([&] {
                for (;;) {
                    const auto index = next.fetch_add(1);
                    if (index >= chunks) {
                        break;
                    }
                    const auto chunk = reverse_ ? chunks - 1 - index : index;
                    statuses[chunk] =
                        task(chunk * grain, std::min((chunk + 1) * grain, count), chunk);
                }
            });
        }
        workers.clear(); // Join every worker before reading task results.
        for (const auto& status : statuses) {
            if (!status.ok()) {
                return status;
            }
        }
        return {};
    }

    StatusOr<std::future<Status>> submit(Task) override {
        return Status(StatusCode::unimplemented, "test pool only supports parallel_for");
    }
    std::size_t size() const noexcept override { return workers_; }

    std::size_t calls = 0;
    std::size_t fail_call = 0;

  private:
    std::size_t workers_;
    bool reverse_;
};

class TestVectors final : public VectorStore {
  public:
    TestVectors(std::size_t rows, std::uint32_t dimension)
        : rows_(rows), dimension_(dimension), stride_(((dimension + 31) / 32) * 32),
          data(rows * stride_, 0) {}

    std::uint64_t size() const noexcept override { return rows_; }
    std::uint32_t dimension() const noexcept override { return dimension_; }
    std::uint32_t stride() const noexcept override { return stride_; }
    StatusOr<VectorView> at(RowId row) const override {
        if (row >= rows_) {
            return Status(StatusCode::not_found, "invalid test row");
        }
        if (fail_reads || row == failed_row) {
            return Status(StatusCode::io_error, "injected vector read failure");
        }
        if (row == second_failed_row) {
            return Status(StatusCode::not_found, "higher-chunk read failure");
        }
        return VectorView(data.data() + static_cast<std::size_t>(row) * stride_,
                          short_rows ? stride_ - 1 : stride_);
    }
    StatusOr<VectorBlock> block(RowId, std::size_t) const override {
        return Status(StatusCode::unimplemented, "unused by these tests");
    }
    StatusOr<VecId> id(RowId row) const override { return static_cast<VecId>(row); }

    bool fail_reads = false;
    bool short_rows = false;
    RowId failed_row = invalid_posting;
    RowId second_failed_row = invalid_posting;

  private:
    std::size_t rows_;
    std::uint32_t dimension_;
    std::uint32_t stride_;

  public:
    std::vector<std::uint8_t> data;
};

} // namespace vdb::clustering::test_support
