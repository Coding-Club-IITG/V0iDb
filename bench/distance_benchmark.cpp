#include "internals/scan.h"

#include "vdb/counters.hpp"
#include "vdb/distance.hpp"
#include "vdb/storage.hpp"
#include "vdb/topk.hpp"
#include "vdb/types.hpp"

#include <benchmark/benchmark.h>

#include <algorithm>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace {

constexpr std::uint32_t kDim = 128U;
constexpr std::uint32_t kStride = 128U;

struct Seed {
    std::uint32_t value;
};

std::vector<std::uint8_t> random_bytes(std::size_t count, Seed seed) {
    std::vector<std::uint8_t> data(count);
    std::mt19937 random(seed.value);
    std::uniform_int_distribution<int> byte(0, 255);
    for (std::uint8_t& value : data) {
        value = static_cast<std::uint8_t>(byte(random));
    }
    return data;
}

std::vector<float> random_floats(std::size_t count, Seed seed) {
    std::vector<float> data(count);
    std::mt19937 random(seed.value);
    std::uniform_real_distribution<float> value(0.0F, 255.0F);
    for (float& slot : data) {
        slot = value(random);
    }
    return data;
}

template <typename Out, typename Call>
void run_kernel(benchmark::State& state, std::vector<Out>& out, Call call) {
    for (auto unused : state) {
        (void)unused;
        vdb::Status status = call();
        benchmark::DoNotOptimize(status);
        Out* sink = out.data();
        benchmark::DoNotOptimize(sink);
        benchmark::ClobberMemory();
    }
}

void BM_l2_one_to_many_u8(benchmark::State& state) {
    const auto rows = static_cast<std::size_t>(state.range(0));
    const std::vector<std::uint8_t> base = random_bytes(rows * kStride, Seed{1U});
    const std::vector<std::uint8_t> query = random_bytes(kStride, Seed{2U});
    const vdb::VectorBlock block{base, rows, kDim, kStride};
    std::vector<vdb::ScanDistance> out(rows, 0);
    vdb::Counters counters;

    run_kernel(state, out,
               [&] { return vdb::distance::l2_one_to_many(query, block, out, counters); });
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(rows));
    state.SetBytesProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(rows) * kStride);
}
BENCHMARK(BM_l2_one_to_many_u8)->Arg(256)->Arg(4096)->Arg(65536)->Arg(262144);

void BM_l2_one_to_many_f32(benchmark::State& state) {
    const auto rows = static_cast<std::size_t>(state.range(0));
    const std::vector<float> centroids = random_floats(rows * kStride, Seed{3U});
    const std::vector<std::uint8_t> query = random_bytes(kStride, Seed{4U});
    const vdb::CentroidBlock block{centroids, rows, kDim, kStride};
    std::vector<vdb::CentroidDistance> out(rows, 0.0F);
    vdb::Counters counters;

    run_kernel(state, out,
               [&] { return vdb::distance::l2_one_to_many(query, block, out, counters); });
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(rows));
}
BENCHMARK(BM_l2_one_to_many_f32)->Arg(256)->Arg(4096)->Arg(65536);

void BM_l2_many_to_many_u8_f32(benchmark::State& state) {
    const auto vectors = static_cast<std::size_t>(state.range(0));
    const auto centroids = static_cast<std::size_t>(state.range(1));
    const std::vector<std::uint8_t> vector_data = random_bytes(vectors * kStride, Seed{5U});
    const std::vector<float> centroid_data = random_floats(centroids * kStride, Seed{6U});
    const vdb::VectorBlock vector_block{vector_data, vectors, kDim, kStride};
    const vdb::CentroidBlock centroid_block{centroid_data, centroids, kDim, kStride};
    std::vector<vdb::CentroidDistance> out(vectors * centroids, 0.0F);
    vdb::Counters counters;

    run_kernel(state, out, [&] {
        return vdb::distance::l2_many_to_many(vector_block, centroid_block, out, counters);
    });
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(vectors * centroids));
}
BENCHMARK(BM_l2_many_to_many_u8_f32)->Args({4096, 16})->Args({4096, 256});

void BM_l2_many_to_many_f32_f32(benchmark::State& state) {
    const auto vectors = static_cast<std::size_t>(state.range(0));
    const auto centroids = static_cast<std::size_t>(state.range(1));
    const std::vector<float> vector_data = random_floats(vectors * kStride, Seed{7U});
    const std::vector<float> centroid_data = random_floats(centroids * kStride, Seed{8U});
    const vdb::CentroidBlock vector_block{vector_data, vectors, kDim, kStride};
    const vdb::CentroidBlock centroid_block{centroid_data, centroids, kDim, kStride};
    std::vector<vdb::CentroidDistance> out(vectors * centroids, 0.0F);
    vdb::Counters counters;

    run_kernel(state, out, [&] {
        return vdb::distance::l2_many_to_many(vector_block, centroid_block, out, counters);
    });
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(vectors * centroids));
}
BENCHMARK(BM_l2_many_to_many_f32_f32)->Args({4096, 16})->Args({4096, 256});

class BenchStore final : public vdb::VectorStore {
  public:
    BenchStore(std::size_t rows, std::uint32_t seed)
        : data_(random_bytes(rows * kStride, Seed{seed})), rows_(rows) {}

    std::uint64_t size() const noexcept override { return rows_; }
    std::uint32_t dimension() const noexcept override { return kDim; }
    std::uint32_t stride() const noexcept override { return kStride; }

    vdb::StatusOr<vdb::VectorView> at(vdb::RowId row) const override {
        return vdb::VectorView(data_).subspan(static_cast<std::size_t>(row) * kStride, kStride);
    }
    vdb::StatusOr<vdb::VectorBlock> block(vdb::RowId first, std::size_t count) const override {
        return vdb::VectorBlock{vdb::VectorView(data_).subspan(
                                    static_cast<std::size_t>(first) * kStride, count * kStride),
                                count, kDim, kStride};
    }
    vdb::StatusOr<vdb::VecId> id(vdb::RowId row) const override {
        return static_cast<vdb::VecId>(row);
    }

  private:
    std::vector<std::uint8_t> data_;
    std::size_t rows_;
};

class BenchTopK final : public vdb::TopK {
  public:
    vdb::Status reset(std::size_t k, std::size_t /*max_candidates*/) override {
        k_ = k;
        held_.clear();
        held_.reserve(k + 1U);
        return {};
    }
    vdb::Status push(vdb::Result candidate) override {
        if (held_.size() == k_ && !(candidate.distance < held_.back().distance)) {
            return {};
        }
        const auto slot =
            std::lower_bound(held_.begin(), held_.end(), candidate, vdb::ResultLess{});
        held_.insert(slot, candidate);
        if (held_.size() > k_) {
            held_.pop_back();
        }
        return {};
    }
    vdb::Status merge(std::span<const vdb::Result> candidates) override {
        for (const vdb::Result& candidate : candidates) {
            if (vdb::Status status = push(candidate); !status.ok()) {
                return status;
            }
        }
        return {};
    }
    vdb::StatusOr<std::size_t> sorted(std::span<vdb::Result> out) const override {
        const std::size_t written = std::min(out.size(), held_.size());
        std::copy_n(held_.begin(), written, out.begin());
        return written;
    }

  private:
    std::vector<vdb::Result> held_;
    std::size_t k_ = 0U;
};

enum class RowOrder { Contiguous, Permuted };

void run_scan(benchmark::State& state, RowOrder order) {
    constexpr std::size_t kStoreRows = 262144U; // 32 MiB, past L3
    const auto owned_count = static_cast<std::size_t>(state.range(0));
    const BenchStore store(kStoreRows, 9U);
    const std::vector<std::uint8_t> query = random_bytes(kStride, Seed{10U});

    std::vector<vdb::RowId> owned(owned_count);
    if (order == RowOrder::Contiguous) {
        for (std::size_t i = 0; i < owned_count; ++i) {
            owned[i] = static_cast<vdb::RowId>(i);
        }
    } else {
        std::mt19937 random(11U);
        std::uniform_int_distribution<std::size_t> row(0U, kStoreRows - 1U);
        for (std::size_t i = 0; i < owned_count; ++i) {
            owned[i] = static_cast<vdb::RowId>(row(random));
        }
        std::sort(owned.begin(), owned.end());
        owned.erase(std::unique(owned.begin(), owned.end()), owned.end());
        std::shuffle(owned.begin(), owned.end(), random);
    }

    vdb::PostingView posting;
    posting.id = 0U;
    posting.owned = owned;
    posting.radius = 0.0F;

    vdb::scan::SeenSet seen;
    seen.reset(kStoreRows);
    BenchTopK top;

    for (auto unused : state) {
        (void)unused;
        seen.clear();
        vdb::Status reset_status = top.reset(10U, 0U);
        benchmark::DoNotOptimize(reset_status);
        vdb::Counters call_counters;
        vdb::Status status = vdb::scan::posting(query, store, posting, seen, call_counters, top);
        benchmark::DoNotOptimize(status);
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(owned.size()));
    state.counters["rows"] = static_cast<double>(owned.size());
}

void BM_scan_posting_contiguous(benchmark::State& state) {
    run_scan(state, RowOrder::Contiguous);
}
BENCHMARK(BM_scan_posting_contiguous)->Arg(300)->Arg(4096);

void BM_scan_posting_permuted(benchmark::State& state) {
    run_scan(state, RowOrder::Permuted);
}
BENCHMARK(BM_scan_posting_permuted)->Arg(300)->Arg(4096);

} // namespace