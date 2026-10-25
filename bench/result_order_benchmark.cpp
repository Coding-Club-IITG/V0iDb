#include "vdb/types.hpp"

#include <benchmark/benchmark.h>

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

namespace {

void SortResults(benchmark::State& state) {
    const auto count = static_cast<std::size_t>(state.range(0));
    std::mt19937_64 random(20261025);
    std::vector<vdb::Result> input;
    input.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        input.push_back(
            {static_cast<vdb::VecId>(i), static_cast<vdb::ScanDistance>(random() % 10000)});
    }
    std::vector<vdb::Result> results(count);
    for (auto _ : state) {
        (void)_;
        state.PauseTiming();
        std::copy(input.begin(), input.end(), results.begin());
        state.ResumeTiming();
        std::sort(results.begin(), results.end(), vdb::ResultLess{});
        benchmark::DoNotOptimize(results.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * state.range(0));
}

BENCHMARK(SortResults)->Arg(1000)->Arg(10000);

} // namespace
