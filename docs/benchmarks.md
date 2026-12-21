# Distance benchmarks

## Local baseline, 19 December 2026

Measured on an Intel Core i5-1235U, Windows build 26300.10248, with MinGW-w64 GCC
15.1.0 and Google Benchmark 1.10.0. The machine reports 12 logical CPUs. Each
benchmark runs with one benchmark thread. The host was not pinned to a core.

The Release build used C++20, `-O3 -DNDEBUG -march=x86-64-v2 -fno-fast-math
-ffp-contract=off` and the project's warning flags. `-w` was also supplied to
work around existing MinGW warnings in `platform_win32.cpp`. The sanitizer was
`none`. These measurements were taken on Windows because WSL access was denied.

The table contains the median of five repetitions at dimension 128. Time is
Google Benchmark's CPU time per iteration in microseconds. Rates are its
`items_per_second` medians, rounded to whole items. One item is a vector for
one-to-many, a distance pair for many-to-many, and a scanned row for posting
scans. Permuted scans count unique rows. Windows CPU timer resolution and host
load can affect the reported rates.

| Benchmark | Workload arguments | Median CPU time (µs) | Items/s |
|---|---:|---:|---:|
| One-to-many uint8 | 256 | 2.441 | 104,857,600 |
| One-to-many uint8 | 4096 | 38.926 | 105,224,602 |
| One-to-many uint8 | 65536 | 698.324 | 93,847,552 |
| One-to-many uint8 | 262144 | 3125.000 | 83,886,080 |
| One-to-many uint8–float | 256 | 15.695 | 16,311,182 |
| One-to-many uint8–float | 4096 | 244.141 | 16,777,216 |
| One-to-many uint8–float | 65536 | 4166.667 | 15,728,640 |
| Many-to-many uint8–float | 4096 × 16 | 5681.818 | 11,534,336 |
| Many-to-many uint8–float | 4096 × 256 | 93750.000 | 11,184,811 |
| Many-to-many float–float | 4096 × 16 | 7211.538 | 9,087,659 |
| Many-to-many float–float | 4096 × 256 | 93750.000 | 11,184,811 |
| Posting scan, contiguous | 300 | 8.758 | 34,252,800 |
| Posting scan, contiguous | 4096 | 125.000 | 32,768,000 |
| Posting scan, permuted | 300 | 10.510 | 28,544,000 |
| Posting scan, permuted | 4096 | 163.490 | 24,833,280 |

## WSL2 baseline, 19 December 2026

Measured on an Intel Core i5-1235U with 12 logical CPUs, Ubuntu 24.04.1 LTS
on WSL2 (x86-64), GCC 13.3.0 and Google Benchmark 1.10.0. Each benchmark
uses one thread. CPU affinity was not recorded. The Release configuration used
the project's default GCC options, including `-O3 -DNDEBUG -march=x86-64-v2
-fno-fast-math -ffp-contract=off`, with sanitizers disabled.

These are medians of five repetitions at dimension 128. Times are CPU time per
iteration in microseconds. Rates are items/s, rounded to the nearest item.
Item definitions are the same as in the Windows table above. WSL scheduling
and host load can affect measurements.

| Benchmark | Workload arguments | Median CPU time (µs) | Items/s |
|---|---:|---:|---:|
| One-to-many uint8 | 256 | 2.209 | 115,884,747 |
| One-to-many uint8 | 4096 | 37.808 | 108,337,072 |
| One-to-many uint8 | 65536 | 700.352 | 93,575,798 |
| One-to-many uint8 | 262144 | 3496.264 | 74,978,317 |
| One-to-many uint8–float | 256 | 9.406 | 27,216,947 |
| One-to-many uint8–float | 4096 | 152.166 | 26,917,988 |
| One-to-many uint8–float | 65536 | 3334.901 | 19,651,560 |
| Many-to-many uint8–float | 4096 × 16 | 3028.980 | 21,636,326 |
| Many-to-many uint8–float | 4096 × 256 | 47330.452 | 22,154,363 |
| Many-to-many float–float | 4096 × 16 | 3323.616 | 19,718,283 |
| Many-to-many float–float | 4096 × 256 | 49218.769 | 21,304,393 |
| Posting scan, contiguous | 300 | 8.469 | 35,422,538 |
| Posting scan, contiguous | 4096 | 113.014 | 36,243,155 |
| Posting scan, permuted | 300 | 10.891 | 27,545,350 |
| Posting scan, permuted | 4096 | 258.754 | 15,690,553 |

## Reproduce

On Windows with MinGW and Ninja, the local build used the commands below.
The `-w` workaround suppresses warnings for the entire build. On Linux, omit
`-DCMAKE_CXX_FLAGS=-w` when the standard build succeeds.

```sh
cmake -S . -B build/bench-release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ \
  -DCMAKE_CXX_FLAGS=-w -DVDB_SANITIZER=none \
  -DVDB_BUILD_BENCHMARKS=ON -DBUILD_TESTING=OFF
cmake --build build/bench-release --target vdb_distance_benchmark --parallel
./build/bench-release/bench/vdb_distance_benchmark \
  --benchmark_min_time=0.1s --benchmark_repetitions=5 \
  --benchmark_out=build/bench-release/distance.json --benchmark_out_format=json
```

For WSL2, build in the Linux filesystem to avoid permission issues when
extracting dependencies on a Windows-mounted drive.

```sh
b=$(mktemp -d "$HOME/vdb-bench-XXXXXX")
cmake -S . -B "$b" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++ -DVDB_SANITIZER=none \
  -DVDB_BUILD_BENCHMARKS=ON -DBUILD_TESTING=OFF
cmake --build "$b" --target vdb_distance_benchmark --parallel 4
"$b/bench/vdb_distance_benchmark" --benchmark_min_time=0.1s \
  --benchmark_repetitions=5 --benchmark_display_aggregates_only=true \
  --benchmark_out="$b/distance.json" --benchmark_out_format=json
```

The Linux Release CI job also uploads `distance.json` as the
`distance-benchmark` artifact. CI runner hardware can vary, so compare rates
with the recorded environment in mind.
