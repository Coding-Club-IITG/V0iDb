# V0iDB

A C++20 vector database implementation by Coding Club IIT Guwahati.

[![CI](https://github.com/Coding-Club-IITG/V0iDB/actions/workflows/ci.yml/badge.svg)](https://github.com/Coding-Club-IITG/V0iDB/actions/workflows/ci.yml)

## Build

Requirements: GCC 13+, Clang 17+, or MSVC 2022+, CMake 3.21+, and Ninja for GCC/Clang builds.
Optional Python 3 for fixture verification.

Tests use GoogleTest and CTest. Release benchmarks use Google Benchmark.
CMake uses installed packages when available and downloads pinned versions otherwise.

```sh
cmake --preset linux-gcc
cmake --build --preset linux-gcc --parallel
ctest --preset linux-gcc
```

Available presets:

| Preset            | Toolchain                              |
| ----------------- | -------------------------------------- |
| `linux-gcc`       | GCC on Linux                           |
| `linux-clang`     | Clang on Linux                         |
| `macos-clang`     | Xcode Clang on macOS                   |
| `windows-msvc`    | Visual Studio 2022 or newer            |
| `windows-gcc`     | GCC/MinGW on Windows                   |
| `debug`           | Linux GCC with ASan and UBSan          |
| `tsan`            | Linux GCC with TSan                    |
| `release`         | Linux GCC, optimized with benchmarks   |
| `windows-release` | Windows GCC, optimized with benchmarks |

## Documentation

- [Architecture](docs/architecture.md)
- [Interface contracts](docs/interfaces.md)
- [Test fixtures](docs/fixtures.md)
- [Build and test setup](docs/build.md)
