# Build and test setup

CMake separates the library, tests, and benchmarks. CTest runs the GoogleTest
cases and the Python fixture check. `BUILD_TESTING=OFF` disables test dependencies.
`VDB_BUILD_BENCHMARKS=ON` enables benchmarks in an unsanitized Release build.

## Linux and WSL2

The `debug` preset enables AddressSanitizer and UndefinedBehaviorSanitizer.
`tsan` enables ThreadSanitizer separately. `release` enables optimization and
benchmarks.

GCC sanitizer builds report `-Wmaybe-uninitialized` without treating it as an
error because instrumentation can cause false positives. Other warnings remain
errors, as do all enabled warnings in unsanitized builds. See the
[GCC sanitizer documentation](https://gcc.gnu.org/onlinedocs/gcc/Instrumentation-Options.html).

```sh
cmake --preset debug
cmake --build --preset debug --parallel
ctest --preset debug
```

Tests are labelled `unit` and `differential`. For example,
`ctest --preset debug -L differential` runs the C++ oracle comparisons.
The fixture reproducibility check runs when Python is available.

## Native macOS

The `macos-clang` preset uses the Apple Clang tools at `/usr/bin/clang` and
`/usr/bin/clang++`, with Ninja and a Debug build. Install Xcode Command Line
Tools and Ninja before configuring.

```sh
cmake --preset macos-clang
cmake --build --preset macos-clang --parallel
ctest --preset macos-clang
```

## Native Windows

`windows-msvc` detects the installed Visual Studio version. `windows-gcc` uses
GCC/MinGW, and `windows-release` enables its optimized benchmark build.
The VS Code configuration obtains compiler flags and include paths from CMake.

## Formatting and analysis

The `format` and `format-check` targets use clang-format. The `tidy` target uses
clang-tidy with a Ninja or Makefiles compilation database.

```sh
cmake --build --preset release --target format-check
cmake --build --preset release --target tidy
```

## Benchmarks and review

Benchmarks run only in Release without sanitizers. Reports include the compiler,
machine, workload, and reproduction command.
Microbenchmarks describe only the operation measured.

Module changes require a design note and differential tests. Storage formats
also require a written format specification. Completion includes sanitizer-clean
tests, green CI, an independent review, and the project's teach-back.
