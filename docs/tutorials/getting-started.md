# Getting started

## Requirements

| | |
|---|---|
| Compiler | GCC 14+ or Clang 18+ (`<experimental/simd>` is part of libstdc++) |
| Language level | C++23 |
| Build systems | CMake ≥ 3.25, Bazel ≥ 7 (bzlmod) |
| CPU | x86-64, AArch64 or anything else with a working `std::experimental::simd` |

`-march=native` is added by default for x86-64 test/benchmark builds; turn it off with
`-DSIMD_MC_NATIVE_ARCH=OFF` for portable binaries.

## Build and run the tests

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Or with Bazel:

```bash
bazel test //...
```

The test binary can also be run directly, and supports `--filter=<category>`:

```bash
./build/test_sobol                      # everything
./build/test_sobol --filter=reproducibility
```

## Use it from your project

### `FetchContent`

```cmake
include(FetchContent)
FetchContent_Declare(sobol
    GIT_REPOSITORY https://github.com/bsandham/sobol.git
    GIT_TAG        main)
FetchContent_MakeAvailable(sobol)

target_link_libraries(app PRIVATE simd_mc_sobol::simd_mc_sobol)
```

### Installed package

```bash
cmake -S . -B build -DCMAKE_INSTALL_PREFIX=/usr/local
cmake --build build --target install
```

```cmake
find_package(simd_mc_sobol 0.1 REQUIRED)
target_link_libraries(app PRIVATE simd_mc_sobol::simd_mc_sobol)
```

### Bazel

```python
bazel_dep(name = "simd_mc_sobol", version = "0.1.0")
# or, without a registry, use a local_path_override / git_override to this repo
```

```python
cc_binary(
    name = "app",
    srcs = ["app.cpp"],
    deps = ["@simd_mc_sobol//:simd_mc_sobol"],
)
```

## First points

```cpp
#include <sobol/sobol.hpp>
#include <cstdio>
#include <vector>

int main() {
    constexpr std::uint32_t D = 8;              // dimensions
    constexpr std::uint32_t N = 1024;           // points

    sobol::Generator<> gen(D, 0xC0FFEE);        // Owen-scrambled, seeded
    std::vector<float> pts(std::size_t(gen.padded_dims()) * N);
    gen.generate(N, pts.data());

    const std::size_t stride = gen.padded_dims();
    for (std::uint32_t i = 0; i < 2; ++i) {
        std::printf("point %u:", i);
        for (std::uint32_t d = 0; d < D; ++d)
            std::printf(" %.6f", pts[std::size_t(i) * stride + d]);
        std::printf("\n");
    }
}
```

Two things to keep in mind:

* **A point is `padded_dims()` floats, not `num_dims()`.** Dimensions are batched into SIMD
  chunks, so the row is rounded up to a whole chunk. Trailing lanes are padding — always
  `0` (or the scrambled image of `0`) — and should be ignored.
* **`generate()` writes points back to back** with stride `padded_dims()`, so point `i`
  starts at `pts.data() + i * gen.padded_dims()`.

## Migrating an existing integrator

`Generator::next(float* out)` advances one point and writes `padded_dims()` floats; `reset()`
and `skip_to(uint32_t)` reproduce or jump to a point index, so a worker can regenerate any
slice of the sequence without replaying it:

```cpp
sobol::Generator<> gen(D, seed);
gen.skip_to(first_index);      // O(log2(index)) direction-number XORs
```

For single points outside a `Generator`, use the free functions
`sobol::sample_owen(n, dim_start, seed)`, `sobol::sample_raw(n, dim_start)` (both return a
SIMD vector of `W` dimensions) or `sobol::scalar_sample(n, dim)`.
