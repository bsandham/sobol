# simd_mc_sobol

[![CI](https://github.com/bsandham/sobol/actions/workflows/ci.yml/badge.svg)](https://github.com/bsandham/sobol/actions/workflows/ci.yml)
[![Docs](https://github.com/bsandham/sobol/actions/workflows/docs.yml/badge.svg)](https://bsandham.github.io/sobol/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

Header-only Sobol sequence generator for quasi-Monte Carlo, written in C++23 with
`std::experimental::simd`. Up to **1000 dimensions** (Joe–Kuo 6.21201) and 2³² points,
with optional Owen scrambling, digital shift or linear matrix scrambling plus shift.

```cpp
#include <sobol/sobol.hpp>
#include <vector>

int main() {
    constexpr std::uint32_t n = 1024;
    sobol::Generator<> gen(2, 0xC0FFEE);
    std::vector<float> points(std::size_t(n) * gen.num_dims());
    gen.generate_packed(n, points.data());
}
```

`generate_packed()` writes one row of `num_dims()` coordinates per point. `generate()` writes
rows of `padded_dims()` floats, rounding up to a whole SIMD chunk. Ignore any trailing lanes.
Both layouts advance the same sequence, and requested coordinates are independent of SIMD width.

## Interactive benchmarks

Open a Quick Bench chart in Compiler Explorer and edit the code to rerun it.

| Benchmark | What to try |
|---|---|
| [Direct vs prepared Owen sampling](https://godbolt.org/z/cTKx3WMPe) | Change the number of random indices. The example checks identical coordinates and excludes sampler construction. |
| [Scalar vs SIMD](https://godbolt.org/z/sGcW1ve44) | Compare the same block of dimensions at 1,024 random indices. |
| [Padded vs packed output](https://godbolt.org/z/84681WW4e) | Compare 7, 8 and 9 dimensions across an AVX2 vector boundary. |
| [Digital shift, LMS and Owen](https://godbolt.org/z/P9ec58Pn1) | Change the dimension count to compare generation costs after setup. |

Compare CPU times within one run. Scrambling cost alone says little about integration
error. The links pin the headers. CI runs the [examples](benchmarks/quickbench)
against the current checkout.

## Random access with a fixed seed and dimensions

For many unrelated indices in the same block of `sobol::W` dimensions, build
one sampler and reuse it across calls or workers.

```cpp
#include <sobol/owen_sampler.hpp>

const sobol::OwenSampler sample(0, 42); // first dimension, seed
const auto point = sample(123456u);     // identical to sample_owen(123456u, 0, 42)
```

The entire block must fit within the 1000 dimensions. Each sampler holds
1024 SIMD vectors of lookup data (32 KiB with AVX2). Use `sample_owen` for
occasional lookups and `Generator` for consecutive points.

## SIMD across Monte Carlo paths

For a simulation that advances multiple paths together, use a shared `PathNet`
and one cursor per worker. Each word vector covers a single dimension across
consecutive paths. The cursor borrows the net, which must outlive it.

```cpp
#include <sobol/path_net.hpp>

void example() {
    const sobol::PathNet net(252, 42, sobol::Scramble::LinearMatrixShift);
    sobol::PathNet::Cursor paths(net, 0);
    for (unsigned block = 0; block < 8192 / sobol::W; ++block) {
        for (unsigned date = 0; date < net.num_dims(); ++date) {
            const auto u = sobol::uint_to_float01(paths.words(date)) + sobol::FloatV(0x1p-24f);
            // Advance W paths with open-interval uniforms u.
        }
        paths.advance_block();
    }
}
```

Use `seek_block(first)` for a global path index divisible by `sobol::W`.
The default is a digital shift. To transfer indexed draws to a GPU or another
random-access consumer, call `net.packed_basis()` once per net. The
[packed coordinate layout](docs/explanation/design.md#exporting-path-coordinates)
preserves the cursor's 32-bit words across SIMD widths.

## Build and test

```bash
cmake --preset linux-gcc14-release
cmake --build --preset linux-gcc14-release
ctest --preset linux-gcc14-release
```

Bazel works too: `bazel test //...`

Requires GCC 14+ or Clang 18+ with libstdc++ (`<experimental/simd>`) and CMake 3.25+ for CMake
builds. The [tutorial](docs/tutorials/getting-started.md) also shows how
to configure CMake without a preset.

## Install and consume

Download the header archive from [GitHub Releases](https://github.com/bsandham/sobol/releases)
and extract it to an installation prefix. To install from a source checkout:

```bash
cmake -S . -B build
cmake --install build --prefix /path/to/prefix
```

Set `CMAKE_PREFIX_PATH` to that prefix and link the exported target:

```cmake
find_package(simd_mc_sobol CONFIG REQUIRED)
target_link_libraries(your_target PRIVATE simd_mc_sobol::simd_mc_sobol)
```

`scripts/package.sh build dist` uses CPack and GNU tar to create the release archive and
its SHA-256 checksum. CI extracts the archive and builds a standalone consumer.
Pushing a `v<version>` tag matching the CMake project version publishes the
tested archive after the CMake and Bazel jobs pass.

## Documentation

| | |
|---|---|
| Tutorial | [Getting started](https://bsandham.github.io/sobol/tutorials/getting-started/) |
| API reference | [bsandham.github.io/sobol/api](https://bsandham.github.io/sobol/api/) (Mr.Docs on the real AST) |
| How the generator works | [Design notes](https://bsandham.github.io/sobol/explanation/design/) |
| [Compiler Explorer](https://godbolt.org/z/zE8daTxo5) | the plain step in 12 instructions (AVX2) / 8 (AVX-512), and the [Owen hash kernel](https://godbolt.org/z/hb44Gh15s) in 11 — one function per page, no calls, with the compiler's own report |

Docs are built from [`docs/`](docs/) with [ProperDocs](https://properdocs.org/) + Material and
deployed to GitHub Pages by [`docs.yml`](.github/workflows/docs.yml).
`scripts/build-docs.sh` reproduces the site locally.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and [Run the benchmarks](docs/how-to/run-benchmarks.md).

## License

[Apache 2.0](LICENSE), with attribution in [NOTICE](NOTICE). Direction numbers: Joe & Kuo, BSD 3-clause (see `src/sobol/direction_numbers.hpp`).
