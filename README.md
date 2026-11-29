# simd_mc_sobol

[![CI](https://github.com/bsandham/sobol/actions/workflows/ci.yml/badge.svg)](https://github.com/bsandham/sobol/actions/workflows/ci.yml)
[![Docs](https://github.com/bsandham/sobol/actions/workflows/docs.yml/badge.svg)](https://bsandham.github.io/sobol/)
[![License: BSL-1.0](https://img.shields.io/badge/license-BSL--1.0-blue.svg)](LICENSE)

Header-only Sobol sequence generator for quasi-Monte Carlo, written in C++23 with
`std::experimental::simd`. Up to **1000 dimensions** (Joe–Kuo 6.21201) and 2³² points,
with optional Owen scrambling or digital shift.

```cpp
#include <sobol/sobol.hpp>

sobol::Generator<> gen(64, 0xC0FFEE);           // 64 dims, Owen-scrambled, seeded
std::vector<float> pts(gen.padded_dims() * N);  // each point occupies padded_dims() floats
gen.generate(N, pts.data());
```

`padded_dims()` is `num_dims()` rounded up to a whole SIMD chunk; those trailing lanes are
always `0`/scrambled-zero and can be ignored. Point values for dimensions below `num_dims()`
are identical on every build, regardless of SIMD width.

## Build and test

```bash
cmake --preset linux-gcc14-release      # or: cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build --preset linux-gcc14-release
ctest --preset linux-gcc14-release
```

Bazel works too: `bazel test //...`

Requires GCC 14 or Clang 18 (C++23 + `<experimental/simd>`), CMake ≥ 3.25.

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

See [CONTRIBUTING.md](CONTRIBUTING.md). Tests: `./build/test_sobol --filter=reproducibility`.
Benchmarks: `./build/bench_sobol`.

## License

[BSL-1.0](LICENSE). Direction numbers: Joe & Kuo, BSD 3-clause (see `src/sobol/direction_numbers.hpp`).
