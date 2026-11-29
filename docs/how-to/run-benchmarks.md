# Run the benchmarks

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target bench_sobol
./build/bench_sobol          # with Bazel: bazel run -c opt //:bench_sobol
```

The benchmark is self-contained (no Google Benchmark dependency). It prints the SIMD width of
the build and the ISA detected at compile time, then reports the **median** of repeated runs
with the population standard deviation, in Msamples/s.

Three sections:

| Section | What it answers |
|---|---|
| `throughput by scramble mode` | cost of `None` / `DigitalShift` / `Owen`, with `std::mt19937` as a scalar baseline, at `D = 252` |
| `Owen throughput vs dim count` | how throughput scales from 8 to 1000 dimensions (more chunks = more vector state) |
| `random-access free function` | cost of `sample_owen` when you only need `W` dimensions of one point |

Notes on reading the numbers:

* Build with `-DSIMD_MC_NATIVE_ARCH=ON` (default on x86-64) or the numbers describe a generic
  baseline build, not your CPU. The `ISA:` line tells you which path you measured.
* `Owen` is the slowest mode by design — it hashes every word. `None` is the upper bound of what
  the direction-number machinery can do.
* Points are 23-bit; the benchmark measures generation, not the floating-point work of your
  integrand.

## Compiler Explorer

Before profiling anything, confirm the compiler emitted vector code. Two Compiler Explorer pages
hold the per-dimension work of a step — XOR the direction-number word, shift the top 23 bits into a
mantissa, subtract 1 — as a plain loop, one function per page and no `main`, so the assembly pane
shows nothing else:

| Page | Toolchain | Assembly shown | Vectorizer output |
|---|---|---|---|
| [AVX2](https://godbolt.org/z/zE8daTxo5) | GCC 14.2, `-march=haswell`, `-fopt-info-vec-optimized` | 12 instructions, 8 dimensions | `loop vectorized using 32 byte vectors` |
| [AVX-512](https://godbolt.org/z/d331GK19j) | Clang 18.1, `-march=znver4`, `-Rpass=loop-vectorize` | 8 instructions, 16 dimensions | `vectorized loop (vectorization width: 16)` |
| [Owen hash kernel](https://godbolt.org/z/hb44Gh15s) | Clang 18.1, `-march=znver4` (explicit SIMD) | 11 instructions, 16 dimensions | nothing to vectorize: `vpmulld`/`vpxord` already word-wide |

That is 1.5 instructions per dimension at AVX2 and 0.5 at AVX-512, with no call and no scalar
fallback. The third page is the part the default `Scramble::Owen` mode adds on top: one
`lk_hash` per dimension — four `vpmulld`, three `vpxord`, `vpaddd`, `vpsrld`, `vpord` for 16
dimensions, i.e. ~0.7 instructions per dimension. `Scramble::Owen` adds the scramble kernel on top: 39 instructions per chunk of `W`
dimensions at AVX2, 21 at AVX-512 — still straight-line and call-free, which is why switching
scramble mode changes throughput but not the shape of the loop.

To reproduce locally, including the full optimisation record:

```bash
g++-14 -std=c++23 -O3 -march=native -fopt-info-vec-all -fsave-optimization-record -c step.cpp
clang++-18 -std=c++23 -O2 -march=native -Rpass=loop-vectorize -Rpass-analysis=loop-vectorize -c step.cpp
```

where `step.cpp` is the file behind either page.
