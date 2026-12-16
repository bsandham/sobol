# Run the benchmarks

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target bench_sobol
./build/bench_sobol          # with Bazel: bazel run -c opt //:bench_sobol
```

The benchmark is self-contained (no Google Benchmark dependency). It prints the SIMD width of
the build and the ISA detected at compile time, then reports the **median** of repeated runs
with the population standard deviation. Throughput in Msamples/s counts requested coordinates.

| Section | What it answers |
|---|---|
| `throughput by scramble mode` | point-at-a-time cost of `None`, `DigitalShift` and `Owen`, with `std::mt19937` as a scalar baseline at 252 dimensions |
| `Owen throughput vs dim count` | throughput of `next()` from 8 to 1000 dimensions |
| `buffered Owen throughput by output layout` | throughput of padded `generate()` and `generate_packed()` from 1 to 120 dimensions, including SIMD boundaries |
| `random-access free function` | cost of `sample_owen` when you only need `W` dimensions of one point |

* On x86-64, `-DSIMD_MC_NATIVE_ARCH=ON` is the default. Record the compiler, architecture
  flags and `ISA:` line when comparing results. Builds that both print `AVX2` can use different
  reversal instructions depending on whether GFNI was enabled.
* Padded output can write more floats than the throughput numerator counts. Packed output
  writes exactly the requested coordinates.
* The benchmark measures uniform generation into memory. Pricing also includes the normal
  transform and payoff evaluation.

## Quick Bench

Run the [interactive comparisons](https://github.com/bsandham/sobol#interactive-benchmarks)
in Compiler Explorer. The links pin the headers by commit. To run the same example
against your checkout, install Google Benchmark (`libbenchmark-dev` on Ubuntu)
and use the following command on an AVX2/FMA host.

```bash
g++ -std=c++23 -O3 -mavx2 -mfma -Isrc benchmarks/quickbench/owen.cpp \
    -lbenchmark -pthread -o /tmp/owen
/tmp/owen
```

Replace `owen.cpp` with `lanes.cpp`, `layout.cpp` or `scramble.cpp` for the other comparisons.

## Compiler Explorer

These Compiler Explorer examples isolate either the plain Sobol step or the Laine–Karras hash.
The instruction counts refer to the linked snippets.

| Page | Toolchain | Assembly shown | Vectorizer output |
|---|---|---|---|
| [AVX2](https://godbolt.org/z/zE8daTxo5) | GCC 14.2, `-march=haswell`, `-fopt-info-vec-optimized` | 12 instructions, 8 dimensions | `loop vectorized using 32 byte vectors` |
| [AVX-512](https://godbolt.org/z/d331GK19j) | Clang 18.1, `-march=znver4`, `-Rpass=loop-vectorize` | 8 instructions, 16 dimensions | `vectorized loop (vectorization width: 16)` |
| [Owen hash kernel](https://godbolt.org/z/hb44Gh15s) | Clang 18.1, `-march=znver4` (explicit SIMD) | 11 instructions, 16 dimensions | nothing to vectorize: `vpmulld`/`vpxord` already word-wide |

To inspect the current generator's bulk loops, compile the benchmark to assembly. Use the same
architecture flags as in your timing run.

```bash
g++-14 -std=c++23 -O3 -march=native -DNDEBUG -Isrc -S benchmarks/bench_sobol.cpp -o /tmp/bench_sobol.s
```
