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

Before profiling anything, it is worth confirming that the scramble really is vector code. The
[Compiler Explorer playground](https://godbolt.org/z/WT5x57465) isolates the per-point work
(`state ^= dir`, Owen scramble, `uint32` → `float`) in one `next_chunk` function and compiles it
for three ISAs:

| `-march` | `W` | Instructions in `next_chunk` | Calls |
|---|---|---|---|
| `x86-64` (SSE2) | 4 | 136 | 0 |
| `haswell` (AVX2) | 8 | 91 | 0 |
| `znver4` (AVX-512) | 16 | 69 | 0 |

No scalar fallback and no calls at any width, and the AVX-512 build collapses the bit reversal
into `vpternlogd`. That is the shape to look for in your own profile: if the scramble shows up as
a call, it did not inline.
