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

To read the core primitives (bit reversal, Laine–Karras hashing, `uint32` → `float`) next to their
disassembly without cloning anything, open the
[Compiler Explorer playground](https://godbolt.org/z/5f491sGrb): it asserts the first points against
the values this library produces.
