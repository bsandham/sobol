# Where Sobol speed matters in simd_mc

**Start with fixed path blocks.** For structured products, give the entire run one
randomised Sobol net per replicate. For fixed barrier batches, use both outputs of
Box–Muller. Keep the existing fresh-shift engine for mixed-age paths that change
lanes. The two experiments below change seeded results and should be opt-in.

## What runs in the pricing loop

In [simd_mc at 846c935](https://github.com/bsandham/simd_mc/blob/846c935/src/simd_mc/rng/sobol.hpp#L13-L80),
the only call to `Generator` builds the first W two-dimensional **unscrambled**
points once. It converts packed floats back to integer words and transposes them.
Each subsequent draw uses a new SplitMix64-derived shift of that same small net.
The normal transform already folds the angle in integer space, uses SIMD
polynomials and skips the second polynomial for single draws.

So the general Owen generator, direction table traversal and packed writes are
absent from steady-state pricing. A constexpr integer template would tidy initialisation.
The performance opportunity is in how many transforms and paths are required.

## End-to-end results

One worker, AVX2, W = 8, Core i5-13420H under a hypervisor, GCC 14.2,
`-O3 -march=native -DNDEBUG -ffast-math`, without OpenMP. Four alternating
runs on logical CPU 2. Each cell shows baseline → experiment. Times are pooled
medians per pricing call including setup. Prices use 512 distinct seeds for
structured products and 256 for barriers. Repeating a seed for timing counts
once for error. Small time differences are within observed machine variability.

| Product | Paths | Time (µs) | Root mean squared error | Across-seed standard deviation |
|---|---:|---:|---:|---:|
| Best-of call | 1,024 | 11.27 → 14.23 | 0.22665 → 0.02136 | 0.22662 → 0.02139 |
| Best-of call | 8,192 | 92.19 → 96.66 | 0.08293 → 0.00287 | 0.08295 → 0.00286 |
| Best-of call | 32,768 | 350.56 → 357.70 | 0.04068 → 0.00081 | 0.04060 → 0.00081 |
| Phoenix | 1,024 | 51.47 → 48.46 | — | 0.11184 → 0.08432 |
| Phoenix | 8,192 | 427.69 → 426.61 | — | 0.04113 → 0.02278 |
| Phoenix | 32,768 | 1,662.62 → 1,621.64 | — | 0.02002 → 0.01010 |
| Down-and-out batch | 8,192 | 2,866.13 → 1,672.02 | 0.15941 → 0.13317 | 0.15951 → 0.13304 |

The clearest speed comparison is the best-of call. At an RMSE target of 0.05,
the experiment met it with 1,024 paths in 14.23 µs. The first baseline size
tested that met it was 32,768 in 350.56 µs. That is a **24.6× speedup on this
grid**. Intermediate path counts could change the ratio. At equal path count
the main gain was accuracy. Phoenix shows a smaller reduction in variability.
It has no independent price reference here, so the table makes no claim about bias.

### 1. Give fixed paths a persistent index

The [structured engine](https://github.com/bsandham/simd_mc/blob/846c935/src/simd_mc/structured/engine_simd.hpp)
normally reseeds each vector. The experiment assigns a global point index to each
path and two distinct dimensions to each observation. It retains the existing
normal transform and payoffs. The best-of call uses two dimensions and the
four-date Phoenix uses eight. One shift per dimension stays fixed across every
256-path work group in a replicate. A path that finishes early consumes no more
coordinates and leaves other paths' assignments intact.

Add a **raw integer SIMD interface with lanes across paths** to Sobol, with one vector
holding one dimension across W consecutive paths. For example, a block cursor
could expose `words(d)`, `advance_block()` and `seek_block(first_path)`.
Keep the existing point-row API. For an aligned starting path b and lane l,
Gray-code linearity gives the following identities, with V indexed from zero.

```text
word(b + l, d) = word(b, d) XOR word(l, d)                 for 0 <= l < W
word(b + W, d) = word(b, d) XOR V[d][log2(W) - 1] XOR V[d][ctz(b + W)]
```

W must be a power of two and the second formula assumes no index wrap.
Precompute the lane offsets once, seek only at group boundaries, and broadcast
the shifted base word for each dimension. The consumer converts to open-interval
midpoints and transforms in registers. No path matrix or runtime transpose is
needed. At W = 8, 252 dimensions require 7.875 KiB of offsets. Tile larger
dimension sets if they displace model state from cache.

Use the same point indices across workers. For production, separate the
replicate seed from path and date, support 2^m paths per replicate starting at
zero, and report the sample standard deviation of independent replicate means
divided by the square root of the replicate count. The existing pathwise
standard error misses within-net dependence. See the [SciPy Sobol notes](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.Sobol.html)
and [L’Ecuyer et al. on RQMC intervals](https://www.gerad.ca/en/papers/G-2023-67).

### 2. Pair adjacent steps in fixed barrier batches

In [run_chunk](https://github.com/bsandham/simd_mc/blob/846c935/src/simd_mc/api/batch.hpp#L285-L328),
one normal is used per date. One pair shares a shift, logarithm and square root
across two dates for the same lanes. Apply both updates sequentially, testing
barriers at each date. Preserve the eight-step block exit check and discard the
unused output on odd tails. At 252 dates the measured speedup was **1.71×**
(1.53–1.92× across run medians). This includes loop unrolling.

Do not cache the second output across arbitrary refill or compaction. The lane
might have a new owner, and changed lane selection can depend on the preceding
shocks. In the mixed-age engine keep a fresh draw per issue. For a future
path-indexed compact engine, move path IDs and time indices with survivors and
benchmark the resulting gather costs. A separate alternative for synchronised
observations is [Array-RQMC](https://doi.org/10.1016/j.matcom.2016.07.010),
which sorts states before assigning a fresh randomised net at each step.
Measure sorting cost against any variance reduction.

## Sequence-preserving work in this repository

[Kernel experiments](kernels.cpp) compared all output lanes against the current
header. The ranges are ratios of median times in four GCC runs, 17 trials per
variant per run. Setup is excluded. Clang 18 also passed the comparisons.

| Kernel | Workload | Speedup |
|---|---|---:|
| `sample_owen` | 65,536 random 32-bit indices, dimensions 0–7, fixed seed | 4.90–6.86× |
| `Generator<DigitalShift>::generate` | 64-point reusable buffer, D = 8 | 2.87–3.28× |
| Same | D = 64 | 2.16–2.20× |
| Same | D = 256 | 1.93–2.22× |

1. **Random access.** [gray_accumulate](../../src/sobol/sobol.hpp#L670)
   branches on every Gray bit. Use `countr_zero(g)` then `g &= g - 1`
   to visit set bits only. For Owen, accumulate the existing reversed directions
   directly, reuse seeds across calls and reverse once after hashing. Extend the
   set-bit loop to `scalar_sample` and `skip_to` after measuring those separately.
   Sequential generation should keep the incremental recurrence.
2. **Digital shift.** [generate_to_buffer](../../src/sobol/sobol.hpp#L389)
   still calls `write_next` per point. Start the state at
   `0x3f800000 | (shift >> 9)`, prepare direction words shifted right by nine,
   and generate four points per update using the existing Owen block algebra.
   XOR then changes only the float mantissa. Reinterpret and subtract one.
   This representation applies to the 23-bit float API. Preserve full words for
   integer consumers. Measure table setup separately for short runs.
3. **Owen streaming, unmeasured.** The [stream block](../../src/sobol/sobol.hpp#L498)
   makes four direction lookups. Try the aligned buffered kernel with a small
   prologue, preserving callback order, observable index and exception behaviour.
   On AVX-512 the current reversal helper falls back to portable shifts at W = 16.
   Test a 512-bit GFNI and byte-shuffle implementation on supporting hardware.
   The AVX2 version already uses GFNI where available.

The kernel ratios are specific to random lookup and warm buffers. They do not
predict pricing speed. Before promotion, cover arbitrary offsets, split calls,
packed tails, reset, backwards seeks, wrap, multiple SIMD widths and golden hashes.

## Research directions worth testing

- **Amortise scrambling.** Compare digital shift, left linear matrix scrambling
  plus shift, and the existing [hash-based Owen approach](https://jcgt.org/published/0009/04/01/paper.pdf).
  Multiply direction columns by a random unit lower-triangular binary matrix
  per dimension once per replicate. Subsequent points use the cheap XOR loop.
  [L’Ecuyer, Cherkanihassani and Derkaoui (2024)](https://informs-sim.org/wsc24papers/inv204.pdf)
  explore the further step of optimising reusable matrices offline and describe
  difficulties. Include preprocessing in short-run comparisons.
- **Choose dimensions by payoff.** [Scoleri, Bianchetti and Kucherenko (2026)](https://arxiv.org/abs/2602.14354)
  find payoff-dependent benefits from Brownian bridge and PCA constructions.
  Compare chronological shocks with terminal-first Brownian path construction
  for long fixed paths. This changes the order of path construction and is
  separate from a bridge correction for missed barrier crossings. Count lost
  early exits and memory traffic. The rainbow result cannot predict 252-step performance.
- **Consider coarse scrambling later.** [Suzuki (2025)](https://arxiv.org/abs/2510.02111)
  permutes groups of digits and analyses variance for smooth integrands.
  Test on smooth controls before discontinuous knock-outs. The analysis provides
  no CPU speed guarantee for this workload.

## Reproduce

From this repository at `b7c0e06` plus this directory, use a local
`simd_mc` checkout at `846c935`. The script needs Bash, GNU patch, GCC 14,
Python 3 and taskset on Linux with eight native float lanes. The second
argument selects a CPU. It patches only a temporary copy and prints the raw
CSV directory. The patch is limited to these benchmarks.

```bash
benchmarks/investigation/run.sh /path/to/simd_mc 2
```

[pricing.cpp](pricing.cpp) specifies market and contract inputs. The path check
compares all eight integer dimensions of 32,768 paths to direct Sobol access.
The digital shift check covers 512 consecutive tiles per dimension count.
The [summary](summarise.py) uses two independent double-precision references.

- Best-of call, 15.518527745. By symmetry, integrate twice the discounted
  single-asset payoff times the standard normal density and the conditional
  probability that the other asset finishes lower, Φ(z/√3). Midpoint quadrature
  over [−0.15, 10] with 100,000 and 1,000,000 bins agreed within 4e−9.
- Down-and-out, approximately 10.370626. The timed batch includes levels 80
  and 90. Statistics use the level-80 call. Propagate its terminal payoff
  backwards with 252 Gaussian log-return transitions, zero below the barrier.
  Use midpoint grids from log(0.8) to 2 in log spot relative to initial spot,
  step log(1.25)/m and a nine-standard-deviation transition cutoff. Discount
  once. Results at m = 512 and 1,024 were 10.370630 and 10.370627.

Validate across strikes, barrier proximity, odd step counts, short tails, seeds,
thread counts and target CPUs before adopting either new stream. For a release
decision measure time to a fixed error including replicate overhead.
