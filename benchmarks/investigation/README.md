# Where Sobol speed matters in simd_mc

## Compare the two changes independently

From the Sobol checkout, run the following command with a full Git history
in each repository. Replace 2 with an available logical CPU.

```bash
python3 benchmarks/investigation/paired.py ../simd_mc 2
```

[paired.py](paired.py) builds the same [pricing driver](pricing.cpp) four
ways. It starts with Sobol `ef62ce0` and simd_mc `34d8644`, substitutes each
working tree separately, then uses both. It checks every product, path
count and seed index, rejects inconsistent repeats and requires identical
12-decimal prices when only Sobol changes. It reports any differences from
changing the pricing engine. The working trees must support indexed pricing.
The older [reproduction script](#reproduce) uses earlier baselines.

The driver also compares `price_rainbow` and `price_rainbow_net` in the
combined build. It reports the first power of two from 512 to 32,768 paths
that meets an absolute RMSE target of 0.05 per 100 notional on 512 seeds.
Each seed counts once, regardless of the number of timing runs. The same
seeds select and evaluate the grid point, so this is an observed comparison
on that grid. It does not certify an error bound on unseen seeds.

| Payoff | Strike ratio | Years | Volatility | Correlation | Reference |
|---|---:|---:|---:|---:|---:|
| Best-of call | 1.00 | 1 | 20% | 0.50 | 15.518527745 |
| Worst-of call | 1.10 | 1 | 20% | 0.50 | 2.533978598 |
| Best-of put | 1.05 | 0.5 | 20% | −0.50 | 1.467825224 |
| Worst-of put | 0.90 | 2 | 25% | 0.90 | 6.917788941 |

Both assets use the volatility in the table, spot and reference levels of
100, zero dividends and a 5% rate. For a standard normal driver z, integrate twice the
discounted single-asset payoff times the normal density and
Φ(±z√((1−ρ)/(1+ρ))). Use + for the maximum and − for the minimum.
Midpoint quadrature with one million bins over the in-the-money portion
of [−10, 10] gives the references above. Conditioning instead on the
absolute difference of the two drivers gave the same nine decimal places.

## Fixed-dimension random access and small nets

With [simd_mc at 34d8644](https://github.com/bsandham/simd_mc/tree/34d8644),
the indexed Rainbow and Phoenix engines use `PathNet` and consume pairs of
raw words. The barrier engine shifts a fixed set of lane words. Neither
uses `sample_owen` in the pricing loop.

Two separate comparisons on an i5-14600KF under WSL, GCC 14.2, AVX2,
`-O3 -march=native -DNDEBUG`, pinned to logical CPU 2:

* **Random access.** In `kernels.cpp`, `OwenSampler` vs `sample_owen` gave
  a median 5.47× speedup (3.53–8.66× across five processes). Each process
  compared medians of 17 trials after two warmups, storing all eight
  dimensions for 65,536 random 32-bit indices. A trial includes building
  one sampler. The lookup tables cost 32 KiB at this width.
* **Pricing.** Compiling `pricing.cpp` twice with `-DENHANCED -ffast-math`
  and OpenMP off, holding simd_mc fixed and changing only the Sobol include
  path from `ef62ce0` to the updated headers, reduced 512-path LMS Rainbow
  from 5.274 µs (5.266–5.498) to 4.790 µs (4.778–4.834). These are medians
  and ranges of five alternating runs, each taking the median over 512
  seeds. Only two dimensions need scramble matrices, even though storage
  rounds up to eight. The 8,192-path LMS Phoenix case uses all eight
  dimensions and showed no clear benefit. All 6,784 prices in each run
  matched at the CSV's 12 decimal places.

The older cross-repository comparison below uses different baselines.
The reproduction script now checks for the experimental array and PCA APIs
separately. On `34d8644` it runs the regular compact pricer and skips PCA.

## Original investigation

The [generator measurements](#generator-throughput) apply to Sobol alone.
The pricing experiments also used a separate local build of simd_mc with
`price_batch_paired`, `price_rainbow_net` and `price_phoenix_net`.
Those opt-in APIs require downstream code changes. Updating the Sobol headers
alone keeps the original pricing stream in simd_mc at 846c935.

## What runs in the pricing loop

In [simd_mc at 846c935](https://github.com/bsandham/simd_mc/blob/846c935/src/simd_mc/rng/sobol.hpp#L13-L80),
the only call to `Generator` builds the first W two-dimensional **unscrambled**
points once. It converts packed floats back to integer words and transposes them.
Each subsequent draw uses a new SplitMix64-derived shift of that same small net.
The normal transform already folds the angle in integer space, uses SIMD
polynomials and skips the second polynomial for single draws.

So the general Owen generator, direction table traversal and packed writes are
absent from steady-state pricing. The current default now builds
a compile-time integer template. The opt-in pricing changes reduce the
number of transforms or paths required.

## End-to-end results

Benchmarked Sobol bdfeb90 and simd_mc 69153b6 against b7c0e06 and
846c935. Core i5-13420H under a hypervisor, AVX2 with GFNI, GCC 14.2,
one worker on logical CPU 2, C++23, -O3 -march=native -DNDEBUG and
-ffast-math for pricing. OpenMP was disabled. Each variant ran four
times, alternating the original and enhanced binaries. Times in µs are
pooled medians per call, including setup. Machine load varied, so small
differences in timing are inconclusive.

### 8,192 paths per call

Old is the original code. Default is the same API in the updated code.
The opt-in column uses shifted path nets for Rainbow and Phoenix, paired
normals for fixed barriers, and sorted Array-RQMC for compact Phoenix.
Speedup compares old to opt-in at the same path count. Error is RMSE for
Rainbow and barriers. For Phoenix the final column is across-seed standard
deviation because no independent reference was available.

| Product | Old µs | Default µs | Opt-in µs | Speedup | Error or SD, old → opt-in |
|---|---:|---:|---:|---:|---:|
| Rainbow | 72.11 | 81.27 | 80.42 | 0.90× | 0.0829321 → 0.0028653 |
| Phoenix | 320.66 | 304.25 | 300.58 | 1.07× | 0.0411330 → 0.0227810 |
| Barrier batch | 1943.45 | 2073.87 | 1660.28 | 1.17× | 0.1594120 → 0.1331719 |
| Compact Phoenix | 272.84 | 275.47 | 680.97 | 0.40× | 0.0376234 → 0.0361963 |

The original APIs were also checked against every recorded baseline price.
All 5,632 prices matched at the recorded precision of 12 decimal places.
Keeping the original API alone did not reliably improve throughput.
At 8,192 paths the default Rainbow took 13% longer, the barrier batch
took 7% longer and compact Phoenix took 1% longer. Use the paired barrier
entry point for the measured fixed-path speedup. The new Rainbow mode
uses 11.5% more time at this path count but reduces RMSE by 28.9×.

### Time to accuracy for the two-asset best-of call

| Paths | Old µs | Whole net µs | Old RMSE | Whole net RMSE |
|---:|---:|---:|---:|---:|
| 512 | 4.90 | 5.35 | 0.3166793 | 0.0360851 |
| 1,024 | 9.31 | 10.28 | 0.2266511 | 0.0213645 |
| 2,048 | 18.28 | 20.21 | 0.1566703 | 0.0108133 |
| 4,096 | 36.18 | 40.33 | 0.1131914 | 0.0058796 |
| 8,192 | 72.11 | 80.42 | 0.0829321 | 0.0028653 |
| 16,384 | 146.02 | 161.29 | 0.0567111 | 0.0015691 |
| 32,768 | 293.15 | 325.31 | 0.0406808 | 0.0008067 |

At an RMSE target of 0.05 the first tested sizes to qualify were 32,768
paths in 293.15 µs and 512 in 5.35 µs, respectively. That is
**54.8× faster on this grid**. The comparison uses observed
errors for this contract. It does not predict the best path count on
another payoff. Eight independent 1,024-path nets in a single call to
the replicate API took 82.83 µs with RMSE 0.0074987.

### Four-date Phoenix variants

| Method | Median µs | Mean price | Across-seed SD |
|---|---:|---:|---:|
| Original Phoenix | 320.66 | 101.4707488 | 0.0411330 |
| Path net | 300.58 | 101.4712480 | 0.0227810 |
| Linear matrix scramble | 301.57 | 101.4756153 | 0.0253864 |
| Brownian bridge | 256.43 | 101.4713119 | 0.0111195 |
| PCA | 261.11 | 101.4736265 | 0.0204702 |

At 8,192 paths the bridge ran 1.25× as fast as the original and gave
3.70× lower across-seed standard deviation. Bias was not measured. PCA and bridge fill the entire
schedule up front. Chronological construction can stop early. Sorting
compact groups did too little to compensate for its runtime, so the
ranked variant remains experimental.

Each fixed Rainbow and chronological Phoenix case used 512 seeds. Barriers,
compact groups, LMS, bridge and PCA used 256. The eight-replicate workload
used 128 outer seeds. Repeats of a seed count once toward error statistics.

## Implementation

### 1. Give fixed paths a persistent index

The [structured engine](https://github.com/bsandham/simd_mc/blob/846c935/src/simd_mc/structured/engine_simd.hpp)
normally reseeds each vector. The whole-net engine assigns a global point index to each
path and two distinct dimensions to each observation. It retains the existing
normal transform and payoffs. The best-of call uses two dimensions and the
four-date Phoenix uses eight. One shift per dimension stays fixed across every
256-path work group in a replicate. Early completion leaves other paths' coordinate assignments intact.

[PathNet](../../src/sobol/path_net.hpp) provides one raw integer SIMD vector
per dimension across W consecutive paths. Each cursor exposes `words(d)`,
`advance_block()` and `seek_block(first_path)`. For an aligned starting path b and lane l,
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

All workers share a global index space. Each replicate uses 2^m paths
starting at zero. The replicate API reports the sample standard deviation
of independent replicate means divided by the square root of their count.
The existing pathwise standard error misses within-net dependence. See the [SciPy Sobol notes](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.Sobol.html)
and [L’Ecuyer et al. on RQMC intervals](https://www.gerad.ca/en/papers/G-2023-67).

### 2. Pair adjacent steps in fixed barrier batches

In [run_chunk](https://github.com/bsandham/simd_mc/blob/846c935/src/simd_mc/api/batch.hpp#L285-L328),
one normal is used per date. One pair shares a shift, logarithm and square root
across two dates for the same lanes. Apply both updates sequentially, testing
barriers at each date. Preserve the eight-step block exit check and discard the
unused output on odd tails.

Do not cache the second output across arbitrary refill or compaction. The lane
might have a new owner, and changed lane selection can depend on the preceding
shocks. In the mixed-age engine keep a fresh draw per issue. For a future
path-indexed compact engine, move path IDs and time indices with survivors and
benchmark the resulting gather costs. The experimental alternative for synchronised
observations is [Array-RQMC](https://doi.org/10.1016/j.matcom.2016.07.010),
which sorts states before assigning a fresh randomised net at each step.
Measure sorting cost against any variance reduction.

## Generator throughput

| Kernel | Dimensions | Old ns/coordinate | Updated ns/coordinate | Speedup |
|---|---:|---:|---:|---:|
| sample_owen | 8 | 11.32090 | 1.75724 | 6.44x |
| shift | 8 | 0.20663 | 0.05967 | 3.46x |
| stream | 8 | 0.27656 | 0.25445 | 1.09x |
| shift | 64 | 0.07356 | 0.03646 | 2.02x |
| stream | 64 | 0.23669 | 0.23233 | 1.02x |
| shift | 256 | 0.28449 | 0.11390 | 2.50x |
| stream | 256 | 0.22485 | 0.22722 | 0.99x |

[Kernel measurements](kernels.cpp) include 65,536 random 32-bit indices
for `sample_owen` with all eight lanes stored. Digital shift writes reusable
64-point buffers. Owen streaming feeds a compiler barrier once per row.
Setup is excluded. Each process measures 17 trials after two warmups.
The streaming results are close to parity, including a small slowdown at
256 dimensions. The larger random-access and digital-shift ratios apply
to the isolated kernels only.

- Random access and skips now iterate only over set Gray bits. Owen
  accumulates the reversed directions directly.
- The shifted generator starts with the shift embedded in the float
  mantissa, pre-shifts directions and emits four points per state update.
- Streaming specialises common four-point alignments, including the 4k+1
  groups after point zero. Callback tests check resumption after throws.
- AVX-512BW with GFNI now uses the affine operation and a byte shuffle.
  Only compilation and assembly were checked for that ISA.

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

With the original simd_mc checkout the script compares generator throughput
and original pricing APIs. The additional pricing experiments run only
when the downstream checkout contains the opt-in APIs. The script
uses Git history to extract the original headers (Sobol `b7c0e06` and
simd_mc `846c935`) into a temporary directory. It also builds against the
current working trees. It needs Bash, Git, tar, Python 3, GCC 14 and Linux
taskset. The second argument selects the CPU. Raw CSVs stay in the printed
scratch directory.

```bash
benchmarks/investigation/run.sh /path/to/simd_mc 2
```

[pricing.cpp](pricing.cpp) specifies market and contract inputs. The [summary](summarise.py) uses two independent double-precision references.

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
