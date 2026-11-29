# How the generator works

This page is the mental model you need to read `sobol.hpp`. It is not a derivation of the Sobol
construction — for that, see Joe & Kuo (2003), *Remark on Algorithm 659*, and the original
Sobol' (1967) paper.

## Direction numbers

For each dimension `d` and each bit position `j`, the Joe–Kuo file defines a 32-bit *direction
number* `V[d][j]`. The point with index `n` in dimension `d` is

```
x[n][d] = XOR over all set bits j of (n ^ (n >> 1)) of V[d][j]
```

where `n ^ (n >> 1)` is the Gray code of `n`. Two consequences shape the whole design:

* The `n`-th point is a XOR of direction numbers — no floating point, no accumulation of error,
  and the same result on every machine.
* Consecutive Gray codes differ in exactly one bit, so advancing from point `n` to `n + 1` is a
  single XOR. `Generator` keeps the running XOR in `state_` and flips bit
  `countr_zero(~(index_ - 1))` of the Gray code each step.

`DIRECTIONS[dim][bit]` is the natural layout for random access (`skip_to`, `scalar_sample`).
`DIRECTIONS_T[bit][dim]` is the same data transposed, so the direction word for a SIMD chunk of
dimensions is contiguous and can be loaded with `copy_from(..., element_aligned)`.

## Dimensions are batched, points are not

`std::experimental::simd` lanes hold *dimensions*, not points: with `W = native_simd<uint32_t>::size()`
one vector holds `W` different dimensions of the same point, and `n_chunks_` such vectors cover
`num_dims` dimensions. That is why:

* `padded_dims()` is `n_chunks() * W` and can exceed `num_dims()` — the tail lanes multiply by
  zero direction numbers and stay `0`.
* the output stride of a point is `padded_dims()` floats.
* point values for dimensions `< num_dims()` are identical on every build, whatever `W` is. The
  test suite pins this with golden FNV-1a hashes over the first 32 dimensions
  (`--filter=reproducibility`), which is also what lets the hashes be checked in as constants.

## Scrambling

`Generator<Mode>` scrambles the raw integer point before conversion:

| Mode | What it does | Cost |
|---|---|---|
| `None` | nothing; the raw Sobol sequence | 1 op |
| `DigitalShift` | XORs each chunk with a per-chunk mask derived from the seed | 1 XOR |
| `Owen` | applies an Owen scramble in base 2 through the Laine–Karras hash | ~10 ops + 2 bit reversals |

Owen scrambling is what makes the sequence safe for *replicated* Monte Carlo: with `Scramble::None`
two runs of the same integrand see identical points, so variance estimates across runs collapse.
`Owen` randomises the sequence while keeping its low-discrepancy structure, which is why it is the
default.

Per-chunk seeds come from `derive_seeds(base_seed, dim_indices)`, a cheap integer mix of the base
seed with the dimension indices, so different dimensions and different seeds give unrelated
hashes without storing 1000 seeds. Because the hash operates on the *bit-reversed* value, the
scramble is applied at the correct (nested) level of the base-2 tree.

## Batched scrambling

Owen scrambling is a hash per word, so it dominates the cost. `generate()` and
`generate_stream()` roll the state forward `UNROLL_K = 4` points at a time
(`generate_owen_K_points_to`), snapshotting the state after each XOR and then scrambling the four
snapshots — four independent hash chains per chunk, which gives the out-of-order engine enough
room to overlap them. `generate_stream()` stages those four points in a reusable buffer
(`stream_staging_`) and hands you a pointer per point, so no output allocation is needed.

## Resolution

`uint_to_float01` builds `1.0f + mantissa` from the top 23 bits of the scrambled word and
subtracts `1.0f`, so points live in `[0, 1)` with `2^-23` spacing. 2³² points are generated, but
consecutive points closer than `2^-23` in one dimension are indistinguishable as `float`. If you
need more, convert from the integer path (`sample_raw`) instead of the `float` one.

## Table size

The two 32 × 1008 direction tables are ~258 KB of `constexpr` data. They live in the header, so
each translation unit that includes `sobol.hpp` gets its own copy unless the linker merges the
sections; include it from a single TU, or keep on using the compiled tests/benchmarks pattern.
