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
* Consecutive Gray codes differ in exactly one bit. To advance from point `n - 1` to point `n`
  for `n > 0`, `Generator` XORs direction word `countr_zero(n)` into its running state.

`DIRECTIONS[dim][bit]` serves the single-dimension `scalar_sample()` function.
`DIRECTIONS_T[bit][dim]` stores one direction word for each dimension contiguously, so random
access across several dimensions and generator updates can load them together. Owen generator
updates, including `skip_to()`, use the bit-reversed version of the transposed table.

## Point layout and batching

Padded generation uses `W = native_simd<uint32_t>::size()` lanes per chunk. Each lane holds one
dimension of the point. Packed Owen generation can also fill a vector with coordinates from
several points.

* `padded_dims()` is `n_chunks() * W` and can exceed `num_dims()`. The trailing lanes are padding.
* `generate()` uses a stride of `padded_dims()` floats. `generate_packed()` uses `num_dims()`.
* Point values for dimensions below `num_dims()` are independent of the layout and SIMD width.
  The reproducibility tests pin values with golden FNV-1a hashes over the first 32 dimensions.

## Scrambling

`Generator<Mode>` scrambles the raw integer point before conversion:

| Mode | What the generator does | Work before float conversion |
|---|---|---|
| `None` | Uses the raw Sobol sequence | State XOR |
| `DigitalShift` | Applies a fixed seed-derived mask per dimension | State XOR and mask XOR |
| `Owen` | Applies a base-2 scramble through the Laine–Karras hash | State update, hash and one bit reversal |

Owen scrambling is what makes the sequence safe for *replicated* Monte Carlo: with `Scramble::None`
two runs of the same integrand see identical points, so variance estimates across runs collapse.
`Owen` randomises the sequence while keeping its low-discrepancy structure, which is why it is the
default.

Per-chunk seeds come from `derive_seeds(base_seed, dim_indices)`, a cheap integer mix of the base
seed with the dimension indices, so different dimensions and different seeds give unrelated
hashes without storing 1000 seeds. Because the hash operates on the *bit-reversed* value, the
scramble is applied at the correct (nested) level of the base-2 tree.

## Batched scrambling

The Owen generator keeps its direction words and state in bit-reversed order. Reversing bits
commutes with XOR, so the state goes straight into the hash. The result is reversed before float
conversion. AVX2 uses byte shuffles for the final reversal and uses GFNI when enabled at compile
time. The standalone `sample_owen()` starts from an unreversed word and reverses it before hashing.

Buffered generation normally processes four aligned point indices at a time. Within each
group, the three points after the first differ from it by the fixed direction-word XORs
`V0`, `V0 ^ V1` and `V1`. With AVX2, padded calls use 16-point blocks when the start index is
a multiple of 16, the request contains at least 64 points and each point needs at most two SIMD
chunks. The packed 1D path derives eight consecutive states directly
from their Gray codes. The packed 2D path broadcasts the first pair of coordinates and applies
precomputed Gray-code XORs to fill four points. Other packed outputs share a vector across
points when the last chunk has one to four requested coordinates. `generate_stream()` processes
four points at a time into a reusable buffer and calls the consumer with each padded row in
sequence.

## Resolution

`uint_to_float01` builds `1.0f + mantissa` from the top 23 bits of the word and subtracts
`1.0f`. Each coordinate has `2^23` possible float values in `[0, 1)` over the `2^32` point
indices. Use `gray_accumulate()` for the raw 32-bit words if you need a higher-precision
conversion. `sample_raw()` returns the unscrambled sequence as floats.

## Table size

The two 32 × 1008 direction tables contain about 258 KB of `constexpr` data. The Owen generator
uses an additional 33-row transposed table with bit-reversed words, including a zero row for
the first point. The compiler can discard tables that a program does not reference.
