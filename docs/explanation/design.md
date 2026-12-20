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
| `DigitalShift` | Applies a fixed seed-derived mask per dimension | State XOR in mantissa space |
| `LinearMatrixShift` | Prepares scrambled directions once per seed | State XOR in mantissa space |
| `Owen` | Applies a base-2 scramble through the Laine–Karras hash | State update, hash and one bit reversal |

For replicated Monte Carlo, randomise each complete net independently.
`None` repeats identical points. The default `Owen` hashes each coordinate.
`DigitalShift` starts with the shifted mantissa and the exponent of 1.0f.
`LinearMatrixShift` first applies an invertible lower triangular binary
matrix per dimension, with the most significant bit first. Both shifted
modes use four-point blocks, preserving the exponent with every XOR.

## Path-parallel layout

`PathNet` provides full 32-bit words across paths. Its 64-bit seed schedule
for shifts is distinct from the legacy 32-bit `Generator<DigitalShift>`.
For an identical 32-bit seed, the LMS path and row interfaces agree after
conversion. Path nets support `None`, `DigitalShift` and `LinearMatrixShift`.
For W-aligned b, the word for b + lane equals the anchor word at b XOR the
unshifted word at lane. Advancing the anchor flips directions log2(W) − 1
and countr_zero(b + W), with direction 31 at wrap. Only the anchor changes
between blocks. The lane offsets cost 4 × W bytes per dimension.
Keep a common seed across all partitions of one net.

## Exporting path coordinates

`PathNet::packed_basis()` returns an owning vector of `PathBasis` records.
Each record covers two consecutive dimensions. Dimension 2p occupies the low
32 bits of record p, and 2p+1 the high 32 bits. If the last dimension is
unpaired, the high half is zero. Request an even number of dimensions if a
transform needs pairs of random words, even for its final scalar output.

The export folds Gray coding into the directions. Flipping bit b of the
binary index toggles Gray bits b and b−1 (only bit 0 for b = 0). The
corresponding direction XOR is `delta[b]`. To recover a packed coordinate,
start with `shift` and XOR the deltas for the set bits of the path ID.

```cpp
std::uint64_t coordinate(const sobol::PathBasis& pair, std::uint32_t id) {
    auto result = pair.shift;
    while (id) {
        result ^= pair.delta[std::countr_zero(id)];
        id &= id - 1;
    }
    return result;
}
```

Include `<sobol/path_net.hpp>` to produce the data with C++23. A consumer
that only needs the record layout can include `<sobol/path_basis.hpp>`
without SIMD headers. The records contain no pointers or SIMD-width-dependent
fields. The export does not change the net or any cursor.

## Owen seeds

Per-chunk seeds come from `derive_seeds(base_seed, dim_indices)`, a cheap integer mix of the base
seed with the dimension indices, so different dimensions and different seeds give unrelated
hashes without storing 1000 seeds. Because the hash operates on the *bit-reversed* value, the
scramble is applied at the correct (nested) level of the base-2 tree.

## Batched scrambling

The Owen generator keeps its direction words and state in bit-reversed order. Reversing bits
commutes with XOR, so the state goes straight into the hash. The result is reversed before float
conversion. AVX2 uses byte shuffles for the final reversal and uses GFNI when enabled at compile
time. AVX-512BW with GFNI uses a 512-bit affine transform and byte shuffle.
`sample_owen()` accumulates reversed direction words for the set Gray bits directly.

For repeated random access, `OwenSampler` precomputes those XORs for each
possible value of each of the four index bytes. This works because the Gray
transform is linear over XOR. For instance, setting index bit 8 changes Gray
bits 8 and 7, so the entry for byte 1 includes both directions. Each lookup
uses four vector loads and three XORs before the same hash and float conversion.
The tables belong to the sampler and are read-only during sampling.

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
the first point. Digital shift uses an additional mantissa table of 32 rows.
LMS allocates 32 direction words per padded dimension at construction. The compiler can discard tables that a program does not reference.

## Preparing linear scrambles

The LMS matrix product works on consecutive Joe–Kuo direction words in
parallel. Direction j (zero-based) contains at most j + 1 leading digits,
so a SIMD block can stop after the last possible digit in its final lane.
The scramble seed still uses the original bit number.

A point ID below 65,536 and its Gray code both fit in 16 bits. The generator
and path net prepare those first 16 directions immediately. They reserve
storage for all 32 and fill the upper half once, on demand. This preserves
the full coordinate precision and keeps shared cursors safe when several
workers cross the boundary at once. Public `packed_basis()` always returns
all 32 deltas. Consumers that prepare several independent seeds internally
can distribute setup across workers without changing the seed order.
