#!/usr/bin/env python3
"""
Generate SIMD-aligned Sobol direction numbers as a C++ header.
Produces ONLY the transposed layout DIRECTIONS_T[bit][dim] with rows
padded to SIMD width for aligned loads.

Also produces DIRECTIONS[dim][bit] for random-access.

Source: Joe-Kuo new-joe-kuo-6.21201
"""
import sys, argparse

BITS = 32

def parse_joe_kuo_file(filename):
    entries = []
    with open(filename) as f:
        f.readline()  # skip header
        for line in f:
            parts = line.strip().split()
            if not parts: continue
            d, s, a = int(parts[0]), int(parts[1]), int(parts[2])
            m = [int(x) for x in parts[3:]]
            assert len(m) == s
            entries.append((d, s, a, m))
    return entries

def compute_direction_numbers(s, a, m_init):
    V = [0] * BITS
    for k in range(s):
        V[k] = m_init[k] << (31 - k)
    for k in range(s, BITS):
        V[k] = V[k - s] ^ (V[k - s] >> s)
        for i in range(1, s):
            if (a >> (s - 1 - i)) & 1:
                V[k] ^= V[k - i]
    return V

def dim1_direction_numbers():
    return [1 << (31 - k) for k in range(BITS)]

def verify(all_dirs):
    expected = [
        [0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.75, 0.25, 0.25],
        [0.25, 0.75, 0.75], [0.375, 0.375, 0.625], [0.875, 0.875, 0.125],
        [0.625, 0.125, 0.875], [0.125, 0.625, 0.375],
        [0.1875, 0.3125, 0.9375], [0.6875, 0.8125, 0.4375],
    ]
    states = [0, 0, 0]
    points = [[0.0, 0.0, 0.0]]
    for n in range(9):
        c, tmp = 0, n
        while tmp & 1: c += 1; tmp >>= 1
        for d in range(3): states[d] ^= all_dirs[d][c]
        points.append([s / (2**32) for s in states])
    for i, (got, want) in enumerate(zip(points, expected)):
        for d in range(3):
            if abs(got[d] - want[d]) > 1e-10:
                print(f"  MISMATCH point {i} dim {d+1}")
                sys.exit(1)
    print("  Verification PASSED")

def generate_header(entries, max_dims, simd_width, output_file):
    all_dirs = [dim1_direction_numbers()]
    for d, s, a, m in entries:
        if d > max_dims: break
        all_dirs.append(compute_direction_numbers(s, a, m))

    num_dims = len(all_dirs)
    # Pad to multiple of simd_width
    padded_dims = ((num_dims + simd_width - 1) // simd_width) * simd_width
    # Pad with zeros
    while len(all_dirs) < padded_dims:
        all_dirs.append([0] * BITS)

    with open(output_file, 'w') as f:
        f.write(f"""#pragma once
// Auto-generated Sobol direction numbers — {num_dims} dimensions, padded to {padded_dims}.
// Source: Joe-Kuo new-joe-kuo-6.21201
// Copyright (c) 2008, Frances Y. Kuo and Stephen Joe (BSD 3-clause)
//
// DIRECTIONS[dim][bit]   — for random-access generation
// DIRECTIONS_T[bit][dim] — transposed, SIMD-aligned for streaming generation

#include <cstdint>

namespace sobol {{
namespace sobol_data {{

inline constexpr uint32_t NUM_DIMS    = {num_dims};
inline constexpr uint32_t PADDED_DIMS = {padded_dims};
inline constexpr uint32_t NUM_BITS    = {BITS};

// Row-major: DIRECTIONS[dim][bit]
alignas(64) inline constexpr uint32_t DIRECTIONS[{padded_dims}][{BITS}] = {{
""")
        for dim_idx in range(padded_dims):
            V = all_dirs[dim_idx]
            vals = ', '.join(f'0x{v:08X}u' for v in V)
            comma = ',' if dim_idx < padded_dims - 1 else ' '
            f.write(f"    {{{vals}}}{comma}\n")

        f.write(f"""}};

// Transposed: DIRECTIONS_T[bit][dim] — contiguous across dims for SIMD loads
alignas(64) inline constexpr uint32_t DIRECTIONS_T[{BITS}][{padded_dims}] = {{
""")
        for bit in range(BITS):
            vals = ', '.join(f'0x{all_dirs[d][bit]:08X}u' for d in range(padded_dims))
            comma = ',' if bit < BITS - 1 else ' '
            f.write(f"    {{{vals}}}{comma}\n")

        f.write(f"""}};

}} // namespace sobol_data
}} // namespace sobol
""")

    print(f"Generated {output_file}: {num_dims} dims (padded to {padded_dims}), {BITS} bits")
    verify(all_dirs)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dims', type=int, default=1000)
    p.add_argument('--simd-width', type=int, default=8, help='AVX2=8, AVX-512=16')
    p.add_argument('--input', default='tools/new-joe-kuo-6.21201')
    p.add_argument('--output', default='src/sobol/sobol_direction_numbers.hpp')
    args = p.parse_args()
    entries = parse_joe_kuo_file(args.input)
    generate_header(entries, args.dims, args.simd_width, args.output)
