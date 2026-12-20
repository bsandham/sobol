# LMS preparation and downstream pricing

These results compare Sobol v0.4.0 with the v0.5.0 candidate at dd045ab,
simd_mc dfa2b3b with 81a97ed, and cuda_mc 4a281d9 with 28050e4. The CUDA
candidate includes an upstream test-only change from a rebase after timing.
The two pricing drivers use the existing APIs. All rows include 32 seeds. The
unit is milliseconds per batch. Brackets show the minimum and maximum
of five process medians, with process order alternating between builds.

## Measurements

| Case | Before | After | Ratio |
|---|---:|---:|---:|
| Construct net and first cursor, 252 dimensions | 1.878 [1.767, 1.920] | 0.157 [0.153, 0.268] | 11.93× |
| Construct and export all bits, 8 dimensions | 0.0218 [0.0210, 0.0222] | 0.0231 [0.0221, 0.0277] | 0.94× |
| Construct and export all bits, 252 dimensions | 1.875 [1.836, 2.112] | 0.583 [0.530, 0.683] | 3.22× |
| Construct and export all bits, 1,000 dimensions | 10.168 [9.944, 10.480] | 4.026 [3.727, 4.305] | 2.53× |
| Phoenix, 12 dates, 4,096 paths, 1 worker | 10.729 [10.593, 10.960] | 10.872 [10.551, 10.891] | 0.99× |
| Phoenix, 126 dates, 256 paths, 1 worker | 7.590 [7.373, 7.683] | 5.606 [5.296, 5.812] | 1.35× |
| Phoenix, 126 dates, 256 paths, 4 workers | 7.508 [7.285, 7.661] | 5.708 [5.544, 5.950] | 1.32× |
| Phoenix, 126 dates, 4,096 paths, 4 workers | 29.388 [28.526, 31.140] | 27.628 [26.195, 29.135] | 1.06× |
| Digital shift control, 126 dates, 256 paths, 4 workers | 5.244 [5.113, 5.427] | 5.314 [5.140, 5.480] | 0.99× |
| CUDA host preparation, 4,096 paths | 2.411 [2.311, 2.455] | 0.093 [0.090, 0.133] | 25.85× |
| CUDA host preparation, 131,072 paths | 2.384 [2.305, 2.569] | 0.383 [0.311, 0.429] | 6.22× |
| CUDA grouped wall, 4,096 paths | 9.178 [9.117, 9.541] | 6.352 [5.900, 7.073] | 1.44× |
| CUDA grouped wall, 32,768 paths | 12.998 [12.879, 13.953] | 10.802 [10.028, 12.833] | 1.20× |
| CUDA grouped wall, 131,072 paths | 30.239 [30.145, 30.476] | 27.482 [27.235, 27.622] | 1.10× |

The largest savings come from avoiding direction work before simulation.
The high-dimensional Phoenix schedule is a stress case. For shorter schedules
pricing dominates and the difference is small. The small full export got
slower. The full export always builds all 32 directions and pays the cost of
initialising the upper half. A workload that reuses one net will see little
benefit after setup.

The CUDA measurements use the project's 252-step stopped walk with a sequential
bridge. The GPU was shared, with 86–96% utilisation sampled before each process.
Treat the wall times as observations under contention. CUDA events for the
4,096-path grouped simulation and reduction measured 0.1075 ms on both builds.
The host comparison times only basis preparation, with the previous serial
append loop and the new automatic batch using up to four threads. It includes
the effect of additional CPU workers. Each path range starts at zero.

The machine was an i5-14600KF and RTX 4070 SUPER under WSL2. GCC 14.2 used
C++23, -O3, native AVX2, fast math and OpenMP for the Phoenix driver. The
CUDA host library used the generic x86-64 Release build. NVCC 12.8.93 targeted
SM 89. The CPU driver measured 15 seed sets after three warm-ups, the separate
host driver 25 and the CUDA replication driver 21. The CPU scripts check
identical sampled net values, quote means, replicate errors and digests of
every active basis word. The CUDA benchmark checks grouped results against
separate engines in each build.

## Reproduce

Use sibling checkouts named sobol, simd_mc and cuda_mc with the candidate
changes present and the older Git objects available. Run from the Sobol root.
The script uses CMake, GCC 14, Bash, Python 3, the CUDA toolkit and nvidia-smi.
Adjust the architecture in run.sh or OMP_PLACES for other machines.

```bash
benchmarks/lms/run.sh "$(mktemp -d)/lms"
```
