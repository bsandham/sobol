#!/usr/bin/env bash
# Compare both working trees with the pre-investigation revisions.
set -euo pipefail
mc=${1:?expected path to simd_mc checkout}
cpu=${2:-2}
here=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d)
echo "Scratch directory and raw results in $out"
mkdir "$out/sobol" "$out/simd_mc"
git -C "$here/../.." archive b7c0e06 src | tar -xC "$out/sobol"
git -C "$mc" archive 846c935 src | tar -xC "$out/simd_mc"
flags=(-std=c++23 -O3 -march=native -DNDEBUG)
compiler=${CXX:-g++-14}
for mode in baseline candidate; do
    includes=(-I"$out/sobol/src" -I"$out/simd_mc/src")
    if [[ $mode == candidate ]]; then
        includes=(-I"$here/../../src" -I"$mc/src" -DENHANCED)
    fi
    "$compiler" "${flags[@]}" "${includes[@]}" "$here/kernels.cpp" -o "$out/$mode-kernels"
    "$compiler" "${flags[@]}" "${includes[@]}" -ffast-math "$here/pricing.cpp" -o "$out/$mode"
done
for i in 1 2 3 4; do
    modes=(baseline candidate)
    if (( i % 2 == 0 )); then modes=(candidate baseline); fi
    for mode in "${modes[@]}"; do
        taskset -c "$cpu" "$out/$mode-kernels" > "$out/kernels-$mode-$i.csv"
        taskset -c "$cpu" "$out/$mode" > "$out/$mode-$i.csv"
    done
    taskset -c "$cpu" "$out/candidate" legacy > "$out/legacy-$i.csv"
done
python3 "$here/summarise.py" "$out"
