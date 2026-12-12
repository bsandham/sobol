#!/usr/bin/env bash
# Run from any directory with a simd_mc checkout at 846c935 and an AVX2 host.
set -euo pipefail
mc=${1:?expected path to simd_mc checkout}
cpu=${2:-2}
here=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d)
echo "Scratch directory and raw results in $out"
cp -R "$mc/src/simd_mc" "$out/"
patch -d "$out" -p1 --fuzz=0 < "$here/pricing.patch"
flags=(-std=c++23 -O3 -march=native -DNDEBUG -I"$here/../../src")
compiler=${CXX:-g++-14}
"$compiler" "${flags[@]}" "$here/kernels.cpp" -o "$out/kernels"
"$compiler" "${flags[@]}" -ffast-math -I"$mc/src" "$here/pricing.cpp" -o "$out/baseline"
"$compiler" "${flags[@]}" -ffast-math -I"$out" -DCHECK_NET "$here/pricing.cpp" -o "$out/candidate"
for i in 1 2 3 4; do
    taskset -c "$cpu" "$out/kernels"
    modes=(baseline candidate)
    if (( i % 2 == 0 )); then modes=(candidate baseline); fi
    for mode in "${modes[@]}"; do
        taskset -c "$cpu" "$out/$mode" > "$out/$mode-$i.csv"
    done
done
python3 "$here/summarise.py" "$out"
