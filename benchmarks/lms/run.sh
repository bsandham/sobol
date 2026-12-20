#!/usr/bin/env bash
# Run from the Sobol checkout with the sibling repositories on the revisions under test.
set -euo pipefail
out=$(realpath -m "${1:?new scratch directory outside the repositories}")
mkdir "$out"
export CXX=${CXX:-g++-14}
export PATH=/usr/local/cuda/bin:$PATH
for repo in sobol simd_mc cuda_mc; do
    case "$repo" in
        sobol) rev=v0.4.0 ;;
        simd_mc) rev=dfa2b3b ;;
        cuda_mc) rev=4a281d9 ;;
    esac
    mkdir -p "$out/old/$repo"
    git -C "../$repo" archive "$rev" | tar -xf - -C "$out/old/$repo"
done
for mode in before after; do
    root=$(realpath ..)
    if [[ $mode == before ]]; then root="$out/old"; fi
    cmake -S "$root/sobol" -B "$out/sobol-$mode" -DCMAKE_BUILD_TYPE=Release
    cmake --install "$out/sobol-$mode" --prefix "$out/prefix-$mode"
    cmake -S "$root/cuda_mc" -B "$out/gpu-$mode" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES=89 -DFETCHCONTENT_SOURCE_DIR_SOBOL="$out/prefix-$mode"
    cmake --build "$out/gpu-$mode" --target benchmark_replicates -j 3
    flags=(-O3 -DNDEBUG -std=c++23 -I"$out/prefix-$mode/include")
    "$CXX" "${flags[@]}" -fopenmp -march=native -ffast-math -I"$root/simd_mc/src" \
        benchmarks/lms/compare.cpp -o "$out/$mode"
    "$CXX" "${flags[@]}" -fopenmp -I"$root/cuda_mc/include" benchmarks/lms/prepare.cpp \
        "$out/gpu-$mode/libcuda_mc.a" -o "$out/host-$mode"
done

mkdir "$out/data"
export OMP_NUM_THREADS=4 OMP_DYNAMIC=false OMP_PROC_BIND=true
export OMP_PLACES=${OMP_PLACES:-'{2},{4},{6},{8}'}
for i in {1..5}; do
    order=(before after)
    if ((i % 2 == 0)); then order=(after before); fi
    for mode in "${order[@]}"; do
        "$out/$mode" > "$out/data/$mode-$i.csv"
        "$out/host-$mode" > "$out/data/host-$mode-$i.csv"
    done
    diff <(cut -d, -f1-5,7- "$out/data/before-$i.csv") <(cut -d, -f1-5,7- "$out/data/after-$i.csv")
    diff <(cut -d, -f1,2,4 "$out/data/host-before-$i.csv") <(cut -d, -f1,2,4 "$out/data/host-after-$i.csv")
done
oldgpu="$out/gpu-before/benchmark_replicates"
newgpu="$out/gpu-after/benchmark_replicates"
for i in {1..5}; do
    order=(oldgpu newgpu)
    if ((i % 2 == 0)); then order=(newgpu oldgpu); fi
    for mode in "${order[@]}"; do
        sleep 1
        nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv >> "$out/data/load.txt"
        "${!mode}" > "$out/data/$mode-$i.txt"
    done
done
python3 "$(dirname "$0")/summary.py" "$out/data"
