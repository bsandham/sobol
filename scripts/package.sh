#!/usr/bin/env bash
# Normalise ownership, timestamps and entry order for downstream URL_HASH pins.
set -euo pipefail
build=${1:-build}
dist=${2:-dist}
mkdir -p "$dist"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cpack --config "$build/CPackConfig.cmake" -B "$tmp"
archive=("$tmp"/simd_mc_sobol-*-headers.tar.gz)
name=$(basename "${archive[0]}" .tar.gz)
tar -xzf "${archive[0]}" -C "$tmp"
tar -C "$tmp" --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 \
    --format=ustar --mode='u+rwX,go+rX,go-w' -cf - "$name" | gzip -n > "$dist/$name.tar.gz"
(cd "$dist" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
