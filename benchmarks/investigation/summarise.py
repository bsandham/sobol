"""Summarise alternating benchmark runs. Repeated timings use the same seeds."""
import csv
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import mean, median, stdev
import sys

# Independent quadratures described in README.md.
reference = {"rainbow": 15.518527745, "rainbow_lms": 15.518527745,
             "replicates8": 15.518527745, "barrier": 10.370626}
root = Path(sys.argv[1])
has_enhanced = (root / "legacy-1.csv").exists()
modes = ("baseline", "candidate", "legacy") if has_enhanced else ("baseline", "candidate")
for mode in modes:
    runs = sorted(root.glob(f"{mode}-*.csv"))
    if not runs:
        raise SystemExit(f"No results for {mode}")
    times, prices = defaultdict(list), defaultdict(dict)
    for run in runs:
        with run.open() as f:
            for product, paths, i, us, value in csv.reader(f):
                key = (product, paths)
                times[key].append(float(us))
                if prices[key].setdefault(i, float(value)) != float(value):
                    raise ValueError("Inconsistent repeat")
    print(mode, "product paths median_us mean_price between_seed_sd rmse")
    for key, samples in prices.items():
        ref = reference.get(key[0])
        rmse = "-" if ref is None else f"{sqrt(mean((p-ref)**2 for p in samples.values())):.7f}"
        print(*key, f"{median(times[key]):.2f}", f"{mean(samples.values()):.7f}",
              f"{stdev(samples.values()):.7f}", rmse)

kernels = {}
for mode in ("baseline", "candidate"):
    samples = defaultdict(list)
    for run in sorted(root.glob(f"kernels-{mode}-*.csv")):
        with run.open() as f:
            for name, dims, ns in csv.reader(f):
                samples[name, dims].append(float(ns))
    kernels[mode] = {key: median(v) for key, v in samples.items()}
print("kernel dimensions baseline_ns candidate_ns speedup")
for key, base in kernels["baseline"].items():
    new = kernels["candidate"][key]
    print(*key, f"{base:.5f}", f"{new:.5f}", f"{base/new:.2f}x")

for (name, dims), ns in kernels["candidate"].items():
    if name == "prepared_owen":
        direct = kernels["candidate"]["sample_owen", dims]
        print(f"Prepared vs direct Owen (candidate, {dims} dims): {ns:.5f} ns, {direct/ns:.2f}x")


def read_prices(path):
    with path.open() as f:
        return {(p, n, i): float(x) for p, n, i, _, x in csv.reader(f)}


old = read_prices(root / "baseline-1.csv")
legacy = read_prices(root / ("legacy-1.csv" if has_enhanced else "candidate-1.csv"))
if legacy.keys() != old.keys():
    raise ValueError("Incomplete legacy price comparison")
for product in sorted({k[0] for k in old}):
    delta = max(abs(legacy[k]-v) for k, v in old.items() if k[0] == product)
    print(product, "original API max price change", delta)
