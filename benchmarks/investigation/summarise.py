"""Summarise alternating benchmark runs. Repeated timings use the same seeds."""
import csv
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import mean, median, stdev
import sys

# Independent quadratures described in README.md.
reference = {"rainbow": 15.518527745, "barrier": 10.370626}
root = Path(sys.argv[1])
for mode in ("baseline", "candidate"):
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
