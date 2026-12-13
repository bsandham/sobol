"""Measure Sobol and simd_mc separately and together, then compare Rainbow estimators."""
import csv
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, median

if len(sys.argv) not in (2, 3):
    raise SystemExit("usage: paired.py /path/to/simd_mc [cpu]")

here = Path(__file__).resolve().parent
sobol = here.parents[1]
mc = Path(sys.argv[1]).resolve()
cpu = sys.argv[2] if len(sys.argv) > 2 else "2"
out = Path(tempfile.mkdtemp(prefix="sobol-paired-"))
print("Raw results in", out, flush=True)
compiler = [os.getenv("CXX", "g++-14"), "-std=c++23", "-O3", "-march=native", "-DNDEBUG"]


def archive(repo, revision):
    dest = out / revision
    dest.mkdir()
    headers = subprocess.check_output(["git", "-C", repo, "archive", revision, "src"])
    subprocess.run(["tar", "xf", "-", "-C", dest], input=headers, check=True)
    return dest / "src"


old_s = archive(sobol, "ef62ce0")
old_m = archive(mc, "34d8644")
builds = {"original": (old_s, old_m), "sobol": (sobol / "src", old_m),
          "pricing": (old_s, mc / "src"), "both": (sobol / "src", mc / "src")}
for name, (s, m) in builds.items():
    subprocess.run([*compiler, "-DENHANCED", "-ffast-math", "-I", s, "-I", m,
                    here / "pricing.cpp", "-o", out / name], check=True)
subprocess.run([*compiler, "-I", sobol / "src", here / "kernels.cpp", "-o", out / "kernels"], check=True)


def run(label, trial, binary, *args):
    path = out / f"{label}-{trial}.csv"
    with path.open("w") as stream:
        subprocess.run(["taskset", "-c", cpu, out / binary, *args], stdout=stream, check=True)
    with path.open() as stream:
        return list(csv.reader(stream))


references = {"rainbow": 15.518527745, "rainbow_worst_call": 2.533978598,
              "rainbow_best_put": 1.467825224, "rainbow_worst_put": 6.917788941}
grid = (512, 1024, 2048, 4096, 8192, 16384, 32768)
accuracy_counts = {(product, n): 512 for product in references for n in grid}
pricing_counts = {
    **{("rainbow", n): 512 for n in grid},
    **{("phoenix", n): 512 for n in (1024, 8192, 32768)},
    **{(product, 8192): 256 for product in ("barrier", "compact", "lms", "bridge")},
    ("rainbow_lms", 512): 512, ("replicates8", 8192): 128,
}

times = defaultdict(list)
prices = {}


def measure(label, trial, binary, *args):
    counts = accuracy_counts if label.startswith("accuracy") else pricing_counts
    samples, values = defaultdict(list), {}
    for product, n, i, us, price in run(label, trial, binary, *args):
        key = (product, int(n), int(i))
        if key in values or not 0 <= key[2] < counts.get(key[:2], 0):
            raise ValueError(f"Unexpected sample {label} {key}")
        if not isfinite(float(price)) or not isfinite(float(us)) or float(us) <= 0:
            raise ValueError(f"Invalid result {label} {key}")
        values[key] = float(price)
        samples[key[:2]].append(float(us))
    if {key: len(v) for key, v in samples.items()} != counts:
        raise ValueError(f"Incomplete grid for {label}")
    if prices.setdefault(label, values) != values:
        raise ValueError(f"Missing or inconsistent results for {label}")
    for key, durations in samples.items():
        times[label, key].append(median(durations))


ratios = []
for trial in range(5):
    step = -1 if trial % 2 else 1
    for name in list(builds)[::step]:
        measure(name, trial, name)
    for mode in ["accuracy", "accuracy-legacy"][::step]:
        measure(mode, trial, "both", mode)
    ns = defaultdict(list)
    for name, dims, elapsed in run("kernels", trial, "kernels"):
        ns[name].append(float(elapsed))
    ratios.append(median(ns["sample_owen"]) / median(ns["prepared_owen"]))
    print("Completed round", trial + 1, flush=True)


def spread(data):
    return f"{median(data):.3f} [{min(data):.3f}, {max(data):.3f}]"


print("Prepared Owen speedup over direct lookup", spread(ratios))
for label in builds:
    ref = prices["original"]
    if ref.keys() != prices[label].keys():
        raise ValueError(f"Incomplete results for {label}")
    changes = [abs(value - prices[label][key]) for key, value in ref.items()]
    print(label, "changed prices", sum(x != 0 for x in changes), "of", len(ref), "max", max(changes))
for old, new in [("original", "sobol"), ("pricing", "both")]:
    if prices[old] != prices[new]:
        raise ValueError(f"Sobol changed prices between {old} and {new}")

print("Median and range in microseconds per call")
print("product paths", *builds)
for label, key in times:
    if label == "original":
        print(*key, *(spread(times[mode, key]) for mode in builds))

# Fixed absolute error per 100 notional. Count each seed once across timing repeats.
print("First grid point at RMSE <= 0.05: product mode paths rmse median_us [min, max]")
for product, ref in references.items():
    for label in ["accuracy-legacy", "accuracy"]:
        for n in grid:
            errors = [prices[label][product, n, i] - ref for i in range(512)]
            rmse = sqrt(mean(e * e for e in errors))
            if rmse <= 0.05:
                print(product, label, n, f"{rmse:.6f}", spread(times[label, (product, n)]))
                break
        else:
            print(product, label, "target missed")
