"""Report the median and range of process medians in milliseconds."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import csv
import sys

root = Path(sys.argv[1])


def timings(name, cuda):
    data = defaultdict(list)
    for i in range(1, 6):
        if cuda:
            for line in (root / f"{name}-{i}.txt").read_text().splitlines():
                parts = line.split()
                if parts[:2] == ["32", "x"]:
                    key = " ".join(parts[2:4])
                    data[key + " wall"].append(float(parts[8]))
                    data[key + " GPU"].append(float(parts[5]))
        else:
            times = defaultdict(list)
            with (root / f"{name}-{i}.csv").open() as stream:
                for row in csv.reader(stream):
                    times[" ".join(row[:4])].append(float(row[5]) / 1000)
            for key, values in times.items():
                assert len(values) == 15
                data[key].append(median(values))
    assert len(data) == 12 and all(len(v) == 5 for v in data.values())
    return data


def describe(x):
    return f"{median(x):.4f} [{min(x):.4f}, {max(x):.4f}]"


for a, b, gpu in [("before", "after", False), ("oldgpu", "newgpu", True)]:
    old, new = timings(a, gpu), timings(b, gpu)
    for case, vals in old.items():
        print(f"{case:26} {describe(vals)} -> {describe(new[case])} "
              f"{median(vals) / median(new[case]):.2f}x")

if (root / "host-before-1.csv").exists():
    for paths in ("4096", "131072"):
        values = []
        for mode in ("before", "after"):
            runs = []
            for i in range(1, 6):
                with (root / f"host-{mode}-{i}.csv").open() as stream:
                    times = [float(r[2]) / 1000 for r in csv.reader(stream) if r[0] == paths]
                assert len(times) == 25
                runs.append(median(times))
            values.append(runs)
        old, new = values
        print(f"CUDA host {paths:16} {describe(old)} -> {describe(new)} "
              f"{median(old) / median(new):.2f}x")
