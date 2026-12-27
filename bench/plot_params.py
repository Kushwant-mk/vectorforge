"""Plot results/params.csv: one picture per index setting."""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("results/params.csv")))


def curve(setting, value):
    return [r for r in rows if r["setting"] == setting and int(r["value"]) == value]


def plot(setting, values, name):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
    builds = []
    for value in values:
        # HNSW at its default M=16, efConstruction=200 is stored once, under M
        points = curve("M", 16) if (setting, value) == ("efConstruction", 200) else curve(setting, value)
        left.plot([float(p["latency_ms"]) for p in points],
                  [float(p["recall"]) for p in points], marker="o", label=f"{setting}={value}")
        builds.append(float(points[0]["build_s"]))
    left.set_xlabel("latency per query (ms)")
    left.set_ylabel("recall@10")
    left.set_xscale("log")
    left.grid(True)
    left.legend()
    right.bar([str(v) for v in values], builds)
    right.set_xlabel(setting)
    right.set_ylabel("build time (s)")
    fig.suptitle(f"Effect of {setting} (SIFT, {int(rows[0]['n']):,} vectors)")
    fig.tight_layout()
    fig.savefig(f"results/{name}.png", dpi=150)


plot("M", [8, 16, 32], "param_M")
plot("efConstruction", [50, 100, 200, 400], "param_efConstruction")
plot("nlist", [100, 316, 1000], "param_nlist")
print("Saved results/param_*.png")
