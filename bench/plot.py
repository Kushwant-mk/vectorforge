import csv
import glob

import matplotlib
matplotlib.use("Agg")  # save images without opening a window
import matplotlib.pyplot as plt

rows = []
for path in glob.glob("results/results_*.csv"):
    with open(path) as f:
        rows += list(csv.DictReader(f))
sizes = sorted({int(r["n"]) for r in rows})


def pick(n, name):
    return [r for r in rows if int(r["n"]) == n and r["algorithm"] == name]


def save(name, xlabel, ylabel, title):
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.savefig(f"results/{name}.png", dpi=150, bbox_inches="tight")
    plt.close()


# 1. accuracy against speed, one plot per dataset size
for n in sizes:
    for algo, label in [("hnsw", "HNSW (efSearch)"), ("ivf", "IVF (nprobe)"), ("brute", "Brute force")]:
        pts = pick(n, algo)
        plt.plot([float(r["recall"]) for r in pts], [float(r["latency_ms"]) for r in pts],
                 marker="o", label=label)
        for r in pts:
            if algo != "brute":
                plt.annotate(r["param"], (float(r["recall"]), float(r["latency_ms"])), fontsize=8)
    plt.yscale("log")
    save(f"recall_latency_{n}", "Recall@10", "Latency (ms, log scale)", f"SIFT, {n:,} vectors")

# 2. build time and memory against dataset size
for column, ylabel, name in [("build_s", "Build time (s)", "build_time"),
                             ("memory_mb", "Memory (MB)", "memory")]:
    for algo in ["brute", "hnsw", "ivf"]:
        plt.plot(sizes, [float(pick(n, algo)[0][column]) for n in sizes], marker="o", label=algo)
    plt.xscale("log")
    plt.yscale("log")
    save(name, "Vectors", ylabel, ylabel + " vs dataset size")

print("plots saved in results/")