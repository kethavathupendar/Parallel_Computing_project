#!/usr/bin/env python3
"""
Turn results.csv (produced by benchmark.py) into two charts:
  - time_vs_paths.png    : runtime vs. path count, one line per backend
  - openmp_speedup.png   : OpenMP speedup vs. thread count at the largest
                            path count, against ideal linear speedup

Usage:
    python3 plot_results.py
"""
import csv
from collections import defaultdict
import matplotlib.pyplot as plt


def load(path="results.csv"):
    with open(path) as f:
        return list(csv.DictReader(f))


def main():
    rows = load()
    if not rows:
        print("results.csv is empty — run benchmark.py first")
        return

    by_backend = defaultdict(list)
    for r in rows:
        by_backend[r["backend"]].append(r)

    # --- Runtime vs. path count, one line per backend (best thread/rank count) ---
    plt.figure()
    for backend, entries in by_backend.items():
        if backend in ("openmp", "mpi"):
            best_key = max(int(e["threads_or_ranks"]) for e in entries)
            entries = [e for e in entries if int(e["threads_or_ranks"]) == best_key]
        entries = sorted(entries, key=lambda e: int(e["paths"]))
        xs = [int(e["paths"]) for e in entries]
        ys = [float(e["time_sec"]) for e in entries]
        plt.plot(xs, ys, marker="o", label=backend)
    plt.xlabel("Number of paths")
    plt.ylabel("Time (s)")
    plt.xscale("log")
    plt.yscale("log")
    plt.legend()
    plt.title("Monte Carlo engine: runtime vs. path count")
    plt.savefig("time_vs_paths.png", dpi=150, bbox_inches="tight")
    print("saved time_vs_paths.png")

    # --- OpenMP speedup vs. thread count, at the largest path count ---
    openmp_rows = by_backend.get("openmp", [])
    if openmp_rows:
        max_paths = max(int(r["paths"]) for r in openmp_rows)
        subset = sorted(
            (r for r in openmp_rows if int(r["paths"]) == max_paths),
            key=lambda r: int(r["threads_or_ranks"]),
        )
        t1 = next((float(r["time_sec"]) for r in subset if r["threads_or_ranks"] == "1"), None)
        if t1:
            xs = [int(r["threads_or_ranks"]) for r in subset]
            speedup = [t1 / float(r["time_sec"]) for r in subset]
            plt.figure()
            plt.plot(xs, speedup, marker="o", label="measured speedup")
            plt.plot(xs, xs, linestyle="--", label="ideal linear speedup")
            plt.xlabel("Threads")
            plt.ylabel("Speedup vs. 1 thread")
            plt.title(f"OpenMP speedup at {max_paths:,} paths")
            plt.legend()
            plt.savefig("openmp_speedup.png", dpi=150, bbox_inches="tight")
            print("saved openmp_speedup.png")


if __name__ == "__main__":
    main()
