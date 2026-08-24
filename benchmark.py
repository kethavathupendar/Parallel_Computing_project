#!/usr/bin/env python3
"""
Benchmark driver for the parallel Monte Carlo option-pricing engine.

Runs whichever backend binaries exist in the current directory (serial,
openmp, mpi, cuda), sweeping over path counts and, where relevant, thread /
process counts. Writes results.csv with one row per run.

Usage:
    python3 benchmark.py

Then:
    python3 plot_results.py
"""
import subprocess
import csv
import os
import shutil

PATH_COUNTS = [10_000, 100_000, 1_000_000, 5_000_000, 20_000_000]
THREAD_COUNTS = [1, 2, 4, 8, 16]
STEPS = 1
SEED = 42
OUT_CSV = "results.csv"


def run(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("FAILED:", " ".join(cmd))
        print(result.stderr.strip())
        return None
    return result.stdout


def parse_line(output):
    fields = {}
    for line in output.splitlines():
        if line.startswith("backend="):
            for token in line.split():
                if "=" in token:
                    k, v = token.split("=", 1)
                    fields[k] = v
    return fields


def main():
    rows = []

    if os.path.exists("./serial"):
        for paths in PATH_COUNTS:
            out = run(["./serial", "--paths", str(paths), "--steps", str(STEPS), "--seed", str(SEED)])
            if out:
                f = parse_line(out)
                rows.append(["serial", paths, 1, f.get("time_sec"), f.get("price"), f.get("stderr")])
                print(f"serial   paths={paths:>10} time={f.get('time_sec')}s price={f.get('price')}")
    else:
        print("skipping serial (binary not found — run `make serial` first)")

    if os.path.exists("./openmp"):
        for paths in PATH_COUNTS:
            for threads in THREAD_COUNTS:
                out = run(["./openmp", "--paths", str(paths), "--steps", str(STEPS),
                           "--seed", str(SEED), "--threads", str(threads)])
                if out:
                    f = parse_line(out)
                    rows.append(["openmp", paths, threads, f.get("time_sec"), f.get("price"), f.get("stderr")])
                    print(f"openmp   paths={paths:>10} threads={threads:<3} time={f.get('time_sec')}s")
    else:
        print("skipping openmp (binary not found — run `make openmp` first)")

    if os.path.exists("./mpi") and shutil.which("mpirun"):
        for paths in PATH_COUNTS:
            for ranks in THREAD_COUNTS:
                out = run(["mpirun", "-np", str(ranks), "./mpi",
                           "--paths", str(paths), "--steps", str(STEPS), "--seed", str(SEED)])
                if out:
                    f = parse_line(out)
                    rows.append(["mpi", paths, ranks, f.get("time_sec"), f.get("price"), f.get("stderr")])
                    print(f"mpi      paths={paths:>10} ranks={ranks:<3} time={f.get('time_sec')}s")
    else:
        print("skipping mpi (binary and/or mpirun not found — run `make mpi` on a machine with MPI)")

    if os.path.exists("./cuda"):
        for paths in PATH_COUNTS:
            out = run(["./cuda", "--paths", str(paths), "--steps", str(STEPS), "--seed", str(SEED)])
            if out:
                f = parse_line(out)
                rows.append(["cuda", paths, "-", f.get("time_sec"), f.get("price"), f.get("stderr")])
                print(f"cuda     paths={paths:>10} time={f.get('time_sec')}s")
    else:
        print("skipping cuda (binary not found — run `make cuda` on a machine with an NVIDIA GPU)")

    with open(OUT_CSV, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["backend", "paths", "threads_or_ranks", "time_sec", "price", "stderr"])
        writer.writerows(rows)

    print(f"\nWrote {len(rows)} rows to {OUT_CSV}")


if __name__ == "__main__":
    main()
