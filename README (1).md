# Parallel Monte Carlo Option-Pricing Engine

Prices a European (or Asian) call option by simulating millions of
Geometric Brownian Motion price paths, implemented four ways:

| Backend  | File          | Parallelism                     | Build                          |
|----------|---------------|----------------------------------|---------------------------------|
| Serial   | `serial.cpp`  | none (reference)                 | `make serial`                   |
| OpenMP   | `openmp.cpp`  | CPU threads, single machine      | `make openmp`                   |
| MPI      | `mpi.cpp`     | processes, single machine or cluster | `make mpi` (needs MPI)      |
| CUDA     | `cuda.cu`     | thousands of GPU threads         | `make cuda` (needs nvcc + GPU)  |

All four share `common.h` (option parameters, CLI parsing, and the
closed-form Black-Scholes price used to sanity-check the Monte Carlo
result), so they run the identical financial model and can be compared
fairly.

## The model

Each path is simulated under GBM:

```
S_{t+dt} = S_t * exp((r - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z),   Z ~ N(0,1)
```

- `--steps 1` (default): only the terminal price matters → plain European
  call, `payoff = max(S_T - K, 0)`. This case has a Black-Scholes
  closed-form price, printed alongside every run as `black_scholes_reference`
  so you can immediately see whether your Monte Carlo estimate is correct.
- `--steps N` (N > 1): path-dependent Asian call on the arithmetic average
  price, `payoff = max(mean(S_1..S_N) - K, 0)`. No closed form exists for
  this, and it forces the simulation to actually walk through N timesteps
  per path rather than draw one random number and exponentiate — a more
  realistic and heavier GPU/MPI workload.

The discounted mean payoff over all paths is the option price; the
Monte Carlo standard error (`stderr` in the output) is also reported.

## Build

```bash
make serial openmp        # works anywhere with g++ and OpenMP support
make mpi                  # needs an MPI implementation (OpenMPI or MPICH)
make cuda                 # needs nvcc + an NVIDIA GPU (edit -arch in the Makefile for your GPU)
```

## Run

All backends accept the same core flags:

```bash
./serial --paths 5000000 --S0 100 --K 100 --r 0.05 --sigma 0.2 --T 1.0 --seed 42
./openmp --paths 5000000 --threads 8
mpirun -np 8 ./mpi --paths 5000000
./cuda --paths 5000000 --blocks 512 --tpb 256
```

Example serial output:
```
backend=serial paths=5000000 steps=1 price=10.448 stderr=0.00658 time_sec=0.191
black_scholes_reference=10.4506
```

## Benchmarking

```bash
python3 benchmark.py     # runs every backend whose binary exists, sweeps path counts and threads/ranks
python3 plot_results.py  # produces time_vs_paths.png and openmp_speedup.png from results.csv
```

`benchmark.py` auto-skips any backend whose binary isn't present, so you
can run it after building only `serial`/`openmp` on a laptop and again
after building `mpi`/`cuda` on a cluster or GPU box — it just accumulates
more rows in `results.csv`.

## Design notes / things worth writing up in your report

**Parallel RNG is the actual hard part, not the payoff math.** Sharing one
random generator across threads/processes/GPU threads either serializes
everything (with a lock) or silently corrupts the statistics (unsynchronized
shared state). Each backend solves this the same way conceptually but with
different tools:
- OpenMP: each thread constructs its own `std::mt19937_64` seeded from
  `(base_seed, thread_id)` — independent streams, zero synchronization in
  the hot loop.
- MPI: same idea, one generator per rank seeded from `(base_seed, rank)`.
- CUDA: `curand_init(seed, sequence=global_thread_id, offset=0, &state)` —
  curand guarantees independent streams across different sequence numbers.

**Reduction strategy.** OpenMP uses the built-in `reduction(+:sum,sumsq)`
clause. MPI does one `MPI_Reduce` at the very end (no communication during
the simulation loop itself). CUDA does a two-stage reduction: each block
tree-reduces its threads in shared memory, then only one `atomicAdd` per
*block* (not per path) updates the global accumulator — this is what keeps
atomic contention low even with millions of threads.

**Correctness before speed.** Always validate `--steps 1` against
`black_scholes_reference` first — if your parallel price doesn't match the
serial price within a few standard errors, you have a bug in your RNG
seeding (correlated streams) or your reduction (race condition), not a
performance problem.

**What to measure for the report:**
1. Runtime vs. path count for each backend (log-log plot) — shows where
   parallelism actually starts to pay off vs. where kernel-launch/thread-
   spawn overhead dominates for small `paths`.
2. OpenMP/MPI speedup vs. thread/rank count at a fixed large path count,
   plotted against ideal linear speedup — this is your Amdahl's-law
   discussion.
3. CUDA vs. best CPU result — the headline comparison.
4. Re-run steps 1-3 with `--steps 50` (Asian option) to show how a heavier
   per-path workload changes the crossover point between backends.

## Known limitations / things to extend

- `atomicAdd(double*)` in `cuda.cu` requires compute capability ≥ 6.0
  (Pascal or newer). On older GPUs, accumulate per-block partial sums into
  a small output array instead and finish the reduction on the host.
- This repo's sandbox build environment only has `g++`/OpenMP available —
  `serial` and `openmp` are compiled and verified here (Monte Carlo price
  matches the Black-Scholes reference within standard error). `mpi` and
  `cuda` are written and ready to build, but need to be compiled on a
  machine with an MPI implementation and an NVIDIA GPU respectively.
- Possible extensions: variance reduction (antithetic variates, control
  variates) to show you understand the statistics side, not just the
  parallelism; a hybrid CPU+GPU version that splits paths between OpenMP
  threads and CUDA concurrently, weighted by measured throughput.
