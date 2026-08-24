// mpi.cpp — multi-process implementation (single node or cluster).
//
// Paths are split as evenly as possible across ranks (remainder distributed
// to the first `rem` ranks). Each rank simulates its own share locally with
// no communication during the hot loop, then a single MPI_Reduce combines
// the partial sums/sums-of-squares onto rank 0, which prints the result.
// This mirrors how you'd scale the engine across many machines, not just
// many cores on one machine.
//
// Build:  mpicxx -O3 -std=c++17 -o mpi mpi.cpp
// Run:    mpirun -np 4 ./mpi --paths 5000000

#include <iostream>
#include <random>
#include <algorithm>
#include <mpi.h>
#include "common.h"

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    OptionParams p;
    parseArgs(argc, argv, p);

    // Divide paths as evenly as possible; give the remainder to the first
    // `rem` ranks so every path is simulated exactly once.
    long long base = p.paths / size;
    long long rem = p.paths % size;
    long long localPaths = base + (rank < rem ? 1 : 0);

    const double dt = p.T / p.steps;
    const double drift = (p.r - 0.5 * p.sigma * p.sigma) * dt;
    const double diffusion = p.sigma * std::sqrt(dt);

    // Distinct stream per rank, same idea as the OpenMP per-thread seeding.
    std::mt19937_64 rng(p.seed + 104729ULL * static_cast<unsigned long long>(rank));
    std::normal_distribution<double> Z(0.0, 1.0);

    double localSum = 0.0, localSumsq = 0.0;

    MPI_Barrier(MPI_COMM_WORLD); // align start times before timing
    double t0 = MPI_Wtime();

    for (long long i = 0; i < localPaths; ++i) {
        double S = p.S0;
        double sumS = 0.0;
        for (int s = 0; s < p.steps; ++s) {
            S *= std::exp(drift + diffusion * Z(rng));
            sumS += S;
        }
        double payoffTerm = (p.steps == 1) ? S : (sumS / p.steps);
        double payoff = std::max(payoffTerm - p.K, 0.0);
        localSum += payoff;
        localSumsq += payoff * payoff;
    }

    double t1 = MPI_Wtime();
    double localElapsed = t1 - t0;

    double globalSum = 0.0, globalSumsq = 0.0, maxElapsed = 0.0;
    MPI_Reduce(&localSum, &globalSum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localSumsq, &globalSumsq, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    // Wall time = slowest rank, not the sum of all ranks' compute time.
    MPI_Reduce(&localElapsed, &maxElapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double mean = globalSum / p.paths;
        double price = std::exp(-p.r * p.T) * mean;
        double variance = globalSumsq / p.paths - mean * mean;
        double stderrPrice = std::exp(-p.r * p.T) * std::sqrt(variance / p.paths);

        std::cout << "backend=mpi ranks=" << size << " paths=" << p.paths
                  << " steps=" << p.steps << " price=" << price << " stderr=" << stderrPrice
                  << " time_sec=" << maxElapsed << "\n";

        if (p.steps == 1) {
            double bs = blackScholesCall(p.S0, p.K, p.r, p.sigma, p.T);
            std::cout << "black_scholes_reference=" << bs << "\n";
        }
    }

    MPI_Finalize();
    return 0;
}
