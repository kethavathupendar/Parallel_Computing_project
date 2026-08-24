// openmp.cpp — multi-threaded CPU implementation.
//
// The path loop is embarrassingly parallel, so the only real design decision
// is the RNG: sharing one std::mt19937_64 across threads would either need a
// lock (serializing everything) or produce correlated/garbled streams if
// accessed without synchronization. Instead, each thread seeds its OWN
// generator from (base seed, thread id), giving independent streams with no
// synchronization needed inside the hot loop. The only synchronization is
// OpenMP's built-in reduction, which combines each thread's partial
// sum/sumsq at the end of the parallel region.

#include <iostream>
#include <random>
#include <chrono>
#include <algorithm>
#include <string>
#include <omp.h>
#include "common.h"

int main(int argc, char** argv) {
    OptionParams p;
    parseArgs(argc, argv, p);

    int nthreads = omp_get_max_threads();
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) nthreads = std::stoi(argv[++i]);
    }
    omp_set_num_threads(nthreads);

    const double dt = p.T / p.steps;
    const double drift = (p.r - 0.5 * p.sigma * p.sigma) * dt;
    const double diffusion = p.sigma * std::sqrt(dt);

    double sum = 0.0, sumsq = 0.0;

    auto t0 = std::chrono::high_resolution_clock::now();

    #pragma omp parallel reduction(+:sum, sumsq)
    {
        int tid = omp_get_thread_num();
        // Distinct, well-separated seed per thread -> independent streams,
        // no locking, no shared mutable RNG state.
        std::mt19937_64 rng(p.seed + 9973ULL * static_cast<unsigned long long>(tid));
        std::normal_distribution<double> Z(0.0, 1.0);

        #pragma omp for schedule(static)
        for (long long i = 0; i < p.paths; ++i) {
            double S = p.S0;
            double sumS = 0.0;
            for (int s = 0; s < p.steps; ++s) {
                S *= std::exp(drift + diffusion * Z(rng));
                sumS += S;
            }
            double payoffTerm = (p.steps == 1) ? S : (sumS / p.steps);
            double payoff = std::max(payoffTerm - p.K, 0.0);
            sum += payoff;
            sumsq += payoff * payoff;
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    double mean = sum / p.paths;
    double price = std::exp(-p.r * p.T) * mean;
    double variance = sumsq / p.paths - mean * mean;
    double stderrPrice = std::exp(-p.r * p.T) * std::sqrt(variance / p.paths);

    std::cout << "backend=openmp threads=" << nthreads << " paths=" << p.paths
              << " steps=" << p.steps << " price=" << price << " stderr=" << stderrPrice
              << " time_sec=" << elapsed << "\n";

    if (p.steps == 1) {
        double bs = blackScholesCall(p.S0, p.K, p.r, p.sigma, p.T);
        std::cout << "black_scholes_reference=" << bs << "\n";
    }
    return 0;
}
