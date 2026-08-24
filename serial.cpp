// serial.cpp — sequential baseline.
//
// Simulates `paths` independent Geometric Brownian Motion price paths and
// prices a call option from the (discounted, averaged) payoff. This is the
// reference implementation: correct, unoptimized, single-threaded. Every
// parallel backend must reproduce (up to Monte Carlo noise) the same price.

#include <iostream>
#include <random>
#include <chrono>
#include <algorithm>
#include "common.h"

int main(int argc, char** argv) {
    OptionParams p;
    parseArgs(argc, argv, p);

    const double dt = p.T / p.steps;
    const double drift = (p.r - 0.5 * p.sigma * p.sigma) * dt;
    const double diffusion = p.sigma * std::sqrt(dt);

    std::mt19937_64 rng(p.seed);
    std::normal_distribution<double> Z(0.0, 1.0);

    double sum = 0.0, sumsq = 0.0;

    auto t0 = std::chrono::high_resolution_clock::now();

    for (long long i = 0; i < p.paths; ++i) {
        double S = p.S0;
        double sumS = 0.0;
        for (int s = 0; s < p.steps; ++s) {
            S *= std::exp(drift + diffusion * Z(rng));
            sumS += S;
        }
        // steps == 1: plain European call on the terminal price.
        // steps  > 1: Asian call on the arithmetic average price (path-dependent,
        //             so it can't be shortcut to just the last step — this is
        //             what makes multi-step CUDA/MPI work meaningfully different
        //             from a single RNG draw per path).
        double payoffTerm = (p.steps == 1) ? S : (sumS / p.steps);
        double payoff = std::max(payoffTerm - p.K, 0.0);
        sum += payoff;
        sumsq += payoff * payoff;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    double mean = sum / p.paths;
    double price = std::exp(-p.r * p.T) * mean;
    double variance = sumsq / p.paths - mean * mean;
    double stderrPrice = std::exp(-p.r * p.T) * std::sqrt(variance / p.paths);

    std::cout << "backend=serial paths=" << p.paths << " steps=" << p.steps
              << " price=" << price << " stderr=" << stderrPrice
              << " time_sec=" << elapsed << "\n";

    if (p.steps == 1) {
        double bs = blackScholesCall(p.S0, p.K, p.r, p.sigma, p.T);
        std::cout << "black_scholes_reference=" << bs << "\n";
    }
    return 0;
}
