#pragma once
// common.h
//
// Shared by every backend (serial, OpenMP, MPI, CUDA) so that the four
// implementations run the *exact same* financial model and CLI, and are
// therefore fairly comparable in the benchmarks.

#include <cmath>
#include <cstdint>
#include <string>
#include <stdexcept>

struct OptionParams {
    double S0 = 100.0;          // spot price
    double K = 100.0;           // strike price
    double r = 0.05;            // risk-free rate
    double sigma = 0.20;        // volatility
    double T = 1.0;             // time to maturity (years)
    long long paths = 1000000;  // number of Monte Carlo paths
    int steps = 1;              // 1 = terminal-price European call
                                 // >1 = path-dependent Asian call (average price)
    unsigned long long seed = 12345ULL;
};

// Closed-form Black-Scholes price for a European call. Only meaningful when
// steps == 1 (terminal-price payoff); used as a correctness check for the
// Monte Carlo estimate, not as part of the parallel workload itself.
inline double blackScholesCall(double S0, double K, double r, double sigma, double T) {
    double d1 = (std::log(S0 / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * std::sqrt(T));
    double d2 = d1 - sigma * std::sqrt(T);
    auto N = [](double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); };
    return S0 * N(d1) - K * std::exp(-r * T) * N(d2);
}

// Minimal shared CLI parser. Every backend accepts the same flags so the
// benchmark script can drive them uniformly:
//   --paths N --steps M --S0 x --K x --r x --sigma x --T x --seed n
// (OpenMP additionally accepts --threads, CUDA additionally accepts
// --blocks/--tpb; those are parsed separately in their own main()).
inline void parseArgs(int argc, char** argv, OptionParams& p) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return std::string(argv[++i]);
        };
        if (a == "--paths")      p.paths = std::stoll(next());
        else if (a == "--steps") p.steps = std::stoi(next());
        else if (a == "--S0")    p.S0 = std::stod(next());
        else if (a == "--K")     p.K = std::stod(next());
        else if (a == "--r")     p.r = std::stod(next());
        else if (a == "--sigma") p.sigma = std::stod(next());
        else if (a == "--T")     p.T = std::stod(next());
        else if (a == "--seed")  p.seed = std::stoull(next());
        // unknown flags (e.g. --threads, --blocks, --tpb) are left for the
        // caller to parse; we just skip silently here.
    }
}
