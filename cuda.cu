// cuda.cu — GPU implementation.
//
// Design:
//  - A fixed-size grid of threads processes `paths` paths using a
//    grid-stride loop, so the same launch config works for 10K or 50M
//    paths without relaunching or resizing anything.
//  - Each thread gets its own curandState, seeded with a shared base seed
//    but a unique *sequence number* (its global thread id). curand
//    guarantees independent streams across sequence numbers, which is the
//    GPU equivalent of the per-thread mt19937_64 seeding used in the
//    OpenMP/MPI versions — same problem (parallel RNG), different tool.
//  - Reduction happens in two stages: each block reduces its threads'
//    partial sums in shared memory (log2(blockDim) steps, no divergence
//    after the first few iterations), then thread 0 of each block does one
//    atomicAdd into a single global accumulator. This avoids millions of
//    atomic operations (one per path) in favor of one per block.
//
// NOTE: atomicAdd on double requires compute capability >= 6.0 (Pascal or
// newer). On older GPUs, replace with a manual CAS-loop atomicAdd or copy
// per-block partial sums back to the host and reduce there instead.
//
// Build:  nvcc -O3 -arch=sm_70 -o cuda cuda.cu     (adjust -arch to your GPU)
// Run:    ./cuda --paths 5000000 --blocks 512 --tpb 256

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <curand_kernel.h>
#include "common.h"

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

__global__ void mcKernel(long long paths, int steps, double S0, double K,
                          double drift, double diffusion,
                          unsigned long long seed,
                          double* outSum, double* outSumsq) {
    extern __shared__ double sdata[];
    double* ssum = sdata;
    double* ssumsq = sdata + blockDim.x;

    int tid = threadIdx.x;
    long long gid = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    long long stride = (long long)blockDim.x * gridDim.x;

    curandState state;
    curand_init(seed, /*sequence=*/gid, /*offset=*/0, &state); // independent stream per thread

    double localSum = 0.0, localSumsq = 0.0;

    for (long long i = gid; i < paths; i += stride) {
        double S = S0;
        double sumS = 0.0;
        for (int s = 0; s < steps; ++s) {
            double z = curand_normal_double(&state);
            S *= exp(drift + diffusion * z);
            sumS += S;
        }
        double payoffTerm = (steps == 1) ? S : (sumS / steps);
        double payoff = payoffTerm - K;
        if (payoff < 0.0) payoff = 0.0;
        localSum += payoff;
        localSumsq += payoff * payoff;
    }

    ssum[tid] = localSum;
    ssumsq[tid] = localSumsq;
    __syncthreads();

    // Tree reduction within the block.
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            ssum[tid] += ssum[tid + offset];
            ssumsq[tid] += ssumsq[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(outSum, ssum[0]);
        atomicAdd(outSumsq, ssumsq[0]);
    }
}

int main(int argc, char** argv) {
    OptionParams p;
    parseArgs(argc, argv, p);

    int threadsPerBlock = 256;
    int blocks = 512;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--blocks" && i + 1 < argc) blocks = std::stoi(argv[++i]);
        else if (a == "--tpb" && i + 1 < argc) threadsPerBlock = std::stoi(argv[++i]);
    }

    const double dt = p.T / p.steps;
    const double drift = (p.r - 0.5 * p.sigma * p.sigma) * dt;
    const double diffusion = p.sigma * std::sqrt(dt);

    double *d_sum, *d_sumsq;
    CUDA_CHECK(cudaMalloc(&d_sum, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_sumsq, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_sum, 0, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_sumsq, 0, sizeof(double)));

    size_t shmem = 2 * threadsPerBlock * sizeof(double);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    mcKernel<<<blocks, threadsPerBlock, shmem>>>(p.paths, p.steps, p.S0, p.K,
                                                  drift, diffusion,
                                                  p.seed, d_sum, d_sumsq);
    CUDA_CHECK(cudaGetLastError());

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    double h_sum = 0.0, h_sumsq = 0.0;
    CUDA_CHECK(cudaMemcpy(&h_sum, d_sum, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_sumsq, d_sumsq, sizeof(double), cudaMemcpyDeviceToHost));

    double mean = h_sum / p.paths;
    double price = std::exp(-p.r * p.T) * mean;
    double variance = h_sumsq / p.paths - mean * mean;
    double stderrPrice = std::exp(-p.r * p.T) * std::sqrt(variance / p.paths);

    printf("backend=cuda blocks=%d tpb=%d paths=%lld steps=%d price=%f stderr=%f time_sec=%f\n",
           blocks, threadsPerBlock, p.paths, p.steps, price, stderrPrice, ms / 1000.0);

    if (p.steps == 1) {
        double bs = blackScholesCall(p.S0, p.K, p.r, p.sigma, p.T);
        printf("black_scholes_reference=%f\n", bs);
    }

    cudaFree(d_sum);
    cudaFree(d_sumsq);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 0;
}
