// bw_roofline.cu — measure the achievable streaming-read bandwidth on the
// authorized target GPU (spec §20 "profile actual runtime execution").
//
// MoE batch-1 decode is a memory-bandwidth problem: every generated token
// streams the active expert weights (MXFP4), the shared/dense weights, and the
// Q8_0 KV cache through the SMs, while doing almost no arithmetic per byte.
// So the honest upper bound on decode throughput is
//
//     tok/s_max = achievable_stream_read_GB/s / bytes_read_per_token_GB
//
// This program measures the numerator. A plain cudaMemcpy is not the right
// number (it can use copy engines and different access patterns); this is a
// read-only, grid-stride kernel over float4, which is what a quantized
// mat-vec kernel actually does.
//
// Build (only toolkit with SM70 support on this host):
//   /home/dev/cuda-12.6/bin/nvcc -arch=sm_70 -O3 -o bench/bw_roofline \
//       bench/bw_roofline.cu
//
// Run:
//   CUDA_VISIBLE_DEVICES=GPU-01f138bb-3413-fd91-10c9-b91001ac6d70 \
//       ./bench/bw_roofline [GiB] [iters]

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

__global__ void stream_read_kernel(const float4 * __restrict__ data,
                                   const size_t n4,
                                   float * __restrict__ sink) {
    const size_t stride = (size_t) blockDim.x * gridDim.x;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const float4 v = __ldg(&data[i]);
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }

    // Prevent the reads from being optimised away without adding a store per
    // element (a store would change the measured pattern).
    if (acc.x == 1234.5678f && acc.y == 8765.4321f) {
        sink[0] = acc.x + acc.y + acc.z + acc.w;
    }
}

static void check(cudaError_t e, const char * what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "FATAL: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

int main(int argc, char ** argv) {
    const size_t gib  = (argc > 1) ? (size_t) std::atoll(argv[1]) : 6;
    const int    iter = (argc > 2) ? std::atoi(argv[2]) : 5;

    int dev = 0;
    check(cudaGetDevice(&dev), "cudaGetDevice");

    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");

    std::printf("device        : %s\n", prop.name);
    std::printf("compute cap   : %d.%d\n", prop.major, prop.minor);
    std::printf("memory clock  : %.0f MHz\n", prop.memoryClockRate / 1000.0);
    std::printf("memory bus    : %d bit\n", prop.memoryBusWidth);
    std::printf("SMs           : %d\n", prop.multiProcessorCount);
    // Vendor-declared peak for reference; the measurement below is what counts.
    std::printf("theoretical   : %.1f GB/s\n",
                2.0 * prop.memoryClockRate * 1e3 * (prop.memoryBusWidth / 8) / 1e9);

    const size_t bytes = gib * 1024ULL * 1024ULL * 1024ULL;
    const size_t n4    = bytes / sizeof(float4);

    float4 * data = nullptr;
    float  * sink = nullptr;
    check(cudaMalloc(&data, bytes), "cudaMalloc");
    check(cudaMalloc(&sink, sizeof(float)), "cudaMalloc sink");
    check(cudaMemset(data, 0, bytes), "cudaMemset");

    const int threads = 256;
    const int blocks  = prop.multiProcessorCount * 8;

    // Warm-up: first touch of freshly allocated memory is not steady-state.
    stream_read_kernel<<<blocks, threads>>>(data, n4, sink);
    check(cudaDeviceSynchronize(), "warmup");

    cudaEvent_t a, b;
    check(cudaEventCreate(&a), "event");
    check(cudaEventCreate(&b), "event");

    double best = 0.0, sum = 0.0;
    for (int i = 0; i < iter; ++i) {
        check(cudaEventRecord(a), "record");
        stream_read_kernel<<<blocks, threads>>>(data, n4, sink);
        check(cudaEventRecord(b), "record");
        check(cudaEventSynchronize(b), "sync");

        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, a, b), "elapsed");
        const double gbs = (double) bytes / (ms * 1e6);
        if (gbs > best) best = gbs;
        sum += gbs;
        std::printf("iter %d       : %8.3f ms   %7.1f GB/s\n", i, ms, gbs);
    }

    std::printf("\nread size     : %zu GiB\n", gib);
    std::printf("mean          : %.1f GB/s\n", sum / iter);
    std::printf("best          : %.1f GB/s  <-- roofline numerator\n", best);

    check(cudaFree(data), "free");
    check(cudaFree(sink), "free");
    return 0;
}
