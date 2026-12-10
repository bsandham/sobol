#include "sobol/sobol.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

using namespace sobol;

struct BenchResult {
    double median_ms;
    double stddev_ms;
    double msamples_per_s;
};

template <typename F>
static BenchResult run_bench(uint32_t reps, double work_samples, F&& fn) {
    // Warmup
    for (uint32_t i = 0; i < 2; ++i) fn();
    std::vector<double> times;
    times.reserve(reps);
    for (uint32_t i = 0; i < reps; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    const double median = times[reps / 2];
    const double mean =
        std::accumulate(times.begin(), times.end(), 0.0) / reps;
    double var = 0;
    for (double t : times) var += (t - mean) * (t - mean);
    const double sd = std::sqrt(var / reps);
    return { median, sd, work_samples / (median * 1000.0) };
}

static void print_row(const char* label, BenchResult r,
    uint32_t npoints, uint32_t dims) {
    std::printf("  %-28s %7.2f ms  (+/- %5.2f)  %9.1f Msamples/s"
        "   [%u pts x %u dims]\n",
        label, r.median_ms, r.stddev_ms, r.msamples_per_s,
        npoints, dims);
}

template <Scramble Mode>
static BenchResult bench_generator(uint32_t dims, uint32_t n_points,
    uint32_t reps) {
    Generator<Mode> gen(dims, Mode == Scramble::None ? 0u : 42u);
    std::vector<float> pt(gen.padded_dims());
    volatile float sink = 0;
    auto fn = [&]() {
        gen.reset();
        for (uint32_t i = 0; i < n_points; ++i) gen.next(pt.data());
        sink += pt[0];
        };
    (void)sink;
    return run_bench(reps, double(n_points) * dims, fn);
}

static BenchResult bench_mt19937(uint32_t dims, uint32_t n_points,
    uint32_t reps) {
    std::mt19937 rng(12345);
    std::vector<float> pt(dims);
    volatile float sink = 0;
    auto fn = [&]() {
        for (uint32_t i = 0; i < n_points; ++i)
            for (uint32_t d = 0; d < dims; ++d)
                pt[d] = float(rng()) * (1.0f / 4294967296.0f);
        sink += pt[0];
        };
    (void)sink;
    return run_bench(reps, double(n_points) * dims, fn);
}

static BenchResult bench_owen_batch(uint32_t dims, uint32_t n_points, uint32_t reps, bool packed) {
    Generator<> gen(dims, 42);
    std::vector<float> points(std::size_t(n_points) * (packed ? dims : gen.padded_dims()));
    return run_bench(reps, double(n_points) * dims, [&] {
        gen.reset();
        if (packed)
            gen.generate_packed(n_points, points.data());
        else
            gen.generate(n_points, points.data());
        asm volatile("" : : "r"(points.data()) : "memory");
    });
}

static BenchResult bench_random_access_free_fn(uint32_t n_points,
    uint32_t reps) {
    volatile float sink = 0;
    auto fn = [&]() {
        alignas(64) float tmp[W];
        for (uint32_t i = 0; i < n_points; ++i) {
            FloatV v = sample_owen(i, 0, 42);
            v.copy_to(tmp, stdx::element_aligned);
            sink += tmp[0];
        }
        };
    (void)sink;
    return run_bench(reps, double(n_points) * W, fn);
}

int main(int, char**) {
    std::printf("Sobol benchmark  (SIMD width W = %zu)\n", W);
#if defined(__AVX512F__)
    std::printf("ISA: AVX-512\n");
#elif defined(__AVX2__)
    std::printf("ISA: AVX2\n");
#elif defined(__ARM_NEON)
    std::printf("ISA: NEON\n");
#else
    std::printf("ISA: scalar or SSE\n");
#endif
    std::printf("Reporting median of N runs, +/- population stddev.\n");

    {
        constexpr uint32_t N = 1u << 17, D = 252, REPS = 7;
        std::printf("\n[throughput by scramble mode, D=%u]\n", D);
        print_row("None",
            bench_generator<Scramble::None>(D, N, REPS), N, D);
        print_row("DigitalShift",
            bench_generator<Scramble::DigitalShift>(D, N, REPS), N, D);
        print_row("Owen",
            bench_generator<Scramble::Owen>(D, N, REPS), N, D);
        print_row("mt19937 (scalar baseline)",
            bench_mt19937(D, N, REPS), N, D);
    }

    {
        constexpr uint32_t N = 1u << 15, REPS = 5;
        std::printf("\n[Owen throughput vs dim count]\n");
        for (uint32_t D : {8u, 32u, 128u, 512u, 1000u})
            print_row("Owen",
                bench_generator<Scramble::Owen>(D, N, REPS), N, D);
    }

    {
        constexpr uint32_t N = 1u << 15, REPS = 7;
        std::printf("\n[buffered Owen throughput by output layout]\n");
        for (uint32_t D : {1u, 2u, 3u, 4u, 8u, 9u, 16u, 17u, 64u, 120u}) {
            print_row("Owen padded", bench_owen_batch(D, N, REPS, false), N, D);
            print_row("Owen packed", bench_owen_batch(D, N, REPS, true), N, D);
        }
    }

    {
        constexpr uint32_t N = 1u << 17, REPS = 5;
        std::printf("\n[random-access free function "
            "(one SIMD vector per call)]\n");
        print_row("sample_owen (W dims)",
            bench_random_access_free_fn(N, REPS), N, uint32_t(W));
    }

    return 0;
}
