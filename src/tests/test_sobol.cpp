#include "sobol/sobol.hpp"

#include <cstdio>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>

using namespace sobol;

static int g_pass = 0, g_fail = 0;

#define CHECK(cond, ...) do { \
    if (!(cond)) { printf("  FAIL: "); printf(__VA_ARGS__); printf("\n"); ++g_fail; } \
    else { ++g_pass; } \
} while(0)

static void test_joe_kuo_reference() {
    printf("Test 1: Joe-Kuo reference (10 points, 3 dims)\n");
    const double expected[][3] = {
        {0.0, 0.0, 0.0}, {0.5, 0.5, 0.5}, {0.75, 0.25, 0.25},
        {0.25, 0.75, 0.75}, {0.375, 0.375, 0.625}, {0.875, 0.875, 0.125},
        {0.625, 0.125, 0.875}, {0.125, 0.625, 0.375},
        {0.1875, 0.3125, 0.9375}, {0.6875, 0.8125, 0.4375},
    };
    Generator<Scramble::None> gen(3);
    std::vector<float> pt(gen.padded_dims());
    for (int i = 0; i < 10; ++i) {
        gen.next(pt.data());
        for (int d = 0; d < 3; ++d)
            CHECK(std::abs(pt[d] - expected[i][d]) < 1e-6,
                  "point %d dim %d: got %.8f expected %.8f", i, d+1, pt[d], expected[i][d]);
    }
}

static void test_streaming_vs_scalar() {
    printf("Test 2: Streaming matches scalar random-access\n");
    Generator<Scramble::None> gen(3);
    std::vector<float> pt(gen.padded_dims());
    for (uint32_t n = 0; n < 200; ++n) {
        gen.next(pt.data());
        for (uint32_t d = 0; d < 3; ++d)
            CHECK(std::abs(pt[d] - scalar_sample(n, d)) < 1e-6,
                  "n=%u d=%u: stream=%.8f scalar=%.8f", n, d, pt[d], scalar_sample(n, d));
    }
}

static void test_simd_random_access() {
    printf("Test 3: SIMD random-access matches scalar\n");
    alignas(64) float buf[W];
    for (uint32_t n = 0; n < 100; ++n) {
        FloatV v = sample_raw(n, 0);
        v.copy_to(buf, stdx::element_aligned);
        for (std::size_t j = 0; j < std::min(W, std::size_t(5)); ++j)
            CHECK(std::abs(buf[j] - scalar_sample(n, static_cast<uint32_t>(j))) < 1e-6,
                  "n=%u dim=%zu: simd=%.8f scalar=%.8f",
                  n, j, buf[j], scalar_sample(n, static_cast<uint32_t>(j)));
    }
}

static void test_skip_to() {
    printf("Test 4: skip_to matches sequential\n");
    Generator<Scramble::None> gen1(16);
    Generator<Scramble::None> gen2(16);
    std::vector<float> pt1(gen1.padded_dims()), pt2(gen2.padded_dims());
    for (uint32_t i = 0; i < 50; ++i) gen1.next(pt1.data());
    gen2.skip_to(50);
    for (uint32_t i = 0; i < 20; ++i) {
        gen1.next(pt1.data());
        gen2.next(pt2.data());
        for (uint32_t d = 0; d < 16; ++d)
            CHECK(std::abs(pt1[d] - pt2[d]) < 1e-7,
                  "i=%u d=%u: seq=%.8f skip=%.8f", i+50, d, pt1[d], pt2[d]);
    }
}

static void test_owen_uniformity() {
    printf("Test 5: Owen scrambling uniformity\n");
    constexpr uint32_t N = 1u << 14;
    Generator<Scramble::Owen> gen(8, 42);
    std::vector<float> pt(gen.padded_dims());
    double sum[8] = {};
    for (uint32_t i = 0; i < N; ++i) {
        gen.next(pt.data());
        for (uint32_t d = 0; d < 8; ++d) {
            sum[d] += pt[d];
            CHECK(pt[d] >= 0.0f && pt[d] < 1.0f,
                  "i=%u d=%u: val=%.8f out of range", i, d, pt[d]);
        }
    }
    for (uint32_t d = 0; d < 8; ++d)
        CHECK(std::abs(sum[d] / N - 0.5) < 0.01,
              "dim %u: mean=%.6f", d, sum[d] / N);
}

static void test_owen_seed_independence() {
    printf("Test 6: Different seeds produce different sequences\n");
    Generator<Scramble::Owen> gen1(8, 100), gen2(8, 200);
    std::vector<float> pt1(gen1.padded_dims()), pt2(gen2.padded_dims());
    gen1.next(pt1.data()); gen2.next(pt2.data()); // skip index 0
    gen1.next(pt1.data()); gen2.next(pt2.data());
    bool differ = false;
    for (uint32_t d = 0; d < 8; ++d)
        if (std::abs(pt1[d] - pt2[d]) > 1e-7) differ = true;
    CHECK(differ, "seed 100 vs 200 should differ at index 1");
}

static void test_digital_shift_uniformity() {
    printf("Test 7: Digital shift uniformity\n");
    constexpr uint32_t N = 1u << 14;
    Generator<Scramble::DigitalShift> gen(8, 77);
    std::vector<float> pt(gen.padded_dims());
    double sum[8] = {};
    for (uint32_t i = 0; i < N; ++i) {
        gen.next(pt.data());
        for (uint32_t d = 0; d < 8; ++d) sum[d] += pt[d];
    }
    for (uint32_t d = 0; d < 8; ++d)
        CHECK(std::abs(sum[d] / N - 0.5) < 0.01, "dim %u: mean=%.6f", d, sum[d] / N);
}

static void test_1000_dims() {
    printf("Test 8: 1000 dimensions, range [0,1)\n");
    Generator<Scramble::Owen> gen(1000, 12345);
    std::vector<float> pt(gen.padded_dims());
    for (uint32_t i = 0; i < 1024; ++i) {
        gen.next(pt.data());
        for (uint32_t d = 0; d < 1000; ++d)
            CHECK(pt[d] >= 0.0f && pt[d] < 1.0f,
                  "i=%u d=%u: val=%.8f", i, d, pt[d]);
    }
}

static void test_batch_matches_sequential() {
    printf("Test 9: batch generate matches sequential\n");
    constexpr uint32_t N = 64, D = 16;
    Generator<Scramble::Owen> gen1(D, 42), gen2(D, 42);
    std::size_t stride = gen1.padded_dims();
    std::vector<float> seq(stride), batch(N * stride);
    gen2.generate(N, batch.data());
    for (uint32_t i = 0; i < N; ++i) {
        gen1.next(seq.data());
        for (uint32_t d = 0; d < D; ++d)
            CHECK(std::abs(seq[d] - batch[i * stride + d]) < 1e-7,
                  "i=%u d=%u", i, d);
    }
}

static void test_owen_random_access_matches_streaming() {
    printf("Test 10: Owen streaming matches Owen random-access\n");
    Generator<Scramble::Owen> gen(static_cast<uint32_t>(W), 42);
    std::vector<float> pt(gen.padded_dims());
    alignas(64) float ra[W];
    for (uint32_t n = 0; n < 100; ++n) {
        gen.next(pt.data());
        FloatV v = sample_owen(n, 0, 42);
        v.copy_to(ra, stdx::element_aligned);
        for (std::size_t d = 0; d < W; ++d)
            CHECK(std::abs(pt[d] - ra[d]) < 1e-6,
                  "n=%u d=%zu: stream=%.8f ra=%.8f", n, d, pt[d], ra[d]);
    }
}

template <Scramble Mode>
static double bench_one(const char* label, uint32_t dims, uint32_t n_points) {
    Generator<Mode> gen(dims, Mode == Scramble::None ? 0u : 42u);
    std::vector<float> pt(gen.padded_dims());
    // warm up
    for (uint32_t i = 0; i < 1024; ++i) gen.next(pt.data());
    gen.reset();

    auto t0 = std::chrono::high_resolution_clock::now();
    for (uint32_t i = 0; i < n_points; ++i) gen.next(pt.data());
    auto t1 = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double msamples = double(n_points) * dims / (ms * 1000.0);
    printf("  %-14s %7.1f ms  %8.1f Msamples/s  (%u pts x %u dims)\n",
           label, ms, msamples, n_points, dims);
    return msamples;
}

static void bench_throughput() {
    printf("\nBenchmark: throughput (SIMD width = %zu)\n", W);
    constexpr uint32_t N = 1u << 17;
    bench_one<Scramble::None>("None:", 252, N);
    bench_one<Scramble::DigitalShift>("DigitalShift:", 252, N);
    bench_one<Scramble::Owen>("Owen:", 252, N);

    printf("\n  1000 dimensions:\n");
    constexpr uint32_t N2 = 1u << 15;
    bench_one<Scramble::None>("None:", 1000, N2);
    bench_one<Scramble::Owen>("Owen:", 1000, N2);
}

int main() {
    printf("Sobol Generator Tests (W = %zu)\n\n", W);
    test_joe_kuo_reference();
    test_streaming_vs_scalar();
    test_simd_random_access();
    test_skip_to();
    test_owen_uniformity();
    test_owen_seed_independence();
    test_digital_shift_uniformity();
    test_1000_dims();
    test_batch_matches_sequential();
    test_owen_random_access_matches_streaming();
    bench_throughput();
    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail > 0 ? 1 : 0;
}
