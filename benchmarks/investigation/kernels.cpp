// Same public API workload for both header revisions.
#include <sobol/sobol.hpp>
#if __has_include(<sobol/owen_sampler.hpp>)
#include <sobol/owen_sampler.hpp>
#endif
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>

using namespace sobol;
using namespace std::chrono;

template<class F>
void measure(const char* name, unsigned dims, unsigned count, F fn) {
    for (int trial = -2; trial < 17; ++trial) {
        const auto start = steady_clock::now();
        fn();
        const double ns = duration<double, std::nano>(steady_clock::now() - start).count();
        if (trial >= 0) std::printf("%s,%u,%.6f\n", name, dims, ns/(count*dims));
    }
}

int main() {
    constexpr unsigned n = 65536;
    std::mt19937 rng(711);
    std::vector<uint32_t> indices(n);
    for (auto& i : indices) i = rng();
    std::vector<float> points(n*W);
    measure("sample_owen", W, n, [&] {
        for (unsigned i = 0; i < n; ++i)
            sample_owen(indices[i], 0, 42).copy_to(points.data()+i*W, stdx::element_aligned);
        asm volatile("" : : "r"(points.data()) : "memory");
    });
#if __has_include(<sobol/owen_sampler.hpp>)
    measure("prepared_owen", W, n, [&] {
        const OwenSampler sample(0, 42);
        for (unsigned i = 0; i < n; ++i)
            sample(indices[i]).copy_to(points.data()+i*W, stdx::element_aligned);
        asm volatile("" : : "r"(points.data()) : "memory");
    });
#endif
    for (unsigned dims : {8u, 64u, 256u}) {
        constexpr unsigned tile = 64;
        const unsigned count = (1 << 23)/dims;
        std::vector<float> buffer(tile*((dims+W-1)/W)*W);
        Generator<Scramble::DigitalShift> shifted(dims, 42);
        measure("shift", dims, count, [&] {
            for (unsigned i = 0; i < count; i += tile) {
                shifted.generate(tile, buffer.data());
                asm volatile("" : : "r"(buffer.data()) : "memory");
            }
        });
        Generator<> owen(dims, 42);
        measure("stream", dims, count, [&] {
            owen.reset();
            owen.generate_stream(count, [](const float* row) {
                asm volatile("" : : "r"(row) : "memory");
            });
        });
    }
}
