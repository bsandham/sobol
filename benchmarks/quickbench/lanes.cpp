// Write the same W coordinates for each of 1,024 points in both runs.
#include <sobol/sobol.hpp>
#include <benchmark/benchmark.h>
#include <array>
#include <random>

template<bool simd>
static void Coordinates(benchmark::State& state) {
    std::mt19937 rng(42);
    std::array<unsigned, 1024> indices;
    for (auto& id : indices) id = rng();
    std::array<float, sobol::W> out;
    benchmark::DoNotOptimize(out.data());

    for (auto _ : state)
        for (auto id : indices) {
            if (simd)
                sobol::sample_raw(id, 0).copy_to(out.data(), sobol::stdx::element_aligned);
            else
                for (unsigned d = 0; d < out.size(); ++d)
                    out[d] = sobol::scalar_sample(id, d);
            benchmark::ClobberMemory();
        }
}

BENCHMARK_TEMPLATE(Coordinates, false)->Name("Scalar");
BENCHMARK_TEMPLATE(Coordinates, true)->Name("SIMD");
BENCHMARK_MAIN();
