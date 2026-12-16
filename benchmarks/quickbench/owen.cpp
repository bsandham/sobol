// 1,024 unrelated indices at a fixed seed. Preparation is outside the timed loop.
#include <sobol/owen_sampler.hpp>
#include <benchmark/benchmark.h>
#include <array>
#include <random>

template<bool prepared>
static void Owen(benchmark::State& state) {
    std::mt19937 rng(42);
    std::array<unsigned, 1024> indices;
    for (auto& id : indices) id = rng();

    const sobol::OwenSampler sample(0, 42);
    for (auto id : indices)
        if (!sobol::stdx::all_of(sample(id) == sobol::sample_owen(id, 0, 42)))
            return state.SkipWithError("Coordinate mismatch");

    for (auto _ : state)
        for (auto id : indices) {
            auto value = prepared ? sample(id) : sobol::sample_owen(id, 0, 42);
            benchmark::DoNotOptimize(value);
        }
}

BENCHMARK_TEMPLATE(Owen, false)->Name("Direct");
BENCHMARK_TEMPLATE(Owen, true)->Name("Prepared");
BENCHMARK_MAIN();
