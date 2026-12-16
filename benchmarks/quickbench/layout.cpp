// Change the dimension count to see the cost of padding the last SIMD vector.
#include <sobol/sobol.hpp>
#include <benchmark/benchmark.h>
#include <vector>

template<bool packed>
static void Layout(benchmark::State& state) {
    sobol::Generator<> gen(state.range(0), 42);
    constexpr unsigned points = 4096;
    std::vector<float> out(points * (packed ? gen.num_dims() : gen.padded_dims()));
    benchmark::DoNotOptimize(out.data());
    for (auto _ : state) {
        gen.reset();
        if (packed) gen.generate_packed(points, out.data());
        else gen.generate(points, out.data());
        benchmark::ClobberMemory();
    }
}

BENCHMARK_TEMPLATE(Layout, false)->Name("Padded")->Arg(2)->Arg(7)->Arg(8)->Arg(9);
BENCHMARK_TEMPLATE(Layout, true)->Name("Packed")->Arg(2)->Arg(7)->Arg(8)->Arg(9);
BENCHMARK_MAIN();
