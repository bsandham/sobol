// Generation after setup. Linear matrix scrambling prepares directions at construction.
#include <sobol/sobol.hpp>
#include <benchmark/benchmark.h>
#include <vector>

template<sobol::Scramble mode>
static void Generate(benchmark::State& state) {
    sobol::Generator<mode> gen(state.range(0), 42);
    constexpr unsigned points = 4096;
    std::vector<float> out(points * gen.num_dims());
    benchmark::DoNotOptimize(out.data());
    for (auto _ : state) {
        gen.reset();
        gen.generate_packed(points, out.data());
        benchmark::ClobberMemory();
    }
}

BENCHMARK_TEMPLATE(Generate, sobol::Scramble::DigitalShift)->Name("Digital shift")->Arg(8)->Arg(32);
BENCHMARK_TEMPLATE(Generate, sobol::Scramble::LinearMatrixShift)->Name("LMS")->Arg(8)->Arg(32);
BENCHMARK_TEMPLATE(Generate, sobol::Scramble::Owen)->Name("Owen")->Arg(8)->Arg(32);
BENCHMARK_MAIN();
