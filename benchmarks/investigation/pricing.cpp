#include <simd_mc/simd_mc.hpp>
#include <simd_mc/structured/engine_simd.hpp>
#include <chrono>
#include <cstdio>
#include <random>

using namespace simd_mc;
using namespace simd_mc::structured;

template<class F>
void measure(const char* name, int paths, int reps, F price) {
    std::mt19937_64 seeds(987654321);
    for (int i = -4; i < reps; ++i) {
        const auto seed = seeds();
        const auto start = std::chrono::steady_clock::now();
        const double value = price(seed);
        const auto end = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(end - start).count();
        if (i >= 0) std::printf("%s,%d,%d,%.4f,%.12f\n", name, paths, i, us, value);
    }
}

int main(int argc, char**) {
    const bool legacy = argc > 1;
    const Market market{{100,100}, {0.2,0.2}, {0,0}, {{1,0.5},{0.5,1}}, 0.05};
    const RainbowTerms call{.reference_spots = {100,100}, .maturity = 1, .payment_time = 1,
                            .strike = 1, .notional = 100, .best_of = true, .is_call = true};
    const PhoenixTerms phoenix{.reference_spots = {100,100},
        .observation_times = {0.25,0.5,0.75,1}, .payment_times = {0.25,0.5,0.75,1},
        .coupon_barriers = {0.7,0.7,0.7,0.7}, .coupon_rates = {0.02,0.02,0.02,0.02},
        .autocall_barriers = {1,1,1,1}, .notional = 100, .downside_barrier = 0.6, .memory = true};
    for (int n : {512,1024,2048,4096,8192,16384,32768}) {
        measure("rainbow", n, 512, [&](auto seed) {
#ifdef ENHANCED
            if (!legacy) return simd::price_rainbow_net(market, {call}, n, seed, 1)[0].mean;
#endif
            return simd::price_rainbow(market, {call}, n, seed, 1)[0].mean;
        });
        if (n != 1024 && n != 8192 && n != 32768) continue;
        measure("phoenix", n, 512, [&](auto seed) {
#ifdef ENHANCED
            if (!legacy) return simd::price_phoenix_net(market, {phoenix}, n, seed, 1)[0].mean;
#endif
            return simd::price_phoenix(market, {phoenix}, n, seed, 1)[0].mean;
        });
    }
    constexpr std::array quotes{BatchQuote{.barrier=80.f, .strike=100.f},
                                BatchQuote{.barrier=90.f, .strike=100.f}};
    measure("barrier", 8192, 256, [&](auto seed) {
        SimConfig config{.n_paths=8192, .n_steps=252, .n_threads=1, .seed=std::uint32_t(seed)};
#ifdef ENHANCED
        if (!legacy) return price_batch_paired(models::GBM{.volatility=.2f}, quotes, config).quotes[0].price;
#endif
        return price_batch(models::GBM{.volatility=.2f}, quotes, config).quotes[0].price;
    });
    measure("compact", 8192, 256, [&](auto seed) {
#ifdef ENHANCED
        if (!legacy) return simd::price_phoenix_array(market, {phoenix}, 8192, seed, 1)[0].mean;
#endif
        return simd::price_phoenix_compact(market, {phoenix}, 8192, seed, 1)[0].mean;
    });
#ifdef ENHANCED
    if (legacy) return 0;
    measure("lms", 8192, 256, [&](auto seed) {
        return simd::price_phoenix_net(market, {phoenix}, 8192, seed, 1,
                                        sobol::Scramble::LinearMatrixShift)[0].mean;
    });
    for (auto method : {simd::PathConstruction::BrownianBridge, simd::PathConstruction::PCA})
        measure(method == simd::PathConstruction::PCA ? "pca" : "bridge", 8192, 256, [&](auto seed) {
            return simd::price_phoenix_net(market, {phoenix}, 8192, seed, 1,
                                          sobol::Scramble::DigitalShift, method)[0].mean;
        });
    measure("replicates8", 8192, 128, [&](auto seed) {
        return simd::replicate(8, seed, [&](auto key) {
            return simd::price_rainbow_net(market, {call}, 1024, key, 1);
        })[0].mean;
    });
#endif
}
