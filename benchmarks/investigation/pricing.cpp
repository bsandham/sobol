#include <simd_mc/simd_mc.hpp>
#include <simd_mc/structured/engine_simd.hpp>
#include <chrono>
#include <cstdio>
#include <random>

using namespace simd_mc;
using namespace simd_mc::structured;

#ifdef CHECK_NET
// Compare each lane with random access, including 256-path group boundaries.
void check_net() {
    constexpr std::uint64_t seed = 0x0123456789abcdef;
    for (unsigned first = 0; first < 32768; first += 256) {
        simd::detail_simd::PathNet<8> net(seed, first);
        for (unsigned i = first; i < first + 256; i += 8) {
            if (i != first) net.advance(i);
            for (unsigned lane = 0; lane < 8; ++lane) {
                const auto point = ::sobol::gray_accumulate(i + lane, 0);
                for (unsigned d = 0; d < 8; ++d) {
                    const auto pair = simd_mc::structured::detail::mix(
                        simd_mc::structured::detail::mix(seed) + d/2);
                    const auto shift = std::uint32_t(pair >> (32 * (d % 2)));
                    if ((point[d] ^ shift) != (net.base[d] ^ net.offsets[d][lane]))
                        throw std::runtime_error("path coordinate mismatch");
                }
            }
        }
    }
}
#endif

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

int main() {
#ifdef CHECK_NET
    check_net();
#endif
    const Market market{{100,100}, {0.2,0.2}, {0,0}, {{1,0.5},{0.5,1}}, 0.05};
    const RainbowTerms call{.reference_spots = {100,100}, .maturity = 1, .payment_time = 1,
                            .strike = 1, .notional = 100, .best_of = true, .is_call = true};
    const PhoenixTerms phoenix{.reference_spots = {100,100},
        .observation_times = {0.25,0.5,0.75,1}, .payment_times = {0.25,0.5,0.75,1},
        .coupon_barriers = {0.7,0.7,0.7,0.7}, .coupon_rates = {0.02,0.02,0.02,0.02},
        .autocall_barriers = {1,1,1,1}, .notional = 100, .downside_barrier = 0.6, .memory = true};
    for (int n : {1024,8192,32768}) {
        measure("rainbow", n, 512, [&](auto seed) {
            return simd::price_rainbow(market, {call}, n, seed, 1)[0].mean;
        });
        measure("phoenix", n, 512, [&](auto seed) {
            return simd::price_phoenix(market, {phoenix}, n, seed, 1)[0].mean;
        });
    }
    constexpr std::array quotes{BatchQuote{.barrier=80.f, .strike=100.f},
                                BatchQuote{.barrier=90.f, .strike=100.f}};
    measure("barrier", 8192, 256, [&](auto seed) {
        SimConfig config{.n_paths=8192, .n_steps=252, .n_threads=1, .seed=std::uint32_t(seed)};
        return price_batch(models::GBM{.volatility=.2f}, quotes, config).quotes[0].price;
    });
}
