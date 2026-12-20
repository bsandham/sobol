// Build unchanged against both revisions. Compare the hex values before timing ratios.
#include <simd_mc/simd_mc.hpp>
#include <sobol/path_net.hpp>
#include <chrono>
#include <cstdio>
#include <vector>

using namespace simd_mc::structured;
using Clock = std::chrono::steady_clock;
constexpr auto lms = sobol::Scramble::LinearMatrixShift;
constexpr int replicas = 32;

template<class Run>
void measure(const char* name, int size, int paths, int workers, Run run) {
    for (int i = -3; i < 15; ++i) {
        auto start = Clock::now();
        auto result = run(0x62dd5291ULL + i * 0x9e3779b97f4a7c15ULL);
        double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        if (i >= 0)
            std::printf("%s,%d,%d,%d,%d,%.3f,%a,%a\n", name, size, paths, workers,
                        i, us, result.first, result.second);
    }
}

void setup(unsigned dims, bool pack) {
    measure(pack ? "export" : "net", dims, 0, 1, [&](std::uint64_t key) {
        std::uint64_t check = 0;
        for (int r = 0; r < replicas; ++r) {
            sobol::PathNet net(dims, key + r, lms);
            if (pack) {
                const auto basis = net.packed_basis();
                asm volatile("" : : "g"(basis.data()) : "memory");
                check ^= basis.back().delta[31];
            } else {
                asm volatile("" : : "g"(&net) : "memory");
                check ^= sobol::PathNet::Cursor(net).words(dims - 1)[0];
            }
        }
        return std::pair{double(check >> 32), double(unsigned(check))};
    });
}

void price(int dates, int paths, int workers, sobol::Scramble mode) {
    Market market{{100, 100}, {.2, .2}, {0, 0}, {{1, .5}, {.5, 1}}, .05};
    std::vector<double> times;
    for (int i = 1; i <= dates; ++i) times.push_back(double(i) / dates);
    PhoenixTerms terms{.reference_spots = {100, 100}, .observation_times = times,
        .payment_times = times, .coupon_barriers = std::vector<double>(dates, .7),
        .coupon_rates = std::vector<double>(dates, .08 / dates),
        .autocall_barriers = std::vector<double>(dates, 1.0),
        .notional = 100, .downside_barrier = .6, .memory = true};
    measure(mode == lms ? "LMS" : "shift", dates, paths, workers, [&](std::uint64_t key) {
        auto quotes = simd::replicate(replicas, key, [&](std::uint64_t seed) {
            return simd::price_phoenix_net(market, {terms}, paths, seed, workers, mode);
        });
        return std::pair{quotes[0].mean, quotes[0].std_error};
    });
}

int main() {
    for (unsigned d : {8, 252, 1000}) {
        setup(d, false);
        setup(d, true);
    }
    price(4, 4096, 1, lms);
    price(12, 4096, 1, lms);
    price(126, 256, 1, lms);
    price(126, 256, 4, lms);
    price(126, 4096, 4, lms);
    price(126, 256, 4, sobol::Scramble::DigitalShift);
}
