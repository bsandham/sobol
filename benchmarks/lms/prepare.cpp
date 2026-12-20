// Time the host portion of cuda_mc::Engine::replicated without a GPU.
// Reproduce the original append loop if the installed engine predates batching.
#include <cuda_mc/prepare.hpp>
#include <chrono>
#include <cstdio>
#include <vector>

template<class Seeds>
auto prepare(const Seeds& seeds, unsigned last) {
    using cuda_mc::detail::prepare;
    if constexpr (requires { prepare(252, seeds.data(), seeds.size(), last); }) {
        return prepare(252, seeds.data(), seeds.size(), last);
    } else {
        auto host = prepare(252, seeds[0]);
        host.reserve(host.size() * seeds.size());
        for (unsigned i = 1; i < seeds.size(); ++i) {
            auto basis = prepare(252, seeds[i]);
            host.insert(host.end(), basis.begin(), basis.end());
        }
        return host;
    }
}

int main() {
    using Clock = std::chrono::steady_clock;
    std::vector<std::uint64_t> seeds(32);
    for (unsigned paths : {4096, 131072}) {
        for (int i = -3; i < 25; ++i) {
            for (int r = 0; r < 32; ++r)
                seeds[r] = 0x62dd5291ULL + (i * 32 + r) * 0x9e3779b97f4a7c15ULL;
            auto start = Clock::now();
            const auto basis = prepare(seeds, paths - 1);
            double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
            if (basis.size() != 32 * 126) return 1;
            std::uint64_t digest = 0;
            for (const auto& entry : basis) {
                digest = (digest ^ entry.shift) * 1099511628211ULL;
                for (unsigned j = 0; j < (paths <= 65536 ? 16u : 32u); ++j)
                    digest = (digest ^ entry.delta[j]) * 1099511628211ULL;
            }
            if (i >= 0)
                std::printf("%u,%d,%.3f,%llu\n", paths, i, us, static_cast<unsigned long long>(digest));
        }
    }
}
