#pragma once
#include "sobol.hpp"
#include <stdexcept>

namespace sobol {

/// Random access for many indices at the same W dimensions and seed.
/// The four tables occupy 1024 SIMD vectors. Share a const sampler across workers.
class OwenSampler {
    std::array<std::array<UIntV, 256>, 4> tables_;
    UIntV seeds_;

public:
    OwenSampler(uint32_t dim_start, uint32_t seed) {
        if (dim_start > sobol_data::NUM_DIMS - W)
            throw std::invalid_argument("Owen dimension block out of range");
        seeds_ = derive_seeds(UIntV(seed), make_iota(dim_start));
        const auto direction = [dim_start](unsigned bit) {
            return UIntV(detail::reversed_directions[bit].data() + dim_start,
                         stdx::element_aligned);
        };
        // Gray(n) = n XOR (n >> 1). Bit b of the original index toggles
        // directions b and b-1, including across byte boundaries.
        for (unsigned byte = 0; byte < tables_.size(); ++byte) {
            auto& table = tables_[byte];
            table[0] = UIntV(0u);
            for (unsigned bit = 0; bit < 8; ++bit) {
                const unsigned b = 8 * byte + bit;
                UIntV delta = direction(b);
                if (b) delta ^= direction(b - 1);
                const unsigned half = 1u << bit;
                for (unsigned i = 0; i < half; ++i)
                    table[half + i] = table[i] ^ delta;
            }
        }
    }

    /// Same coordinates as sample_owen(n, dim_start, seed).
    FloatV operator()(uint32_t n) const noexcept {
        const UIntV reversed = tables_[0][n & 255u] ^ tables_[1][(n >> 8) & 255u]
                             ^ tables_[2][(n >> 16) & 255u] ^ tables_[3][n >> 24];
        return uint_to_float01(reverse_bits(lk_hash(reversed, seeds_)));
    }
};

} // namespace sobol
