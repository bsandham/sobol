#ifndef SIMD_MC_SOBOL_PATH_BASIS_HPP
#define SIMD_MC_SOBOL_PATH_BASIS_HPP

#include <cstdint>

namespace sobol {

/// Packed coordinates for two consecutive PathNet dimensions, lower dimension
/// in the low 32 bits. This transport type needs no SIMD or CUDA headers.
struct PathBasis {
    std::uint64_t shift;     ///< Packed coordinates at path zero.
    std::uint64_t delta[32]; ///< XOR delta for each binary path ID bit, least significant first.
};

} // namespace sobol

#endif
