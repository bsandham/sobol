// Standalone-use check: this TU includes only the transport header, so it
// proves <sobol/path_basis.hpp> needs no SIMD (or other sobol) headers.
// It is compiled into test_sobol but defines nothing and is not installed.
#include "sobol/path_basis.hpp"

#include <cstdint>
#include <type_traits>

static_assert(std::is_trivially_copyable_v<sobol::PathBasis>);
static_assert(sizeof(sobol::PathBasis) == 33 * sizeof(std::uint64_t));
static_assert(alignof(sobol::PathBasis) == alignof(std::uint64_t));
