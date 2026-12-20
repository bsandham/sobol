#pragma once
#include "path_net.hpp"
#include <algorithm>
#include <exception>
#include <span>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace sobol::detail {

// Each worker owns a disjoint slice. Never run user pricing callbacks here.
// Limit the team for short jobs and avoid creating nested teams.
template<class Prepare>
void prepare_nets(uint32_t dims, std::span<const uint64_t> seeds, int workers, Prepare prepare) {
    auto one = [&](std::size_t r) {
        prepare(r, PathNet(dims, seeds[r], Scramble::LinearMatrixShift));
    };
#ifdef _OPENMP
    const int threads = std::min({workers, omp_get_max_threads(), 4});
    if (threads > 1 && seeds.size() >= 4 && dims * seeds.size() >= 512 && !omp_in_parallel()) {
        std::vector<std::exception_ptr> errors(seeds.size());
#pragma omp parallel for schedule(static) num_threads(threads)
        for (std::size_t r = 0; r < seeds.size(); ++r) {
            try { one(r); }
            catch (...) { errors[r] = std::current_exception(); }
        }
        for (const auto& error : errors)
            if (error) std::rethrow_exception(error);
        return;
    }
#else
    (void)workers;
#endif
    for (std::size_t r = 0; r < seeds.size(); ++r) one(r);
}

// Keep restricted exports internal. Public packed_basis() always covers all IDs.
struct BatchExport {
    PathBasis* out;
    unsigned bits;

    void operator()(std::size_t r, const PathNet& net) const {
        net.write_basis(out + r * ((net.num_dims() + 1) / 2), bits);
    }
};

inline std::vector<PathBasis> packed_lms(uint32_t dims, std::span<const uint64_t> seeds,
                                         uint32_t last_id) {
    if (!dims || dims > sobol_data::NUM_DIMS)
        throw std::invalid_argument("path dimension out of range");
    const auto pairs = (dims + 1) / 2;
    if (seeds.size() > std::vector<PathBasis>().max_size() / pairs)
        throw std::length_error("too many Sobol bases");
    std::vector<PathBasis> result(seeds.size() * pairs);
    prepare_nets(dims, seeds, 4, BatchExport{result.data(), last_id < 65536 ? 16u : 32u});
    return result;
}

} // namespace sobol::detail
