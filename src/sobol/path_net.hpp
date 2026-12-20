#pragma once
#include "path_basis.hpp"
#include "sobol.hpp"
#include <stdexcept>

namespace sobol {

namespace detail { struct BatchExport; }

/// Immutable randomised net for path-parallel Monte Carlo. Share one net
/// across workers. Each cursor owns its position and borrows the net.
/// The 64-bit shift schedule is distinct from Generator's legacy DigitalShift.
class PathNet {
    static_assert(std::has_single_bit(W) && W >= 2);
    static constexpr auto edge = std::countr_zero(W) - 1;

    const uint32_t* row(unsigned bit) const noexcept {
        return linear_ ? linear_->row(bit) : sobol_data::DIRECTIONS_T[bit];
    }

    uint32_t stride_;
    std::shared_ptr<detail::LinearDirections> linear_;
    std::vector<uint32_t> shifts_;
    std::vector<UIntV> offsets_;

public:
    explicit PathNet(uint32_t dims, uint64_t seed, Scramble mode = Scramble::DigitalShift) {
        if (!dims || dims > sobol_data::NUM_DIMS)
            throw std::invalid_argument("path dimension out of range");
        if (mode != Scramble::DigitalShift && mode != Scramble::LinearMatrixShift &&
            mode != Scramble::None)
            throw std::invalid_argument("path net supports plain, digital shift or LMS");
        stride_ = uint32_t((dims + W - 1) / W * W);
        const auto key = detail::mix64(seed);
        if (mode == Scramble::LinearMatrixShift)
            linear_ = std::make_shared<detail::LinearDirections>(dims, stride_, key, 0u);
        shifts_.resize(stride_);
        offsets_.reserve(dims);
        for (uint32_t d = 0; d < dims; ++d) {
            if (mode != Scramble::None) shifts_[d] = detail::shift_word(key, d);
            // Gray(b + lane) = Gray(b) XOR Gray(lane) for aligned b.
            offsets_.emplace_back([&](auto lane) {
                uint32_t word = 0;
                for (unsigned g = lane ^ (lane >> 1); g; g &= g - 1)
                    word ^= row(std::countr_zero(g))[d];
                return word;
            });
        }
    }

    uint32_t num_dims() const noexcept { return uint32_t(offsets_.size()); }

    /// Export an independent copy of the binary-index basis for random access.
    /// XOR shift with delta[b] for every set bit b of the 32-bit path ID.
    /// An unpaired final dimension has zero in the high half of every word.
    [[nodiscard]] std::vector<PathBasis> packed_basis() const {
        std::vector<PathBasis> result((num_dims() + 1) / 2);
        write_basis(result.data(), 32);
        return result;
    }

private:
    friend struct detail::BatchExport;

    void write_basis(PathBasis* result, unsigned bits) const noexcept {
        const auto dims = num_dims();
        std::array<const uint32_t*, 32> directions;
        for (unsigned b = 0; b < bits; ++b) directions[b] = row(b);
        for (uint32_t d = 0; d < dims; d += 2) {
            auto pack = [d, dims](const uint32_t* words) {
                const uint64_t hi = d + 1 < dims ? words[d + 1] : 0;
                return (hi << 32) | words[d];
            };
            auto& pair = result[d / 2];
            pair.shift = pack(shifts_.data());
            // Gray(i) = i XOR (i >> 1). Binary bit b toggles Gray bits b
            // and b-1, with no lower neighbour for bit zero.
            uint64_t previous = 0;
            for (unsigned b = 0; b < bits; ++b) {
                const uint64_t current = pack(directions[b]);
                pair.delta[b] = current ^ previous;
                previous = current;
            }
        }
    }

public:
    class Cursor {
        const PathNet& net_;
        uint32_t index_;
        // Only the active prefix is read or written, even for very short nets.
        alignas(64) std::array<uint32_t, sobol_data::PADDED_DIMS> base_;

    public:
        explicit Cursor(const PathNet& net, uint32_t first = 0) : net_(net) { seek_block(first); }
        Cursor(PathNet&&, uint32_t = 0) = delete;
        Cursor(const Cursor&) = delete;

        void seek_block(uint32_t first) {
            if (first % W) throw std::invalid_argument("unaligned path block");
            index_ = first;
            for (unsigned d = 0; d < net_.stride_; d += W) {
                UIntV value(net_.shifts_.data() + d, stdx::element_aligned);
                for (auto g = first ^ (first >> 1); g; g &= g - 1)
                    value ^= UIntV(net_.row(std::countr_zero(g)) + d, stdx::element_aligned);
                value.copy_to(base_.data() + d, stdx::element_aligned);
            }
        }

        void advance_block() noexcept {
            index_ += uint32_t(W);
            // Last aligned anchor differs from point zero by V31 XOR Vedge.
            const auto* next = net_.row(index_ ? std::countr_zero(index_) : 31);
            const auto* last = net_.row(edge);
            for (unsigned d = 0; d < net_.stride_; d += W) {
                UIntV x(base_.data() + d, stdx::element_aligned);
                x ^= UIntV(next + d, stdx::element_aligned) ^ UIntV(last + d, stdx::element_aligned);
                x.copy_to(base_.data() + d, stdx::element_aligned);
            }
        }

        uint32_t index() const noexcept { return index_; }

        /// Full 32-bit coordinates for dimension d across paths index()..index()+W-1.
        UIntV words(uint32_t d) const noexcept {
            assert(d < net_.num_dims());
            return net_.offsets_[d] ^ UIntV(base_[d]);
        }
    };
};
} // namespace sobol
