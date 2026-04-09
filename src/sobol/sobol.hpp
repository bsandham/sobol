#pragma once
#include "direction_numbers.hpp"
#include <experimental/simd>
#include <cstdint>
#include <cassert>
#include <vector>
#include <bit>

namespace sobol {

namespace stdx = std::experimental;

using UIntV  = stdx::native_simd<uint32_t>;
using FloatV = stdx::native_simd<float>;

inline constexpr std::size_t W = UIntV::size();

static_assert(UIntV::size() == FloatV::size());
static_assert(sizeof(uint32_t) == sizeof(float));

enum class Scramble : uint8_t { None, DigitalShift, Owen };

[[gnu::always_inline]]
inline UIntV reverse_bits(UIntV x) noexcept {
    x = ((x >> 1)  & UIntV(0x55555555u)) | ((x & UIntV(0x55555555u)) << 1);
    x = ((x >> 2)  & UIntV(0x33333333u)) | ((x & UIntV(0x33333333u)) << 2);
    x = ((x >> 4)  & UIntV(0x0F0F0F0Fu)) | ((x & UIntV(0x0F0F0F0Fu)) << 4);
    x = ((x >> 8)  & UIntV(0x00FF00FFu)) | ((x & UIntV(0x00FF00FFu)) << 8);
    return (x >> 16) | (x << 16);
}

[[gnu::always_inline]]
inline UIntV lk_hash(UIntV x, UIntV seed) noexcept {
    x ^= x * UIntV(0x3d20adeau);
    x += seed;
    x *= (seed >> 16) | UIntV(1u);
    x ^= x * UIntV(0x05526c56u);
    x ^= x * UIntV(0x53a22864u);
    return x;
}

[[gnu::always_inline]]
inline UIntV owen_scramble(UIntV val, UIntV seed) noexcept {
    return reverse_bits(lk_hash(reverse_bits(val), seed));
}

[[gnu::always_inline]]
inline FloatV uint_to_float01(UIntV x) noexcept {
    return __builtin_bit_cast(FloatV, (x >> 9) | UIntV(0x3F800000u)) - FloatV(1.0f);
}

[[gnu::always_inline]]
inline UIntV derive_seeds(UIntV base_seed, UIntV dim_indices) noexcept {
    UIntV x = base_seed + dim_indices * UIntV(0x9e3779b9u);
    x ^= x >> 16; x *= UIntV(0x45d9f3bu);
    x ^= x >> 16; x *= UIntV(0x119de1f3u);
    x ^= x >> 16; return x;
}

inline UIntV make_iota(uint32_t base) noexcept {
    return UIntV([base](auto i) constexpr { return base + static_cast<uint32_t>(i); });
}

// scramble + convert a single chunk. used in both the fused hot loop and the index-0 path
template <Scramble Mode>
[[gnu::always_inline]]
inline FloatV scramble_chunk(UIntV state, [[maybe_unused]] UIntV owen_seed,
                              [[maybe_unused]] UIntV xor_mask) noexcept {
    if constexpr (Mode == Scramble::Owen)        return uint_to_float01(owen_scramble(state, owen_seed));
    else if constexpr (Mode == Scramble::DigitalShift) return uint_to_float01(state ^ xor_mask);
    else                                                return uint_to_float01(state);
}

template <Scramble Mode = Scramble::Owen>
class Generator {
public:
    explicit Generator(uint32_t num_dims, uint32_t seed = 0)
        : num_dims_(num_dims), index_(0)
    {
        assert(num_dims > 0 && num_dims <= sobol_data::NUM_DIMS);
        n_chunks_ = (num_dims + W - 1) / W;
        assert(n_chunks_ * W <= sobol_data::PADDED_DIMS);
        state_.resize(n_chunks_, UIntV(0u));
        if constexpr (Mode == Scramble::Owen) {
            owen_seeds_.resize(n_chunks_);
            for (std::size_t i = 0; i < n_chunks_; ++i)
                owen_seeds_[i] = derive_seeds(UIntV(seed), make_iota(uint32_t(i * W)));
        }
        if constexpr (Mode == Scramble::DigitalShift) {
            xor_masks_.resize(n_chunks_);
            for (std::size_t i = 0; i < n_chunks_; ++i)
                xor_masks_[i] = derive_seeds(UIntV(seed ^ 0xDEADBEEFu), make_iota(uint32_t(i * W)));
        }
    }

    void reset() noexcept {
        index_ = 0;
        for (auto& s : state_) s = UIntV(0u);
    }

    void skip_to(uint32_t target) noexcept {
        if (target == 0) { reset(); return; }
        uint32_t gray = (target - 1) ^ ((target - 1) >> 1);
        for (auto& s : state_) s = UIntV(0u);
        for (uint32_t bit = 0; gray != 0; ++bit, gray >>= 1) {
            if (!(gray & 1u)) continue;
            const uint32_t* row = &sobol_data::DIRECTIONS_T[bit][0];
            for (std::size_t i = 0; i < n_chunks_; ++i) {
                UIntV dir;
                dir.copy_from(row + i * W, stdx::element_aligned);
                state_[i] ^= dir;
            }
        }
        index_ = target;
    }

    void next(float* __restrict__ out) noexcept {
        if (index_ == 0) {
            for (std::size_t i = 0; i < n_chunks_; ++i)
                scramble_chunk<Mode>(state_[i], oseed(i), xmask(i))
                    .copy_to(out + i * W, stdx::element_aligned);
            ++index_;
            return;
        }
        const uint32_t c = static_cast<uint32_t>(std::countr_zero(~(index_ - 1)));
        const uint32_t* __restrict__ dir_row = &sobol_data::DIRECTIONS_T[c][0];
        __builtin_prefetch(&sobol_data::DIRECTIONS_T[0][0], 0, 3);

        // fused XOR + scramble + store. state_[i] stays in register
        for (std::size_t i = 0; i < n_chunks_; ++i) {
            UIntV dir;
            dir.copy_from(dir_row + i * W, stdx::element_aligned);
            state_[i] ^= dir;
            scramble_chunk<Mode>(state_[i], oseed(i), xmask(i))
                .copy_to(out + i * W, stdx::element_aligned);
        }
        ++index_;
    }

    void generate(uint32_t n_points, float* __restrict__ out) noexcept {
        const std::size_t stride = n_chunks_ * W;
        for (uint32_t i = 0; i < n_points; ++i)
            next(out + i * stride);
    }

    uint32_t index()       const noexcept { return index_; }
    uint32_t num_dims()    const noexcept { return num_dims_; }
    uint32_t padded_dims() const noexcept { return static_cast<uint32_t>(n_chunks_ * W); }
    std::size_t n_chunks() const noexcept { return n_chunks_; }

private:
    UIntV oseed(std::size_t i) const noexcept {
        if constexpr (Mode == Scramble::Owen) return owen_seeds_[i];
        else return UIntV(0u);
    }
    UIntV xmask(std::size_t i) const noexcept {
        if constexpr (Mode == Scramble::DigitalShift) return xor_masks_[i];
        else return UIntV(0u);
    }

    uint32_t num_dims_, index_;
    std::size_t n_chunks_;
    std::vector<UIntV> state_;
    std::vector<UIntV> owen_seeds_;
    std::vector<UIntV> xor_masks_;
};

// random access -  accumulate Gray code state for W dimensions starting at dim_start
[[gnu::always_inline]]
inline UIntV gray_accumulate(uint32_t n, uint32_t dim_start) noexcept {
    uint32_t gray = n ^ (n >> 1);
    UIntV state(0u);
    for (uint32_t bit = 0; gray != 0; ++bit, gray >>= 1) {
        if (!(gray & 1u)) continue;
        UIntV dir;
        dir.copy_from(&sobol_data::DIRECTIONS_T[bit][dim_start], stdx::element_aligned);
        state ^= dir;
    }
    return state;
}

inline FloatV sample_owen(uint32_t n, uint32_t dim_start, uint32_t seed) noexcept {
    return uint_to_float01(owen_scramble(
        gray_accumulate(n, dim_start), derive_seeds(UIntV(seed), make_iota(dim_start))));
}

inline FloatV sample_raw(uint32_t n, uint32_t dim_start) noexcept {
    return uint_to_float01(gray_accumulate(n, dim_start));
}

inline float scalar_sample(uint32_t n, uint32_t dim) noexcept {
    uint32_t gray = n ^ (n >> 1), result = 0;
    for (uint32_t bit = 0; gray != 0; ++bit, gray >>= 1)
        if (gray & 1u) result ^= sobol_data::DIRECTIONS[dim][bit];
    uint32_t bits = (result >> 9) | 0x3F800000u;
    float f; __builtin_memcpy(&f, &bits, sizeof(f));
    return f - 1.0f;
}

} // namespace sobol
