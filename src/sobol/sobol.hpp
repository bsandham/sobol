#pragma once
#include "direction_numbers.hpp"
#include <experimental/simd>
#include <cstdint>
#include <cassert>
#include <vector>
#include <bit>
#include <concepts>
#include <type_traits>

namespace sobol {

    namespace stdx = std::experimental;

    using UIntV = stdx::native_simd<uint32_t>;
    using FloatV = stdx::native_simd<float>;

    inline constexpr std::size_t W = UIntV::size();

    static_assert(UIntV::size() == FloatV::size());
    static_assert(sizeof(uint32_t) == sizeof(float));

    enum class Scramble : uint8_t { None, DigitalShift, Owen };

    [[gnu::always_inline]]
    inline UIntV reverse_bits(UIntV x) noexcept {
        x = ((x >> 1) & UIntV(0x55555555u)) | ((x & UIntV(0x55555555u)) << 1);
        x = ((x >> 2) & UIntV(0x33333333u)) | ((x & UIntV(0x33333333u)) << 2);
        x = ((x >> 4) & UIntV(0x0F0F0F0Fu)) | ((x & UIntV(0x0F0F0F0Fu)) << 4);
        x = ((x >> 8) & UIntV(0x00FF00FFu)) | ((x & UIntV(0x00FF00FFu)) << 8);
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
        static constexpr int UNROLL_K = 4;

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
            if constexpr (Mode == Scramble::Owen) {
                generate_owen_to_buffer(n_points, out);
            }
            else {
                const std::size_t stride = n_chunks_ * W;
                for (uint32_t i = 0; i < n_points; ++i)
                    next(out + i * stride);
            }
        }

        template <typename Fn>
            requires std::invocable<Fn&, const float*>
        void generate_stream(uint32_t n_points, Fn&& consumer)
            noexcept(std::is_nothrow_invocable_v<Fn&, const float*>)
        {
            if (n_points == 0) return;
            const std::size_t stride = n_chunks_ * W;

            if constexpr (Mode == Scramble::Owen) {
                ensure_stream_staging(std::size_t(UNROLL_K) * stride);
                float* const stage = stream_staging_.data();

                if (index_ == 0) {
                    for (std::size_t ci = 0; ci < n_chunks_; ++ci)
                        scramble_chunk<Mode>(state_[ci], owen_seeds_[ci], UIntV(0u))
                        .copy_to(stage + ci * W, stdx::element_aligned);
                    consumer(static_cast<const float*>(stage));
                    ++index_;
                    if (--n_points == 0) return;
                }

                while (n_points >= uint32_t(UNROLL_K)) {
                    generate_owen_K_points_to(stage, stride);
                    for (int k = 0; k < UNROLL_K; ++k)
                        consumer(static_cast<const float*>(stage + k * stride));
                    n_points -= uint32_t(UNROLL_K);
                }

                while (n_points-- > 0) {
                    next(stage);
                    consumer(static_cast<const float*>(stage));
                }
            }
            else {
                ensure_stream_staging(stride);
                float* const stage = stream_staging_.data();
                for (uint32_t i = 0; i < n_points; ++i) {
                    next(stage);
                    consumer(static_cast<const float*>(stage));
                }
            }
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

        void ensure_stream_staging(std::size_t needed) {
            if (stream_staging_.size() < needed) stream_staging_.resize(needed);
        }

        // Advance state by UNROLL_K points and write each to its own region of
        // `dst` (K regions, each of size `stride`). Each chunk's K scrambles are
        // independent, which is what gives the OoO engine room to pipeline.
        [[gnu::always_inline]]
        void generate_owen_K_points_to(float* __restrict__ dst,
            std::size_t stride) noexcept {
            static_assert(Mode == Scramble::Owen);
            constexpr int K = UNROLL_K;
            uint32_t cs[K];
            for (int k = 0; k < K; ++k)
                cs[k] = uint32_t(std::countr_zero(~(index_ + uint32_t(k) - 1u)));

            for (std::size_t ci = 0; ci < n_chunks_; ++ci) {
                // Roll state forward K steps, snapshotting after each XOR.
                UIntV snaps[K];
                UIntV cur = state_[ci];
                for (int k = 0; k < K; ++k) {
                    UIntV dir;
                    dir.copy_from(&sobol_data::DIRECTIONS_T[cs[k]][ci * W],
                        stdx::element_aligned);
                    cur = cur ^ dir;
                    snaps[k] = cur;
                }
                state_[ci] = cur;
                for (int k = 0; k < K; ++k)
                    scramble_chunk<Mode>(snaps[k], owen_seeds_[ci], UIntV(0u))
                    .copy_to(dst + k * stride + ci * W, stdx::element_aligned);
            }

            index_ += K;
        }

        void generate_owen_to_buffer(uint32_t n_points,
            float* __restrict__ out) noexcept {
            static_assert(Mode == Scramble::Owen);
            if (n_points == 0) return;
            const std::size_t stride = n_chunks_ * W;

            if (index_ == 0) {
                for (std::size_t ci = 0; ci < n_chunks_; ++ci)
                    scramble_chunk<Mode>(state_[ci], owen_seeds_[ci], UIntV(0u))
                    .copy_to(out + ci * W, stdx::element_aligned);
                out += stride;
                ++index_;
                if (--n_points == 0) return;
            }

            while (n_points >= uint32_t(UNROLL_K)) {
                generate_owen_K_points_to(out, stride);
                out += uint32_t(UNROLL_K) * stride;
                n_points -= uint32_t(UNROLL_K);
            }

            while (n_points-- > 0) { next(out); out += stride; }
        }

        uint32_t num_dims_, index_;
        std::size_t n_chunks_;
        std::vector<UIntV> state_;
        std::vector<UIntV> owen_seeds_;
        std::vector<UIntV> xor_masks_;
        std::vector<float> stream_staging_;
    };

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
