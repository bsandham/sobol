#pragma once
#include "direction_numbers.hpp"
#include <experimental/simd>
#include <array>
#include <cstdint>
#include <cassert>
#include <cstring>
#include <vector>
#include <memory>
#include <mutex>
#include <bit>
#include <concepts>
#include <type_traits>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace sobol {

    namespace stdx = std::experimental;

    /// SIMD vector of 32-bit lanes; one lane holds one dimension of a point.
    using UIntV = stdx::native_simd<uint32_t>;
    /// SIMD vector of floats, the output form of a scrambled point.
    using FloatV = stdx::native_simd<float>;

    /// Lanes in a native SIMD vector — one lane per dimension.
    inline constexpr std::size_t W = UIntV::size();

    static_assert(UIntV::size() == FloatV::size());
    static_assert(sizeof(uint32_t) == sizeof(float));

    /// Scrambling applied to the raw sequence before conversion to float.
    ///
    /// `None` is the plain sequence (identical on every run), `DigitalShift` XORs a
    /// seed-derived mask per chunk, and `Owen` (the default) applies a base-2 Owen
    /// scramble through a Laine-Karras hash: the sequence stays low-discrepancy but is
    /// randomised, which is what replicated Monte Carlo needs.
    enum class Scramble : uint8_t {
        None,          ///< Unscrambled Sobol sequence.
        DigitalShift,  ///< Fixed seed-derived XOR per dimension.
        Owen,          ///< Seeded Laine–Karras scramble.
        LinearMatrixShift ///< Random binary lower triangular matrices and a digital shift.
    };

    namespace detail {
        template <typename U>
        [[gnu::always_inline]]
        constexpr U reverse_bits_portable(U x) noexcept {
            x = ((x >> 1) & U(0x55555555u)) | ((x & U(0x55555555u)) << 1);
            x = ((x >> 2) & U(0x33333333u)) | ((x & U(0x33333333u)) << 2);
            x = ((x >> 4) & U(0x0F0F0F0Fu)) | ((x & U(0x0F0F0F0Fu)) << 4);
            x = ((x >> 8) & U(0x00FF00FFu)) | ((x & U(0x00FF00FFu)) << 8);
            return (x >> 16) | (x << 16);
        }

        template <typename U>
        [[gnu::always_inline]]
        inline U reverse_simd_bits(U x) noexcept {
#if defined(__AVX512BW__) && defined(__GFNI__)
            if constexpr (U::size() == 16) {
                const auto bytes = _mm512_broadcast_i32x4(
                    _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12));
                const auto bits = _mm512_set1_epi64(static_cast<int64_t>(0x8040201008040201ull));
                const auto reversed = _mm512_gf2p8affine_epi64_epi8(__builtin_bit_cast(__m512i, x), bits, 0);
                return __builtin_bit_cast(U, _mm512_shuffle_epi8(reversed, bytes));
            }
#endif
#if defined(__AVX2__)
            if constexpr (U::size() == 8) {
                const auto bytes = _mm256_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4,
                    11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4,
                    11, 10, 9, 8, 15, 14, 13, 12);
                const auto input = __builtin_bit_cast(__m256i, x);
#if defined(__GFNI__)
                // This matrix maps bit i to bit 7-i within each byte.
                const auto bits = _mm256_set1_epi64x(static_cast<int64_t>(0x8040201008040201ull));
                const auto reversed_bytes = _mm256_gf2p8affine_epi64_epi8(input, bits, 0);
#else
                const auto nibbles = _mm256_setr_epi8(0, 8, 4, 12, 2, 10, 6, 14,
                    1, 9, 5, 13, 3, 11, 7, 15, 0, 8, 4, 12, 2, 10, 6, 14,
                    1, 9, 5, 13, 3, 11, 7, 15);
                const auto mask = _mm256_set1_epi8(0x0f);
                const auto lo = _mm256_shuffle_epi8(nibbles, _mm256_and_si256(input, mask));
                const auto hi = _mm256_shuffle_epi8(nibbles,
                    _mm256_and_si256(_mm256_srli_epi16(input, 4), mask));
                const auto reversed_bytes = _mm256_or_si256(_mm256_slli_epi16(lo, 4), hi);
#endif
                return __builtin_bit_cast(U, _mm256_shuffle_epi8(reversed_bytes, bytes));
            }
#endif
            return reverse_bits_portable(x);
        }

        inline uint64_t mix64(uint64_t x) noexcept {
            x += 0x9e3779b97f4a7c15ULL;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        }

        inline uint32_t shift_word(uint64_t key, uint32_t d) noexcept {
            return uint32_t(mix64(key + d / 2) >> (32 * (d % 2)));
        }

        // With the most significant digit first, a unit lower triangular
        // matrix preserves every leading-digit stratification. Multiply its
        // columns into the direction words once, outside the point loop.
        template<unsigned First, unsigned End>
        inline void fill_linear(uint32_t* rows, uint32_t dims, uint32_t stride,
                                uint64_t key, unsigned discard) noexcept {
            for (uint32_t d = 0; d < dims; ++d) {
                // Walk matrix columns from the most significant bit, retaining
                // the original bit number in the seed schedule.
                std::array<uint32_t, End> columns;
                for (unsigned i = 0; i < End; ++i) {
                    const unsigned b = 31 - i;
                    const uint32_t diagonal = 1u << b;
                    const uint32_t bits = uint32_t(mix64(key + 1024 + d * 32 + b));
                    columns[i] = diagonal | (bits & (diagonal - 1));
                }

                // Direction j has at most j+1 leading digits. Apply the same
                // matrix column to W directions using a full-word lane mask.
                static_assert(First % W == 0 && End % W == 0);
                alignas(64) uint32_t words[End];
                for (unsigned j = First; j < End; j += W) {
                    UIntV x(sobol_data::DIRECTIONS[d] + j, stdx::element_aligned);
                    UIntV word(0u);
                    for (unsigned i = 0; i < j + W; ++i) {
                        word ^= (UIntV(0u) - (x >> 31)) & UIntV(columns[i]);
                        x <<= 1;
                    }
                    (word >> discard).copy_to(words + j, stdx::element_aligned);
                }
                for (unsigned j = First; j < End; ++j)
                    rows[j * stride + d] = words[j];
            }
        }

        // IDs below 2^16 and their Gray codes use only the first 16 rows.
        // Reserve all storage up front so advancing a cursor never allocates.
        // Copies and concurrent cursors share the one-time upper-half fill.
        class LinearDirections {
            uint32_t dims_, stride_;
            uint64_t key_;
            unsigned discard_;
            std::vector<uint32_t> rows_;
            std::once_flag upper_;

        public:
            LinearDirections(uint32_t dims, uint32_t stride, uint64_t key, unsigned discard)
                : dims_(dims), stride_(stride), key_(key), discard_(discard), rows_(32 * stride) {
                fill_linear<0, 16>(rows_.data(), dims_, stride_, key_, discard_);
            }

            const uint32_t* row(unsigned bit) noexcept {
                if (bit >= 16) {
                    std::call_once(upper_, [this] {
                        fill_linear<16, 32>(rows_.data(), dims_, stride_, key_, discard_);
                    });
                }
                return rows_.data() + bit * stride_;
            }
        };

        // XOR only the mantissa. The exponent stays fixed throughout the recurrence.
        alignas(64) inline constexpr auto mantissa_directions = [] {
            std::array<std::array<uint32_t, sobol_data::PADDED_DIMS>, sobol_data::NUM_BITS> rows{};
            for (std::size_t bit = 0; bit < rows.size(); ++bit)
                for (std::size_t d = 0; d < rows[bit].size(); ++d)
                    rows[bit][d] = sobol_data::DIRECTIONS_T[bit][d] >> 9;
            return rows;
        }();

        // XOR commutes with reversal. Keeping Owen state in hash input order
        // removes one reversal from every output without changing the sequence.
        alignas(64) inline constexpr auto reversed_directions = [] {
            std::array<std::array<uint32_t, sobol_data::PADDED_DIMS>,
                sobol_data::NUM_BITS + 1> rows{};
            for (std::size_t bit = 0; bit < sobol_data::NUM_BITS; ++bit)
                for (std::size_t dim = 0; dim < sobol_data::PADDED_DIMS; ++dim)
                    rows[bit][dim] = reverse_bits_portable(sobol_data::DIRECTIONS_T[bit][dim]);
            return rows; // final zero row for the first point of the sequence
        }();
    }

    /// Reverse the 32 bits of every lane.
    [[gnu::always_inline]]
    inline UIntV reverse_bits(UIntV x) noexcept {
        return detail::reverse_simd_bits(x);
    }

    namespace detail {
        [[gnu::always_inline]]
        inline UIntV lk_hash(UIntV x, UIntV seed, UIntV multiplier) noexcept {
            x ^= x * UIntV(0x3d20adeau);
            x += seed;
            x *= multiplier;
            x ^= x * UIntV(0x05526c56u);
            x ^= x * UIntV(0x53a22864u);
            return x;
        }
    }

    /// Laine-Karras hash: a cheap per-lane scramble kernel.
    [[gnu::always_inline]]
    inline UIntV lk_hash(UIntV x, UIntV seed) noexcept {
        return detail::lk_hash(x, seed, (seed >> 16) | UIntV(1u));
    }

    /// Owen-scramble each lane of `val` with the per-lane seed `seed`.
    [[gnu::always_inline]]
    inline UIntV owen_scramble(UIntV val, UIntV seed) noexcept {
        return reverse_bits(lk_hash(reverse_bits(val), seed));
    }

    /// Map the top 23 bits of `x` to [0, 1), i.e. 2^-23 resolution.
    [[gnu::always_inline]]
    inline FloatV uint_to_float01(UIntV x) noexcept {
        return __builtin_bit_cast(FloatV, (x >> 9) | UIntV(0x3F800000u)) - FloatV(1.0f);
    }

    /// Derive one scramble seed per lane from a base seed and the lane's dimension indices.
    [[gnu::always_inline]]
    inline UIntV derive_seeds(UIntV base_seed, UIntV dim_indices) noexcept {
        UIntV x = base_seed + dim_indices * UIntV(0x9e3779b9u);
        x ^= x >> 16; x *= UIntV(0x45d9f3bu);
        x ^= x >> 16; x *= UIntV(0x119de1f3u);
        x ^= x >> 16; return x;
    }

    /// Vector holding `base + lane index`.
    /// @param base Value of the first lane.
    inline UIntV make_iota(uint32_t base) noexcept {
        return UIntV([base](auto i) constexpr { return base + static_cast<uint32_t>(i); });
    }

    /// Apply `Mode` to one chunk of dimension state and convert the result to float.
    template <Scramble Mode>
    [[gnu::always_inline]]
    inline FloatV scramble_chunk(UIntV state, [[maybe_unused]] UIntV owen_seed,
        [[maybe_unused]] UIntV xor_mask) noexcept {
        static_assert(Mode != Scramble::LinearMatrixShift, "LMS requires prepared directions");
        if constexpr (Mode == Scramble::Owen)        return uint_to_float01(owen_scramble(state, owen_seed));
        else if constexpr (Mode == Scramble::DigitalShift) return uint_to_float01(state ^ xor_mask);
        else                                                return uint_to_float01(state);
    }

    /// Streaming Sobol generator over `num_dims` dimensions.
    ///
    /// `generate_packed()` writes `num_dims()` floats per point. `generate()`, `next()`
    /// and `generate_stream()` use `padded_dims()` floats per point. Ignore trailing
    /// padding. Values for requested dimensions are independent of SIMD width.
    template <Scramble Mode = Scramble::Owen>
    class Generator {
        static constexpr bool shifted = Mode == Scramble::DigitalShift || Mode == Scramble::LinearMatrixShift;
    public:
        /// Points per block in the four-point Owen kernel and streaming generator.
        static constexpr int UNROLL_K = 4;

        /// Construct a generator.
        /// @param num_dims requested dimensions in 1..sobol_data::NUM_DIMS
        /// @param seed scramble seed, ignored by `Scramble::None`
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
            if constexpr (Mode == Scramble::LinearMatrixShift) {
                const auto key = detail::mix64(seed);
                linear_ = std::make_shared<detail::LinearDirections>(num_dims_, padded_dims(), key, 9);
                initial_.resize(n_chunks_);
                for (std::size_t i = 0; i < n_chunks_; ++i)
                    initial_[i] = UIntV([&](auto lane) {
                        return 0x3f800000u | (detail::shift_word(key, uint32_t(i * W + lane)) >> 9);
                    });
                reset();
            } else if constexpr (shifted) {
                initial_.resize(n_chunks_);
                for (std::size_t i = 0; i < n_chunks_; ++i)
                    initial_[i] = UIntV(0x3f800000u) |
                        (derive_seeds(UIntV(seed ^ 0xDEADBEEFu), make_iota(uint32_t(i * W))) >> 9);
                reset();
            }
        }

        /// Restart at point 0, keeping the seed.
        void reset() noexcept {
            index_ = 0;
            for (std::size_t i = 0; i < n_chunks_; ++i) state_[i] = initial_state(i);
        }

        /// Jump to point `target` with O(log target) direction-number XORs.
        /// @param target Index of the next point to generate.
        void skip_to(uint32_t target) noexcept {
            if (target == 0) { reset(); return; }
            uint32_t gray = (target - 1) ^ ((target - 1) >> 1);
            reset();
            for (; gray; gray &= gray - 1) {
                const uint32_t* row = direction_row(std::countr_zero(gray));
                for (std::size_t i = 0; i < n_chunks_; ++i) {
                    UIntV dir;
                    dir.copy_from(row + i * W, stdx::element_aligned);
                    state_[i] ^= dir;
                }
            }
            index_ = target;
        }

        /// Advance one point and write `padded_dims()` floats to `out`.
        /// @param out Buffer with room for `padded_dims()` floats.
        void next(float* __restrict__ out) noexcept { write_next<false>(out); }

        /// Write `n_points` points back to back, stride `padded_dims()` floats.
        /// @param n_points Number of points to generate.
        /// @param out Buffer with room for `n_points * padded_dims()` floats.
        void generate(uint32_t n_points, float* __restrict__ out) noexcept {
            generate_to_buffer<false>(n_points, out);
        }

        /// Write `n_points` points back to back, stride `num_dims()` floats.
        /// @param n_points Number of points to generate.
        /// @param out Buffer with room for `n_points * num_dims()` floats.
        void generate_packed(uint32_t n_points, float* __restrict__ out) noexcept {
            if (num_dims_ == padded_dims())
                generate(n_points, out);
            else
                generate_to_buffer<true>(n_points, out);
        }

        /// Feed `n_points` points, one at a time, to `consumer`.
        ///
        /// The row pointer is valid for the duration of each callback. Copy the row
        /// if you need to keep the point.
        /// @param n_points Number of points to generate.
        /// @param consumer Callback that takes a pointer to a row of `padded_dims()` floats.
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
                    for (std::size_t chunk = 0; chunk < n_chunks_; ++chunk) {
                        state_[chunk] = UIntV(0u);
                        scramble_reversed(state_[chunk], owen_seeds_[chunk])
                            .copy_to(stage + chunk * W, stdx::element_aligned);
                    }
                    consumer(static_cast<const float*>(stage));
                    ++index_;
                    if (--n_points == 0) return;
                }

                while (n_points >= uint32_t(UNROLL_K)) {
                    generate_owen_stream_block(stage, stride);
                    for (int k = 0; k < UNROLL_K; ++k)
                        consumer(static_cast<const float*>(stage + k * stride));
                    n_points -= UNROLL_K;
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

        /// @return Index of the next point to be generated.
        uint32_t index()       const noexcept { return index_; }
        /// @return Dimensions requested at construction.
        uint32_t num_dims()    const noexcept { return num_dims_; }
        /// @return Stride of the padded output in floats, equal to `n_chunks() * W`.
        uint32_t padded_dims() const noexcept { return static_cast<uint32_t>(n_chunks_ * W); }
        /// @return Number of SIMD vectors needed to cover `num_dims()` dimensions.
        std::size_t n_chunks() const noexcept { return n_chunks_; }

    private:
        UIntV initial_state(std::size_t i) const noexcept {
            if constexpr (shifted) return initial_[i];
            else return UIntV(0u);
        }

        void ensure_stream_staging(std::size_t needed) {
            if (stream_staging_.size() < needed) stream_staging_.resize(needed);
        }

        const uint32_t* direction_row(uint32_t bit) const noexcept {
            if constexpr (Mode == Scramble::Owen)
                return detail::reversed_directions[bit].data();
            else if constexpr (Mode == Scramble::LinearMatrixShift)
                return linear_->row(bit);
            else if constexpr (shifted)
                return detail::mantissa_directions[bit].data();
            else
                return sobol_data::DIRECTIONS_T[bit];
        }

        [[gnu::always_inline]]
        static inline FloatV scramble_reversed(UIntV state, UIntV seed) noexcept {
            return uint_to_float01(reverse_bits(lk_hash(state, seed)));
        }

        template <bool Packed>
        static void store_chunk(FloatV value, float* out, std::size_t lanes) noexcept {
            if constexpr (Packed) {
                const FloatV positions([](auto lane) { return float(lane); });
                stdx::where(positions < FloatV(float(lanes)), value).copy_to(out, stdx::element_aligned);
            } else {
                value.copy_to(out, stdx::element_aligned);
            }
        }

        template <bool Packed>
        void write_next(float* __restrict__ out) noexcept {
            const bool first = index_ == 0;
            const auto* row = first ? nullptr : direction_row(uint32_t(std::countr_zero(index_)));
            for (std::size_t chunk = 0; chunk < n_chunks_; ++chunk) {
                const std::size_t offset = chunk * W;
                if (first) {
                    state_[chunk] = initial_state(chunk);
                } else {
                    UIntV direction;
                    direction.copy_from(row + offset, stdx::element_aligned);
                    state_[chunk] ^= direction;
                }
                FloatV value;
                if constexpr (Mode == Scramble::Owen)
                    value = scramble_reversed(state_[chunk], owen_seeds_[chunk]);
                else if constexpr (shifted)
                    value = __builtin_bit_cast(FloatV, state_[chunk]) - FloatV(1.f);
                else
                    value = uint_to_float01(state_[chunk]);
                if constexpr (Packed) {
                    if (num_dims_ - offset < W) {
                        store_chunk<true>(value, out + offset, num_dims_ - offset);
                        continue;
                    }
                }
                store_chunk<false>(value, out + offset, W);
            }
            ++index_;
        }

        template <bool Packed>
        void generate_to_buffer(uint32_t n_points, float* __restrict__ out) noexcept {
            const std::size_t stride = Packed ? num_dims_ : padded_dims();
            if constexpr (Mode == Scramble::Owen) {
                if constexpr (Packed) {
#if defined(__AVX2__)
                    if constexpr (W == 8) {
                        if (num_dims_ == 1 && n_points >= W)
                            return generate_owen_1d(n_points, out);
                        if (num_dims_ == 2 && n_points >= W)
                            return generate_owen_2d(n_points, out);
                        switch (num_dims_ % W) {
                        case 1: return generate_owen_buffer<true, 1>(n_points, out, stride);
                        case 2: return generate_owen_buffer<true, 2>(n_points, out, stride);
                        case 3: return generate_owen_buffer<true, 3>(n_points, out, stride);
                        case 4: return generate_owen_buffer<true, 4>(n_points, out, stride);
                        }
                    }
#endif
                }
#if defined(__AVX2__)
                if constexpr (!Packed && W == 8) {
                    if (n_points >= 64 && n_chunks_ <= 2 && index_ % 16 == 0) {
                        const uint32_t bulk = n_points - n_points % 16;
                        generate_owen_16(bulk, out, stride);
                        if (n_points == bulk) return;
                        n_points -= bulk;
                        out += bulk * stride;
                    }
                }
#endif
                generate_owen_buffer<Packed>(n_points, out, stride);
            } else {
                if constexpr (shifted) {
                    while (n_points && index_ % UNROLL_K) {
                        write_next<Packed>(out);
                        out += stride;
                        --n_points;
                    }
                    while (n_points >= UNROLL_K) {
                        generate_shift_block<Packed>(out, stride);
                        n_points -= UNROLL_K;
                        out += UNROLL_K * stride;
                    }
                }
                for (uint32_t i = 0; i < n_points; ++i)
                    write_next<Packed>(out + i * stride);
            }
        }

#if defined(__AVX2__)
        void generate_owen_1d(uint32_t n_points, float* __restrict__ out) noexcept {
            constexpr auto block = uint32_t(W);
            const UIntV seed{uint32_t(owen_seeds_[0][0])};
            const UIntV multiplier = (seed >> 16) | UIntV(1u);
            const uint32_t bulk = n_points / block * block;
            UIntV indices = make_iota(index_);
            for (uint32_t i = 0; i < bulk; i += block) {
                // In the first dimension the reversed direction words are 1 << bit.
                const UIntV gray = indices ^ (indices >> 1);
                uint_to_float01(reverse_bits(detail::lk_hash(gray, seed, multiplier)))
                    .copy_to(out + i, stdx::element_aligned);
                indices += UIntV(block);
            }

            // Update the full chunk once so a later padded call sees the same state.
            const uint32_t previous = index_ - 1;
            const uint32_t last = index_ + bulk - 1;
            const uint32_t old_gray = index_ == 0 ? 0 : previous ^ (previous >> 1);
            UIntV state = index_ == 0 ? UIntV(0u) : state_[0];
            uint32_t flips = old_gray ^ last ^ (last >> 1);
            for (; flips != 0; flips &= flips - 1)
                state ^= load_direction(direction_row(uint32_t(std::countr_zero(flips))));
            state_[0] = state;
            index_ += bulk;
            for (uint32_t i = bulk; i < n_points; ++i)
                write_next<true>(out + i);
        }

        template <typename U = UIntV>
        void generate_owen_2d(uint32_t n_points, float* __restrict__ out) noexcept {
            constexpr auto block = uint32_t(W / 2);
            while (index_ % block != 0) {
                write_next<true>(out);
                out += 2;
                --n_points;
            }

            const auto repeat_pair = [](U value) {
                return __builtin_bit_cast(U, _mm256_broadcastq_epi64(
                    _mm256_castsi256_si128(__builtin_bit_cast(__m256i, value))));
            };
            const U seed = repeat_pair(owen_seeds_[0]);
            const U multiplier = (seed >> 16) | U(1u);
            const U offsets([](auto lane) {
                constexpr auto point = lane / 2;
                constexpr auto dim = lane % 2;
                constexpr auto v0 = detail::reversed_directions[0][dim];
                constexpr auto v1 = detail::reversed_directions[1][dim];
                constexpr auto gray = point ^ (point >> 1);
                return ((gray & 1) ? v0 : 0u) ^ ((gray & 2) ? v1 : 0u);
            });
            const U last_offset = load_direction(direction_row(1));
            U state = state_[0];
            uint32_t index = index_;
            while (n_points >= block) {
                if (index == 0)
                    state = U(0u);
                else
                    state ^= load_direction(direction_row(uint32_t(std::countr_zero(index))));
                const U points = repeat_pair(state) ^ offsets;
                uint_to_float01(reverse_bits(detail::lk_hash(points, seed, multiplier)))
                    .copy_to(out, stdx::element_aligned);
                state ^= last_offset;
                index += block;
                out += W;
                n_points -= block;
            }
            state_[0] = state;
            index_ = index;
            for (uint32_t i = 0; i < n_points; ++i)
                write_next<true>(out + i * 2);
        }
#endif

        template <bool Packed, std::size_t Tail = 0>
        void generate_owen_buffer(uint32_t n_points, float* __restrict__ out,
            std::size_t stride) noexcept {
            const std::size_t full_chunks = Packed ? num_dims_ / W : n_chunks_;
            while (n_points != 0 && index_ % UNROLL_K != 0) {
                write_next<Packed>(out);
                out += stride;
                --n_points;
            }
            while (n_points >= uint32_t(UNROLL_K)) {
                generate_owen_block<Packed, Tail>(out, stride, full_chunks);
                out += uint32_t(UNROLL_K) * stride;
                n_points -= uint32_t(UNROLL_K);
            }
            while (n_points-- > 0) {
                write_next<Packed>(out);
                out += stride;
            }
        }

        static UIntV load_direction(const uint32_t* row) noexcept {
            UIntV direction;
            if constexpr (Mode != Scramble::LinearMatrixShift && sobol_data::PADDED_DIMS * sizeof(uint32_t) % stdx::memory_alignment_v<UIntV> == 0)
                direction.copy_from(row, stdx::vector_aligned);
            else
                direction.copy_from(row, stdx::element_aligned);
            return direction;
        }

        template<bool Packed>
        void generate_shift_block(float* __restrict__ out, std::size_t stride) noexcept {
            // At wrap the last point was direction 31 away from the origin.
            const auto* row = index_ ? direction_row(std::countr_zero(index_)) : nullptr;
            for (std::size_t i = 0; i < n_chunks_; ++i) {
                const auto offset = i * W;
                const auto first = row ? state_[i] ^ load_direction(row + offset) : initial_[i];
                const auto flip = load_direction(direction_row(0) + offset);
                const auto last = first ^ load_direction(direction_row(1) + offset);
                state_[i] = last;
                const auto put = [&](unsigned k, UIntV bits) {
                    auto* dest = out + k * stride + offset;
                    const auto x = __builtin_bit_cast(FloatV, bits) - FloatV(1.f);
                    if constexpr (Packed)
                        if (num_dims_ - offset < W)
                            return store_chunk<true>(x, dest, num_dims_ - offset);
                    store_chunk<false>(x, dest, W);
                };
                put(0, first);
                put(1, first ^ flip);
                put(2, last ^ flip);
                put(3, last);
            }
            index_ += UNROLL_K;
        }

        // Preserve the stream's four-point callback groups at any starting index.
        [[gnu::always_inline]]
        void generate_owen_stream_block(float* out, std::size_t stride) noexcept {
            if (index_ % UNROLL_K == 0)
                return generate_owen_block<false>(out, stride, n_chunks_);

            // A stream beginning at the origin emits point zero separately,
            // so its steady state is 4k+1. Derive the next three states from
            // the previous aligned anchor and handle one varying boundary.
            if (index_ % UNROLL_K == 1) {
                const auto boundary = index_ + 3u;
                const auto* high = direction_row(boundary ? std::countr_zero(boundary) : 31);
                for (std::size_t c = 0; c < n_chunks_; ++c) {
                    const auto off = c * W;
                    const UIntV first = state_[c];
                    const UIntV flip = load_direction(direction_row(0) + off);
                    const UIntV last = first ^ load_direction(direction_row(1) + off);
                    const UIntV next = last ^ load_direction(high + off);
                    state_[c] = next;
                    const auto seed = owen_seeds_[c];
                    scramble_reversed(first ^ flip, seed).copy_to(out + off, stdx::element_aligned);
                    scramble_reversed(last ^ flip, seed).copy_to(out + stride + off, stdx::element_aligned);
                    scramble_reversed(last, seed).copy_to(out + 2*stride + off, stdx::element_aligned);
                    scramble_reversed(next, seed).copy_to(out + 3*stride + off, stdx::element_aligned);
                }
                index_ += UNROLL_K;
                return;
            }
            std::array<const uint32_t*, UNROLL_K> directions;
            for (uint32_t point = 0; point < UNROLL_K; ++point) {
                const uint32_t index = index_ + point;
                // At wraparound the last direction word takes the state back to zero.
                const auto bit = index == 0 ? sobol_data::NUM_BITS - 1 : uint32_t(std::countr_zero(index));
                directions[point] = direction_row(bit);
            }
            for (std::size_t chunk = 0; chunk < n_chunks_; ++chunk) {
                const std::size_t offset = chunk * W;
                std::array<UIntV, UNROLL_K> points;
                UIntV state = state_[chunk];
                for (std::size_t point = 0; point < UNROLL_K; ++point) {
                    state ^= load_direction(directions[point] + offset);
                    points[point] = state;
                }
                state_[chunk] = state;
                for (std::size_t point = 0; point < UNROLL_K; ++point)
                    scramble_reversed(points[point], owen_seeds_[chunk])
                        .copy_to(out + point * stride + offset, stdx::element_aligned);
            }
            index_ += UNROLL_K;
        }

        // At an index divisible by four, the following three points differ
        // from the first by fixed Gray-code XORs: V0, V0^V1, V1.
        template <bool Packed, std::size_t Tail = 0>
        [[gnu::always_inline]]
        inline void generate_owen_block(float* __restrict__ out, std::size_t stride,
            std::size_t full_chunks) noexcept {
            const auto* first_direction = direction_row(uint32_t(std::countr_zero(index_)));
            if (index_ == 0)
                for (auto& state : state_) state = UIntV(0u);

            for (std::size_t chunk = 0; chunk < full_chunks; ++chunk) {
                const std::size_t offset = chunk * W;
                write_owen_chunk<false>(chunk, first_direction, out + offset, stride);
            }
            if constexpr (Packed) {
                if constexpr (Tail != 0)
                    write_packed_owen_tail<Tail>(full_chunks, first_direction, out + full_chunks * W, stride);
                else if (full_chunks != n_chunks_)
                    write_owen_chunk<true>(full_chunks, first_direction, out + full_chunks * W, stride);
            }
            index_ += UNROLL_K;
        }

        // With one or two SIMD chunks, a longer aligned block amortises the
        // boundary direction lookup and state update across more points.
        void generate_owen_16(uint32_t n_points, float* __restrict__ out, std::size_t stride) noexcept {
            constexpr uint32_t block = 16;
            while (n_points != 0) {
                const auto* direction = direction_row(uint32_t(std::countr_zero(index_)));
                if (index_ == 0)
                    for (auto& state : state_) state = UIntV(0u);

                for (std::size_t chunk = 0; chunk < n_chunks_; ++chunk) {
                    const auto offset = chunk * W;
                    const UIntV first = state_[chunk] ^ load_direction(direction + offset);
                    // Gray(15) is 8, so the last point differs by direction 3.
                    state_[chunk] = first ^ load_direction(direction_row(3) + offset);
                    write_owen_block_points<block>(first, owen_seeds_[chunk], offset, out + offset, stride);
                }
                index_ += block;
                out += block * stride;
                n_points -= block;
            }
        }

        template <uint32_t BlockSize>
        [[gnu::always_inline]]
        void write_owen_block_points(UIntV first, UIntV seed, std::size_t offset,
            float* __restrict__ out, std::size_t stride) noexcept {
            if constexpr (BlockSize == UNROLL_K) {
                const UIntV flip = load_direction(direction_row(0) + offset);
                const UIntV last = first ^ load_direction(direction_row(1) + offset);
                scramble_reversed(first, seed).copy_to(out, stdx::element_aligned);
                scramble_reversed(first ^ flip, seed).copy_to(out + stride, stdx::element_aligned);
                scramble_reversed(last ^ flip, seed).copy_to(out + 2 * stride, stdx::element_aligned);
                scramble_reversed(last, seed).copy_to(out + 3 * stride, stdx::element_aligned);
            } else {
                // The Gray code of the midpoint has its two highest bits set.
                constexpr auto bit = std::countr_zero(BlockSize) - 1;
                const UIntV middle = first ^ load_direction(direction_row(bit) + offset)
                    ^ load_direction(direction_row(bit - 1) + offset);
                write_owen_block_points<BlockSize / 2>(first, seed, offset, out, stride);
                write_owen_block_points<BlockSize / 2>(middle, seed, offset,
                    out + BlockSize / 2 * stride, stride);
            }
        }

        template <bool Partial>
        [[gnu::always_inline]]
        inline void write_owen_chunk(std::size_t chunk, const uint32_t* first_direction,
            float* __restrict__ out, std::size_t stride) noexcept {
            const std::size_t offset = chunk * W;
            const UIntV first = state_[chunk] ^ load_direction(first_direction + offset);
            const UIntV flip = load_direction(direction_row(0) + offset);
            const UIntV last = first ^ load_direction(direction_row(1) + offset);
            state_[chunk] = last;
            const UIntV seed = owen_seeds_[chunk];
            const auto lanes = num_dims_ - offset;
            store_chunk<Partial>(scramble_reversed(first, seed), out, lanes);
            store_chunk<Partial>(scramble_reversed(first ^ flip, seed), out + stride, lanes);
            store_chunk<Partial>(scramble_reversed(last ^ flip, seed), out + 2 * stride, lanes);
            store_chunk<Partial>(scramble_reversed(last, seed), out + 3 * stride, lanes);
        }

        template <std::size_t Tail, typename U = UIntV>
        [[gnu::always_inline]]
        inline void write_packed_owen_tail(std::size_t chunk, const uint32_t* first_direction,
            float* __restrict__ out, std::size_t stride) noexcept {
#if defined(__AVX2__)
            static_assert(U::size() == 8);
            constexpr std::size_t points_per_vector = Tail <= 2 ? 4 : 2;
            constexpr std::size_t group_size = points_per_vector * Tail;
            const std::size_t offset = chunk * W;
            const U first = state_[chunk] ^ load_direction(first_direction + offset);
            const U dir0 = load_direction(direction_row(0) + offset);
            const U dir1 = load_direction(direction_row(1) + offset);
            state_[chunk] = first ^ dir1;

            const U lanes([](auto lane) { return uint32_t(lane % Tail); });
            const auto repeat = [&](U value) {
                return __builtin_bit_cast(U, _mm256_permutevar8x32_epi32(
                    __builtin_bit_cast(__m256i, value), __builtin_bit_cast(__m256i, lanes)));
            };
            const U seed = repeat(owen_seeds_[chunk]);
            const U delta0 = repeat(dir0) & U([](auto lane) {
                constexpr auto point = lane / Tail;
                return point == 1 || point == 2 ? ~0u : 0u;
            });
            U low = repeat(first) ^ delta0;
            if constexpr (points_per_vector == 4) {
                low ^= repeat(dir1) & U([](auto lane) {
                    return lane / Tail >= 2 ? ~0u : 0u;
                });
            }
            const auto store = [&](FloatV value, float* dest) {
                if (stride == Tail) {
                    if constexpr (group_size == W) {
                        value.copy_to(dest, stdx::element_aligned);
                    } else {
                        float values[W];
                        value.copy_to(values, stdx::element_aligned);
                        std::memcpy(dest, values, group_size * sizeof(float));
                    }
                } else {
                    float values[W];
                    value.copy_to(values, stdx::element_aligned);
                    for (std::size_t point = 0; point < points_per_vector; ++point)
                        std::memcpy(dest + point * stride, values + point * Tail, Tail * sizeof(float));
                }
            };
            store(scramble_reversed(low, seed), out);
            if constexpr (points_per_vector == 2)
                store(scramble_reversed(low ^ repeat(dir0 ^ dir1), seed), out + 2 * stride);
#endif
        }

        uint32_t num_dims_, index_;
        std::size_t n_chunks_;
        std::vector<UIntV> state_;
        std::vector<UIntV> owen_seeds_;
        std::vector<UIntV> initial_;
        std::shared_ptr<detail::LinearDirections> linear_;
        std::vector<float> stream_staging_;
    };

    /// Raw (unscrambled) Sobol word for point `n`, dimensions [dim_start, dim_start + W).
    /// @param n Point index.
    /// @param dim_start First dimension, with room for `W` entries in the direction table.
    [[gnu::always_inline]]
    inline UIntV gray_accumulate(uint32_t n, uint32_t dim_start) noexcept {
        uint32_t gray = n ^ (n >> 1);
        UIntV state(0u);
        for (; gray; gray &= gray - 1) {
            const auto bit = std::countr_zero(gray);
            UIntV dir;
            dir.copy_from(&sobol_data::DIRECTIONS_T[bit][dim_start], stdx::element_aligned);
            state ^= dir;
        }
        return state;
    }

    /// Owen-scrambled point `n` for W dimensions starting at `dim_start`.
    /// @param n Point index.
    /// @param dim_start First dimension, with room for `W` entries in the direction table.
    /// @param seed Scramble seed.
    inline FloatV sample_owen(uint32_t n, uint32_t dim_start, uint32_t seed) noexcept {
        UIntV reversed(0u);
        for (auto g = n ^ (n >> 1); g; g &= g - 1) {
            const auto& row = detail::reversed_directions[std::countr_zero(g)];
            reversed ^= UIntV(row.data() + dim_start, stdx::element_aligned);
        }
        const auto seeds = derive_seeds(UIntV(seed), make_iota(dim_start));
        return uint_to_float01(reverse_bits(lk_hash(reversed, seeds)));
    }

    /// Unscrambled point `n` for W dimensions starting at `dim_start`.
    /// @param n Point index.
    /// @param dim_start First dimension, with room for `W` entries in the direction table.
    inline FloatV sample_raw(uint32_t n, uint32_t dim_start) noexcept {
        return uint_to_float01(gray_accumulate(n, dim_start));
    }

    /// Unscrambled point `n` for one dimension, without SIMD.
    /// @param n Point index.
    /// @param dim Zero-based dimension index.
    /// @return Unscrambled coordinate in `[0, 1)`.
    inline float scalar_sample(uint32_t n, uint32_t dim) noexcept {
        uint32_t gray = n ^ (n >> 1), result = 0;
        for (; gray; gray &= gray - 1)
            result ^= sobol_data::DIRECTIONS[dim][std::countr_zero(gray)];
        uint32_t bits = (result >> 9) | 0x3F800000u;
        float f; __builtin_memcpy(&f, &bits, sizeof(f));
        return f - 1.0f;
    }

} // namespace sobol
