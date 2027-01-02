#include "sobol/path_batch.hpp"
#include "sobol/owen_sampler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <thread>
#include <type_traits>
#include <vector>

using namespace sobol;

namespace tf {

    struct TestCase {
        const char* category;
        const char* name;
        void (*fn)();
    };

    inline std::vector<TestCase>& registry() {
        static std::vector<TestCase> r;
        return r;
    }

    struct Register {
        Register(const char* c, const char* n, void (*f)()) {
            registry().push_back({ c, n, f });
        }
    };

    inline int& pass_count() { static int v = 0; return v; }
    inline int& fail_count() { static int v = 0; return v; }
    inline int& current_fails() { static int v = 0; return v; }

} // namespace tf

#define TEST(category, name)                                                 \
    static void test_##name##_fn();                                          \
    static tf::Register reg_##name(#category, #name, &test_##name##_fn);     \
    static void test_##name##_fn()

#define CHECK(cond, ...) do {                                                \
    if (!(cond)) {                                                           \
        std::printf("      [FAIL] " __VA_ARGS__);                            \
        std::printf("\n");                                                   \
        ++tf::fail_count(); ++tf::current_fails();                           \
    } else {                                                                 \
        ++tf::pass_count();                                                  \
    }                                                                        \
} while (0)

#define CHECK_NEAR(a, b, tol, ...) do {                                      \
    double _a = double(a), _b = double(b);                                   \
    if (!(std::abs(_a - _b) < double(tol))) {                                \
        std::printf("      [FAIL] " __VA_ARGS__);                            \
        std::printf("  got=%.10g want=%.10g diff=%.3g tol=%.3g\n",           \
                    _a, _b, _a - _b, double(tol));                           \
        ++tf::fail_count(); ++tf::current_fails();                           \
    } else {                                                                 \
        ++tf::pass_count();                                                  \
    }                                                                        \
} while (0)




static inline uint64_t fnv1a_update(uint64_t h, const void* p, std::size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    for (std::size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}
inline constexpr uint64_t FNV_OFFSET = 14695981039346656037ULL;

// one-sided Kolmogorov-Smirnov statistic vs Uniform[0,1]
static double ks_stat(std::vector<float>& xs) {
    std::sort(xs.begin(), xs.end());
    double D = 0;
    const std::size_t N = xs.size();
    for (std::size_t i = 0; i < N; ++i) {
        const double u = xs[i];
        const double above = double(i + 1) / double(N) - u;
        const double below = u - double(i) / double(N);
        D = std::max(D, std::max(above, below));
    }
    return D;
}



TEST(correctness, scramble_primitives) {
    // reverse_bits: exact reversals and involution, lane by lane.
    const struct { uint32_t in, out; } reversals[] = {
        {0x00000000u, 0x00000000u}, {0x80000000u, 0x00000001u},
        {0x00000001u, 0x80000000u}, {0x12345678u, 0x1e6a2c48u},
        {0xffffffffu, 0xffffffffu},
    };
    for (const auto& c : reversals) {
        const UIntV r = reverse_bits(UIntV(c.in));
        const UIntV rr = reverse_bits(r);
        for (std::size_t lane = 0; lane < W; ++lane) {
            CHECK(r[lane] == c.out, "reverse_bits(%08x) lane %zu = %08x", c.in, lane, r[lane]);
            CHECK(rr[lane] == c.in, "reverse_bits not an involution for %08x lane %zu", c.in, lane);
        }
    }
    // lk_hash / owen_scramble: pinned outputs for fixed inputs, so a
    // constant typo points here instead of failing a golden hash opaquely.
    const struct { uint32_t x, seed, hash, owen; } pinned[] = {
        {0x12345678u, 42u,         0x12e1de86u, 0x687261cdu},
        {0xdeadbeefu, 0xabcdef01u, 0x10a42466u, 0x46421eb9u},
        {0x00000001u, 7u,          0xd13a4886u, 0x904c1f26u},
    };
    for (const auto& c : pinned) {
        const UIntV h = lk_hash(UIntV(c.x), UIntV(c.seed));
        const UIntV o = owen_scramble(UIntV(c.x), UIntV(c.seed));
        const UIntV h2 = lk_hash(UIntV(c.x), UIntV(c.seed));  // determinism
        for (std::size_t lane = 0; lane < W; ++lane) {
            CHECK(h[lane] == c.hash, "lk_hash(%08x, %08x) lane %zu = %08x", c.x, c.seed, lane, h[lane]);
            CHECK(o[lane] == c.owen, "owen_scramble(%08x, %08x) lane %zu = %08x", c.x, c.seed, lane, o[lane]);
            CHECK(h2[lane] == h[lane], "lk_hash not deterministic lane %zu", lane);
        }
    }
    // Lane 0 with base seed 0 derives seed 0, and 0 is a fixed point of the
    // Owen scramble there — correct behaviour, pinned so it is not
    // "fixed" by mistake.
    const UIntV seeds0 = derive_seeds(UIntV(0u), make_iota(0));
    CHECK(seeds0[0] == 0u, "derive_seeds(0, iota)[0] = %08x", seeds0[0]);
    CHECK(owen_scramble(UIntV(0u), seeds0)[0] == 0u,
          "owen_scramble(0, derived seed 0) should stay 0");
    // derive_seeds: pinned lane values, pairwise distinct lanes, and a
    // different dim_start gives different seeds.
    const uint32_t expected42[] = {0x2bdb246du, 0xb4e6702bu, 0x86ac86ebu, 0x29f77741u};
    const UIntV seeds42 = derive_seeds(UIntV(42u), make_iota(0));
    for (std::size_t lane = 0; lane < 4 && lane < W; ++lane)
        CHECK(seeds42[lane] == expected42[lane],
              "derive_seeds(42, iota)[%zu] = %08x", lane, seeds42[lane]);
    const UIntV shifted = derive_seeds(UIntV(42u), make_iota(static_cast<uint32_t>(W)));
    for (std::size_t i = 0; i < W; ++i) {
        CHECK(shifted[i] != seeds42[i], "derive_seeds dim_start 0 vs W agree at lane %zu", i);
        for (std::size_t j = i + 1; j < W; ++j)
            CHECK(seeds42[i] != seeds42[j],
                  "derive_seeds lanes %zu and %zu collide", i, j);
    }
}

TEST(correctness, packed_basis_matches_path_cursor) {
    for (auto mode : {Scramble::None, Scramble::DigitalShift, Scramble::LinearMatrixShift}) {
        for (uint32_t dims : {1u, 2u, 17u, 999u, 1000u}) {
            const PathNet net(dims, 0xabcdef0123456789ULL, mode);
            const auto pairs = net.packed_basis();
            CHECK(pairs.size() == (dims + 1) / 2, "wrong basis size");
            PathNet::Cursor cursor(net);
            auto check_id = [&](uint32_t id) {
                cursor.seek_block(id / W * W);
                for (uint32_t d = 0; d < dims; d += 2) {
                    const auto& pair = pairs[d / 2];
                    uint64_t word = pair.shift;
                    for (auto bits = id; bits; bits &= bits - 1)
                        word ^= pair.delta[std::countr_zero(bits)];
                    const uint32_t lo = cursor.words(d)[id % W];
                    const uint32_t hi = d + 1 < dims ? cursor.words(d + 1)[id % W] : 0;
                    CHECK(uint32_t(word) == lo && uint32_t(word >> 32) == hi,
                          "basis mismatch dims=%u d=%u id=%u", dims, d, id);
                }
            };
            for (uint32_t id : {0u, 0x00ffffffu, 0x01000000u, 0x89abcdefu, ~0u}) check_id(id);
            for (unsigned bit = 0; bit < 32; ++bit) check_id(1u << bit);
        }
    }
}

TEST(correctness, packed_basis_is_an_independent_copy) {
    for (auto mode : {Scramble::None, Scramble::DigitalShift, Scramble::LinearMatrixShift}) {
        const PathNet net(17, 0x123456789abcdef0ULL, mode);
        auto first = net.packed_basis();
        const auto second = net.packed_basis();
        CHECK(first.size() == second.size(), "basis size changed between exports");
        for (std::size_t i = 0; i < first.size(); ++i)
            CHECK(std::memcmp(&first[i], &second[i], sizeof(PathBasis)) == 0,
                  "repeated packed_basis exports differ at pair %zu", i);
        // Mutating one export, then moving a cursor, must not disturb the
        // other export, a fresh export, or the cursor's words.
        for (auto& pair : first) {
            pair.shift ^= ~0ULL;
            for (auto& delta : pair.delta) delta ^= ~0ULL;
        }
        PathNet::Cursor cursor(net);
        const uint32_t id = 0x89abcdefu;
        cursor.advance_block();
        cursor.seek_block(id & ~uint32_t(W - 1));
        const auto fresh = net.packed_basis();
        for (std::size_t i = 0; i < second.size(); ++i)
            CHECK(std::memcmp(&second[i], &fresh[i], sizeof(PathBasis)) == 0,
                  "mutating an export changed the net at pair %zu", i);
        for (uint32_t d = 0; d < 17; d += 2) {
            uint64_t word = second[d / 2].shift;
            for (auto bits = id; bits; bits &= bits - 1)
                word ^= second[d / 2].delta[std::countr_zero(bits)];
            CHECK(uint32_t(word) == cursor.words(d)[id % W],
                  "cursor disturbed by export mutation d=%u", d);
        }
    }
}

TEST(correctness, lms_batch_preserves_seed_order_and_global_bits) {
    const std::array<uint64_t, 8> seeds{0, 42, ~0ULL, 9, 42, 11, 1, 23};
    for (unsigned dims : {1u, 17u, 252u, 999u, 1000u}) {
        for (unsigned last : {65535u, 65536u, ~0u}) {
            const auto batch = detail::packed_lms(dims, seeds, last);
            const auto pairs = (dims + 1) / 2;
            CHECK(batch.size() == seeds.size() * pairs, "batch size");
            for (unsigned r = 0; r < seeds.size(); ++r) {
                const auto ref = PathNet(dims, seeds[r], Scramble::LinearMatrixShift).packed_basis();
                for (unsigned p = 0; p < pairs; ++p) {
                    const auto& actual = batch[r * pairs + p];
                    CHECK(actual.shift == ref[p].shift, "seed order");
                    const unsigned bits = last < 65536 ? 16 : 32;
                    CHECK(std::equal(actual.delta, actual.delta + bits, ref[p].delta),
                          "batch delta mismatch seed=%u pair=%u", r, p);
                }
            }
        }
    }
}

TEST(correctness, packed_lms_restricted_export_zeros_empty_and_rejection) {
    // A restricted export (last_id < 65536) writes only delta[0..15]; the
    // upper deltas must stay zero so consumers can rely on them being inert
    // for every id the export claims to cover.
    const std::array<uint64_t, 3> seeds{0, 42, ~0ULL};
    for (unsigned dims : {1u, 17u, 252u}) {
        const auto batch = detail::packed_lms(dims, seeds, 65535u);
        for (const auto& pair : batch)
            for (unsigned b = 16; b < 32; ++b)
                CHECK(pair.delta[b] == 0, "restricted delta[%u] nonzero dims=%u", b, dims);
    }
    // An empty seed span is a valid batch of nothing.
    const std::span<const uint64_t> no_seeds;
    CHECK(detail::packed_lms(17, no_seeds, 65535u).empty(),
          "empty seed span should give an empty batch");
    CHECK(detail::packed_lms(17, no_seeds, ~0u).empty(),
          "empty seed span should give an empty batch (full export)");
    // Dimension validation matches PathNet: 0 and >1000 throw.
    for (unsigned dims : {0u, 1001u}) {
        bool rejected = false;
        try { (void)detail::packed_lms(dims, seeds, 65535u); }
        catch (const std::invalid_argument&) { rejected = true; }
        CHECK(rejected, "packed_lms dims=%u not rejected", dims);
    }
}

TEST(concurrency, shared_lms_across_the_16_bit_boundary) {
    // Independent v0.4.0 words for the unpaired final dimension.
    const PathNet net(999, 0x123456789abcdef0ULL, Scramble::LinearMatrixShift);
    std::atomic<bool> ok{true};
    auto sample = [&] {
        PathNet::Cursor cursor(net, 65536 - W);
        if (cursor.words(998)[W - 1] != 0x162ce438u) ok = false;
        cursor.advance_block();
        if (cursor.words(998)[0] != 0x404ab135u) ok = false;
        cursor.seek_block(0x80000000u);
        if (cursor.words(998)[0] != 0x4e17f099u) ok = false;
        const auto pair = net.packed_basis().back();
        auto word = pair.shift;
        for (auto delta : pair.delta) word ^= delta;
        if (word != 0xe2621d55u) ok = false;
    };
    std::thread a(sample), b(sample);
    sample();
    a.join();
    b.join();
    CHECK(ok.load(), "LMS changed across a high seek, block advance or export");
}

TEST(concurrency, shared_owen_sampler_and_disjoint_pathnet_blocks) {
    // One const OwenSampler and one DigitalShift PathNet shared by every
    // worker; each worker owns only its index range / cursor position.
    constexpr unsigned workers = 4;
    constexpr uint32_t indices_per_worker = 1024;
    constexpr uint32_t dim_start = 3;
    constexpr uint32_t seed = 0xC0FFEE;
    const OwenSampler sampler(dim_start, seed);

    std::vector<float> sampled(workers * indices_per_worker * W);
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < workers; ++t) {
        threads.emplace_back([&, t] {
            alignas(64) float lanes[W];
            for (uint32_t i = 0; i < indices_per_worker; ++i) {
                const uint32_t n = t * indices_per_worker + i;
                sampler(n).copy_to(lanes, stdx::element_aligned);
                std::copy_n(lanes, W,
                            sampled.data() + (t * indices_per_worker + i) * W);
            }
        });
    }
    for (auto& thread : threads) thread.join();
    threads.clear();

    unsigned mismatches = 0;
    alignas(64) float lanes[W];
    for (uint32_t n = 0; n < workers * indices_per_worker; ++n) {
        sample_owen(n, dim_start, seed).copy_to(lanes, stdx::element_aligned);
        for (unsigned lane = 0; lane < W; ++lane)
            if (sampled[n * W + lane] != lanes[lane]) ++mismatches;
    }
    CHECK(mismatches == 0, "shared OwenSampler: %u mismatched lanes", mismatches);

    constexpr uint32_t dims = 17;
    constexpr unsigned blocks_per_worker = 32;
    const PathNet net(dims, 0x123456789abcdef0ULL, Scramble::DigitalShift);
    // Two dimensions per block: the first, and the unpaired last one.
    std::vector<uint32_t> words(workers * blocks_per_worker * 2 * W);
    for (unsigned t = 0; t < workers; ++t) {
        threads.emplace_back([&, t] {
            PathNet::Cursor cursor(net, t * blocks_per_worker * uint32_t(W));
            for (unsigned b = 0; b < blocks_per_worker; ++b, cursor.advance_block()) {
                auto* out = words.data() + ((t * blocks_per_worker + b) * 2) * W;
                cursor.words(0).copy_to(out, stdx::element_aligned);
                cursor.words(dims - 1).copy_to(out + W, stdx::element_aligned);
            }
        });
    }
    for (auto& thread : threads) thread.join();

    mismatches = 0;
    for (unsigned t = 0; t < workers; ++t) {
        PathNet::Cursor cursor(net, t * blocks_per_worker * uint32_t(W));
        for (unsigned b = 0; b < blocks_per_worker; ++b, cursor.advance_block()) {
            const auto* got = words.data() + ((t * blocks_per_worker + b) * 2) * W;
            for (unsigned lane = 0; lane < W; ++lane) {
                if (got[lane] != cursor.words(0)[lane]) ++mismatches;
                if (got[W + lane] != cursor.words(dims - 1)[lane]) ++mismatches;
            }
        }
    }
    CHECK(mismatches == 0, "disjoint PathNet blocks: %u mismatched words", mismatches);
}

TEST(correctness, path_blocks_across_seeks_and_wrap) {
    for (auto mode : {Scramble::None, Scramble::DigitalShift, Scramble::LinearMatrixShift}) {
        PathNet net(1000, 42, mode);
        PathNet::Cursor cursor(net);
        Generator<Scramble::LinearMatrixShift> lms(1000, 42);
        std::vector<float> ref(W * 1000);
        for (uint32_t first : {256u, 0xffffffe0u, 0u, 0x80000000u}) {
            cursor.seek_block(first);
            for (unsigned b = 0; b < 12; ++b, cursor.advance_block()) {
                const uint32_t start = first + uint32_t(b * W);
                CHECK(cursor.index() == start, "bad anchor");
                if (mode == Scramble::LinearMatrixShift) {
                    lms.skip_to(start);
                    lms.generate_packed(W, ref.data());
                }
                for (uint32_t d : {0u, 1u, 16u, 251u, 999u}) {
                    const auto words = cursor.words(d);
                    for (unsigned i = 0; i < W; ++i) {
                        if (mode == Scramble::LinearMatrixShift) {
                            CHECK(uint_to_float01(words)[i] == ref[i*1000+d], "LMS mismatch");
                        } else {
                            const auto raw = gray_accumulate(start+i, d / W * W);
                            const auto shift = mode == Scramble::None ? 0u :
                                sobol::detail::shift_word(sobol::detail::mix64(42), d);
                            CHECK(words[i] == (raw[d%W] ^ shift), "word mismatch d=%u", d);
                        }
                    }
                }
            }
        }
        bool rejected = false;
        try { cursor.seek_block(1); } catch (const std::invalid_argument&) { rejected = true; }
        CHECK(rejected, "misaligned seek");
    }
}

TEST(correctness, path_net_and_cursor_reject_bad_arguments) {
    // Constructor validation is the only guard against out-of-table direction
    // loads, so pin every rejection, not just the misaligned seek.
    for (uint32_t dims : {0u, 1001u, UINT32_MAX}) {
        bool rejected = false;
        try { (void)PathNet(dims, 42); }
        catch (const std::invalid_argument&) { rejected = true; }
        CHECK(rejected, "PathNet dims=%u not rejected", dims);
    }
    bool rejected = false;
    try { (void)PathNet(16, 42, Scramble::Owen); }
    catch (const std::invalid_argument&) { rejected = true; }
    CHECK(rejected, "PathNet Owen mode not rejected");

    for (uint32_t dims : {1u, 1000u}) {
        const PathNet net(dims, 42);
        CHECK(net.num_dims() == dims, "num_dims=%u dims=%u", net.num_dims(), dims);
        bool cursor_rejected = false;
        try { (void)PathNet::Cursor(net, 1); }
        catch (const std::invalid_argument&) { cursor_rejected = true; }
        CHECK(cursor_rejected, "misaligned Cursor dims=%u not rejected", dims);
    }
}

TEST(correctness, joe_kuo_reference_first_10) {
    const double expected[10][3] = {
        {0.0,    0.0,    0.0},    {0.5,    0.5,    0.5},
        {0.75,   0.25,   0.25},   {0.25,   0.75,   0.75},
        {0.375,  0.375,  0.625},  {0.875,  0.875,  0.125},
        {0.625,  0.125,  0.875},  {0.125,  0.625,  0.375},
        {0.1875, 0.3125, 0.9375}, {0.6875, 0.8125, 0.4375},
    };
    Generator<Scramble::None> gen(3);
    std::vector<float> pt(gen.padded_dims());
    for (int i = 0; i < 10; ++i) {
        gen.next(pt.data());
        for (int d = 0; d < 3; ++d)
            CHECK_NEAR(pt[d], expected[i][d], 1e-6, "i=%d d=%d", i, d + 1);
    }
}

TEST(correctness, streaming_matches_scalar_reference) {
    Generator<Scramble::None> gen(3);
    std::vector<float> pt(gen.padded_dims());
    for (uint32_t n = 0; n < 200; ++n) {
        gen.next(pt.data());
        for (uint32_t d = 0; d < 3; ++d)
            CHECK_NEAR(pt[d], scalar_sample(n, d), 1e-6, "n=%u d=%u", n, d);
    }
}

TEST(correctness, simd_random_access_matches_scalar) {
    alignas(64) float buf[W];
    // Non-zero chunk offsets too: gray_accumulate indexes
    // DIRECTIONS_T[bit][dim_start], so an off-by-chunk error in the offset
    // would pass a dim_start=0-only test. 1000-W ends exactly at the last
    // real dimension for every width.
    for (uint32_t dim_start : {0u, uint32_t(W), 2u * uint32_t(W),
                               1000u - uint32_t(W)}) {
        for (uint32_t n = 0; n < 100; ++n) {
            FloatV v = sample_raw(n, dim_start);
            v.copy_to(buf, stdx::element_aligned);
            for (std::size_t j = 0; j < W; ++j)
                CHECK_NEAR(buf[j], scalar_sample(n, dim_start + uint32_t(j)),
                    1e-6, "n=%u d=%u", n, dim_start + uint32_t(j));
        }
    }
}

TEST(correctness, scalar_sample_matches_sample_raw_at_high_dimensions) {
    // Cross-check DIRECTIONS[dim][bit] (scalar_sample) against
    // DIRECTIONS_T[bit][dim] (sample_raw) at dimensions the low-dimension
    // reference tests never reach. d=999 is the last real dimension; its
    // chunk start depends on W, so derive it rather than assuming a width.
    alignas(64) float buf[W];
    for (uint32_t d : {100u, 500u, 999u}) {
        const uint32_t dim_start = d - d % uint32_t(W);
        for (uint32_t n : {0u, 1u, 2u, 17u, 1000u}) {
            sample_raw(n, dim_start).copy_to(buf, stdx::element_aligned);
            CHECK(scalar_sample(n, d) == buf[d % W],
                  "n=%u d=%u dim_start=%u", n, d, dim_start);
        }
    }
}

TEST(correctness, direction_tables_are_transposes) {
    // The generated header carries both layouts; a transposition or padding
    // slip would otherwise surface only indirectly through golden hashes.
    // Count mismatches instead of CHECKing per entry so a broken table
    // reports its first bad cell, not 32k lines.
    uint32_t mismatches = 0, first_d = 0, first_b = 0;
    for (uint32_t d = 0; d < sobol_data::PADDED_DIMS; ++d) {
        for (uint32_t b = 0; b < sobol_data::NUM_BITS; ++b) {
            if (sobol_data::DIRECTIONS[d][b] != sobol_data::DIRECTIONS_T[b][d]) {
                if (mismatches == 0) { first_d = d; first_b = b; }
                ++mismatches;
            }
        }
    }
    CHECK(mismatches == 0,
          "%u transpose mismatches, first at d=%u b=%u: %08x vs %08x",
          mismatches, first_d, first_b,
          sobol_data::DIRECTIONS[first_d][first_b],
          sobol_data::DIRECTIONS_T[first_b][first_d]);

    uint32_t nonzero_padding = 0;
    for (uint32_t d = sobol_data::NUM_DIMS; d < sobol_data::PADDED_DIMS; ++d)
        for (uint32_t b = 0; b < sobol_data::NUM_BITS; ++b)
            nonzero_padding += sobol_data::DIRECTIONS[d][b] != 0u;
    CHECK(nonzero_padding == 0, "%u non-zero padding entries",
          nonzero_padding);

    // Dimension 0 is the van der Corput sequence: v_b = 2^-(b+1).
    for (uint32_t b = 0; b < sobol_data::NUM_BITS; ++b)
        CHECK(sobol_data::DIRECTIONS[0][b] == (1u << (31 - b)),
              "DIRECTIONS[0][%u]=%08x", b, sobol_data::DIRECTIONS[0][b]);
}

TEST(correctness, random_access_full_width_indices) {
    std::mt19937 rng(771);
    for (unsigned i = 0; i < 4096; ++i) {
        const uint32_t n = rng(), d = rng() % (1001 - W), seed = rng();
        const auto raw = gray_accumulate(n, d);
        const auto ref = uint_to_float01(owen_scramble(raw, derive_seeds(UIntV(seed), make_iota(d))));
        CHECK(stdx::all_of(sample_owen(n, d, seed) == ref), "Owen index %u", n);
        for (unsigned j = 0; j < W; ++j)
            CHECK(scalar_sample(n, d+j) == uint_to_float01(raw)[j], "scalar index %u", n);
    }
}

TEST(correctness, prepared_owen_matches_random_access) {
    std::mt19937 rng(711);
    for (uint32_t d : {0u, 3u, uint32_t(sobol_data::NUM_DIMS - W)}) {
        const uint32_t seed = rng();
        const OwenSampler sample(d, seed);
        const auto check = [&](uint32_t n) {
            CHECK(stdx::all_of(sample(n) == sample_owen(n, d, seed)),
                  "prepared Owen mismatch n=%u d=%u", n, d);
        };
        for (unsigned b = 0; b < 32; ++b) check(1u << b);
        check(0);
        check(UINT32_MAX);
        for (unsigned i = 0; i < 4096; ++i) check(rng());
    }
    for (uint32_t d : {uint32_t(sobol_data::NUM_DIMS - W + 1), UINT32_MAX}) {
        bool rejected = false;
        try { (void)OwenSampler(d, 0); }
        catch (const std::invalid_argument&) { rejected = true; }
        CHECK(rejected, "invalid dimension block d=%u", d);
    }
}

TEST(correctness, index_zero_is_origin_unscrambled) {
    for (uint32_t D : {1u, 7u, uint32_t(W), uint32_t(W) + 1u,
        2u * uint32_t(W), 500u}) {
        Generator<Scramble::None> gen(D);
        std::vector<float> pt(gen.padded_dims());
        gen.next(pt.data());
        for (uint32_t d = 0; d < D; ++d)
            CHECK(pt[d] == 0.0f, "D=%u d=%u val=%.8f", D, d, pt[d]);
    }
}

TEST(correctness, dim_boundary_variants) {
    const std::vector<uint32_t> dims = {
        1u, uint32_t(W) - 1u, uint32_t(W), uint32_t(W) + 1u,
        2u * uint32_t(W), 2u * uint32_t(W) + 1u,
    };
    for (uint32_t D : dims) {
        if (D == 0 || D > 1000u) continue;
        Generator<Scramble::Owen> gen(D, 12345);
        std::vector<float> pt(gen.padded_dims());
        for (uint32_t i = 0; i < 256; ++i) {
            gen.next(pt.data());
            for (uint32_t d = 0; d < D; ++d)
                CHECK(pt[d] >= 0.0f && pt[d] < 1.0f,
                    "D=%u i=%u d=%u val=%.8f", D, i, d, pt[d]);
        }
    }
}

TEST(correctness, padded_dims_and_padding_lanes) {
    // padded_dims() rounds the requested dimension count up to a whole
    // number of SIMD vectors. D=1000 only pads past 1000 when W does not
    // divide 1000 (W=16 pads to 1008; W=4 and W=8 land exactly on 1000).
    for (uint32_t D : {1u, uint32_t(W) - 1u, uint32_t(W), uint32_t(W) + 1u,
                       2u * uint32_t(W), 1000u}) {
        Generator<Scramble::None> gen(D);
        const uint32_t want = ((D + uint32_t(W) - 1u) / uint32_t(W)) * uint32_t(W);
        CHECK(gen.padded_dims() == want,
            "D=%u padded_dims=%u want=%u", D, gen.padded_dims(), want);
        CHECK(gen.num_dims() == D, "D=%u num_dims=%u", D, gen.num_dims());
    }
    // Trailing lanes below dimension 1000 hold real direction numbers and
    // are documented as padding to ignore, but any lanes past the table
    // (1000..padded_dims, present only when W=16) come from all-zero
    // direction rows, so for the unscrambled generator they must stay
    // exactly 0.0f for every point.
    Generator<Scramble::None> gen(1000);
    std::vector<float> pt(gen.padded_dims());
    for (uint32_t i = 0; i < 16; ++i) {
        gen.next(pt.data());
        for (uint32_t d = 1000; d < gen.padded_dims(); ++d)
            CHECK(pt[d] == 0.0f, "i=%u padding d=%u val=%.8f", i, d, pt[d]);
    }
}

TEST(correctness, power_of_two_index_boundary) {
    for (uint32_t k = 1; k <= 12; ++k) {
        const uint32_t target = (1u << k) - 2u;
        Generator<Scramble::None> gen(4);
        gen.skip_to(target);
        std::vector<float> p(gen.padded_dims());
        for (uint32_t n = target; n < target + 4; ++n) {
            gen.next(p.data());
            for (uint32_t d = 0; d < 4; ++d)
                CHECK_NEAR(p[d], scalar_sample(n, d), 1e-6,
                    "around 2^%u n=%u d=%u", k, n, d);
        }
    }
    // Owen variant: the boundary targets are where the highest Gray-code bit
    // flips, and the Owen path additionally re-hashes the rebuilt state, so
    // compare against the random-access entry point rather than scalar_sample.
    for (uint32_t k = 1; k <= 12; ++k) {
        const uint32_t target = (1u << k) - 2u;
        Generator<Scramble::Owen> gen(8, 42);
        gen.skip_to(target);
        std::vector<float> p(gen.padded_dims());
        for (uint32_t n = target; n < target + 4; ++n) {
            gen.next(p.data());
            for (uint32_t base = 0; base < gen.num_dims(); base += W) {
                const auto ref = sample_owen(n, base, 42);
                for (uint32_t lane = 0; lane < W && base + lane < gen.num_dims(); ++lane) {
                    const auto d = base + lane;
                    CHECK(p[d] == ref[lane],
                        "Owen around 2^%u n=%u d=%u got=%.8f want=%.8f",
                        k, n, d, p[d], ref[lane]);
                }
            }
        }
    }
}

template <Scramble Mode>
static void check_skip_to_matches_sequential(uint32_t seed) {
    Generator<Mode> g1(16, seed), g2(16, seed);
    std::vector<float> p1(g1.padded_dims()), p2(g2.padded_dims());
    for (uint32_t i = 0; i < 50; ++i) g1.next(p1.data());
    g2.skip_to(50);
    for (uint32_t i = 0; i < 20; ++i) {
        g1.next(p1.data()); g2.next(p2.data());
        for (uint32_t d = 0; d < 16; ++d)
            CHECK_NEAR(p1[d], p2[d], 1e-7, "mode=%d i=%u d=%u", int(Mode), i + 50, d);
    }
}

TEST(correctness, skip_to_matches_sequential) {
    // skip_to rebuilds only state_ from the direction numbers, leaving the
    // Owen seeds / digital-shift masks untouched, so a seed/state mix-up in a
    // scrambled mode would pass a None-only test.
    check_skip_to_matches_sequential<Scramble::None>(0);
    check_skip_to_matches_sequential<Scramble::DigitalShift>(42);
    check_skip_to_matches_sequential<Scramble::Owen>(42);
    check_skip_to_matches_sequential<Scramble::LinearMatrixShift>(42);
}

TEST(correctness, skip_to_zero_equals_fresh) {
    Generator<Scramble::None> gen(8);
    std::vector<float> pt(gen.padded_dims());
    for (uint32_t i = 0; i < 37; ++i) gen.next(pt.data());
    gen.skip_to(0);
    CHECK(gen.index() == 0u, "index after skip_to(0) = %u", gen.index());
    gen.next(pt.data());
    for (uint32_t d = 0; d < 8; ++d)
        CHECK(pt[d] == 0.0f, "d=%u val=%.8f", d, pt[d]);
}

TEST(correctness, skip_to_backwards_same_index_and_after_reset) {
    // skip_to rebuilds state_ from zero, so it should be direction-independent
    // and idempotent: going backwards, re-skipping to the current index, and
    // skipping after reset() must all match a fresh generator skipped to the
    // same target.
    Generator<Scramble::Owen> gen(16, 42);
    std::vector<float> pt(gen.padded_dims());
    for (uint32_t i = 0; i < 100; ++i) gen.next(pt.data());

    auto check_continuation = [&](uint32_t target) {
        Generator<Scramble::Owen> fresh(16, 42);
        fresh.skip_to(target);
        std::vector<float> a(gen.padded_dims()), b(fresh.padded_dims());
        CHECK(gen.index() == target, "index = %u, want %u", gen.index(), target);
        for (uint32_t i = 0; i < 20; ++i) {
            gen.next(a.data()); fresh.next(b.data());
            for (uint32_t d = 0; d < 16; ++d)
                CHECK(a[d] == b[d],
                    "target=%u i=%u d=%u a=%.8f b=%.8f", target, i, d, a[d], b[d]);
        }
    };

    gen.skip_to(37);  // backwards from 100
    gen.skip_to(37);  // same index again
    check_continuation(37);
    gen.skip_to(37);  // backwards again after consuming the continuation
    check_continuation(37);
    gen.reset();
    gen.skip_to(10);
    check_continuation(10);
}

// reset() only clears index_ and restores state_ from the initial state,
// so the shifted modes are the interesting case: their seed-derived
// initial state must come back exactly, whether the generator advanced
// sequentially or arrived mid-sequence via skip_to.
template <Scramble Mode>
void check_reset_reproduces_fresh_sequence() {
    Generator<Mode> g1(16, 99), g2(16, 99);
    std::vector<float> a(g1.padded_dims()), b(g2.padded_dims());
    for (uint32_t i = 0; i < 37; ++i) g1.next(a.data());
    g1.reset();
    CHECK(g1.index() == 0u, "index after reset = %u", g1.index());
    for (uint32_t i = 0; i < 10; ++i) {
        g1.next(a.data()); g2.next(b.data());
        for (uint32_t d = 0; d < 16; ++d)
            CHECK(a[d] == b[d], "post-reset i=%u d=%u a=%.8f b=%.8f",
                i, d, a[d], b[d]);
    }
    g1.skip_to(500);
    g1.reset();
    CHECK(g1.index() == 0u, "index after skip_to+reset = %u", g1.index());
    g2.reset();
    for (uint32_t i = 0; i < 10; ++i) {
        g1.next(a.data()); g2.next(b.data());
        for (uint32_t d = 0; d < 16; ++d)
            CHECK(a[d] == b[d], "post-skip-reset i=%u d=%u a=%.8f b=%.8f",
                i, d, a[d], b[d]);
    }
}

TEST(correctness, reset_reproduces_fresh_sequence) {
    check_reset_reproduces_fresh_sequence<Scramble::None>();
    check_reset_reproduces_fresh_sequence<Scramble::DigitalShift>();
    check_reset_reproduces_fresh_sequence<Scramble::LinearMatrixShift>();
    check_reset_reproduces_fresh_sequence<Scramble::Owen>();
}

// LMS directions 16-31 are filled lazily on first use at index >= 2^16.
// Crossing that boundary sequentially -- by every emission path, and from
// two copies made before it (the copies share the deferred fill) -- must
// match a fresh generator skipped straight to the same start.
TEST(correctness, lms_generator_crosses_deferred_fill_boundary) {
    constexpr uint32_t dims = 17, start = 65530, count = 20;
    for (uint32_t seed : {42u, 0x9e3779b9u}) {
        Generator<Scramble::LinearMatrixShift> reference(dims, seed);
        reference.skip_to(start);
        const std::size_t stride = reference.padded_dims();
        std::vector<float> expected(count * stride);
        for (uint32_t i = 0; i < count; ++i)
            reference.next(expected.data() + i * stride);

        auto check_padded = [&](const std::vector<float>& got, const char* path) {
            CHECK(got == expected, "LMS boundary seed=%u path=%s", seed, path);
        };

        Generator<Scramble::LinearMatrixShift> by_next(dims, seed);
        by_next.skip_to(start);
        std::vector<float> got(count * stride);
        for (uint32_t i = 0; i < count; ++i)
            by_next.next(got.data() + i * stride);
        check_padded(got, "next");
        CHECK(by_next.index() == start + count, "next index %u", by_next.index());

        Generator<Scramble::LinearMatrixShift> by_generate(dims, seed);
        by_generate.skip_to(start);
        by_generate.generate(count, got.data());
        check_padded(got, "generate");

        Generator<Scramble::LinearMatrixShift> by_packed(dims, seed);
        by_packed.skip_to(start);
        std::vector<float> packed(count * dims);
        by_packed.generate_packed(count, packed.data());
        bool packed_matches = true;
        for (uint32_t i = 0; i < count; ++i)
            packed_matches &= std::equal(packed.begin() + i * dims,
                packed.begin() + (i + 1) * dims, expected.begin() + i * stride);
        CHECK(packed_matches, "LMS boundary seed=%u path=generate_packed", seed);

        Generator<Scramble::LinearMatrixShift> by_stream(dims, seed);
        by_stream.skip_to(start);
        std::vector<float> streamed;
        streamed.reserve(count * stride);
        by_stream.generate_stream(count, [&](const float* pt) {
            streamed.insert(streamed.end(), pt, pt + stride);
        });
        check_padded(streamed, "generate_stream");

        // Copy before the boundary: the first copy to cross triggers the
        // shared upper-half fill, the second must see it completed.
        Generator<Scramble::LinearMatrixShift> original(dims, seed);
        original.skip_to(start);
        Generator<Scramble::LinearMatrixShift> copy = original;
        for (auto* gen : {&original, &copy}) {
            for (uint32_t i = 0; i < count; ++i)
                gen->next(got.data() + i * stride);
            check_padded(got, "copy");
            CHECK(gen->index() == start + count, "copy index %u", gen->index());
        }
    }
}

TEST(correctness, batch_generate_matches_sequential) {
    for (uint32_t dims : {8u, 16u, 32u}) {
        for (uint32_t start : {0u, 16u, 17u, 0xfffffff0u}) {
            for (uint32_t count : {0u, 1u, 2u, 3u, 5u, 6u, 7u, 9u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u}) {
                Generator<> sequential(dims, 42), batched(dims, 42);
                sequential.skip_to(start);
                batched.skip_to(start);
                const auto stride = batched.padded_dims();
                std::vector<float> point(stride), batch(count * stride);
                batched.generate(count, batch.data());
                for (uint32_t i = 0; i < count; ++i) {
                    sequential.next(point.data());
                    CHECK(std::equal(point.begin(), point.end(), batch.begin() + i * stride),
                        "batch parity for dims=%u start=%u count=%u point=%u", dims, start, count, i);
                }
                CHECK(batched.index() == sequential.index(), "batch index parity for dims=%u", dims);
            }
        }
    }
}

// The batch test above is Owen-only; the None, DigitalShift and
// LinearMatrixShift branches of generate() need the same parity check
// against sequential next() so a future fast path in any branch has a
// regression net. LinearMatrixShift shares the generate_shift_block path
// with DigitalShift but over prepared directions, and the wraparound start
// pins that path across the 2^32 index boundary.
template <Scramble Mode>
static void check_batch_generate_matches_sequential(uint32_t seed) {
    for (uint32_t start : {0u, 17u, 0xfffffff0u}) {
        for (uint32_t count : {0u, 1u, 3u, 4u, 5u, 9u, 65u}) {
            Generator<Mode> sequential(16, seed), batched(16, seed);
            sequential.skip_to(start);
            batched.skip_to(start);
            const auto stride = batched.padded_dims();
            std::vector<float> point(stride), batch(count * stride);
            batched.generate(count, batch.data());
            for (uint32_t i = 0; i < count; ++i) {
                sequential.next(point.data());
                CHECK(std::equal(point.begin(), point.end(), batch.begin() + i * stride),
                    "batch parity start=%u count=%u point=%u", start, count, i);
            }
            CHECK(batched.index() == sequential.index(),
                "batch index parity start=%u count=%u", start, count);
        }
    }
}

TEST(correctness, batch_generate_matches_sequential_unscrambled_and_shifted) {
    check_batch_generate_matches_sequential<Scramble::None>(0);
    check_batch_generate_matches_sequential<Scramble::DigitalShift>(42);
    check_batch_generate_matches_sequential<Scramble::LinearMatrixShift>(42);
}

// generate_stream() is a separate code path (staging buffer, UNROLL_K
// blocks, tail via next()): it must agree with generate() point for point,
// including the first-point special case and the K-block boundaries.
template <Scramble Mode>
static void check_generate_stream_matches_batch(uint32_t n_points, uint32_t seed,
    uint32_t D = 16, uint32_t start = 0) {
    Generator<Mode> g1(D, seed), g2(D, seed);
    g1.skip_to(start);
    g2.skip_to(start);
    const std::size_t stride = g1.padded_dims();
    std::vector<float> batch(n_points * stride);
    g1.generate(n_points, batch.data());
    std::vector<float> streamed;
    streamed.reserve(n_points * stride);
    uint32_t seen = 0;
    g2.generate_stream(n_points, [&](const float* pt) {
        streamed.insert(streamed.end(), pt, pt + stride);
        ++seen;
    });
    CHECK(seen == n_points, "streamed %u of %u points", seen, n_points);
    CHECK(streamed.size() == batch.size(), "streamed size %zu batch size %zu",
        streamed.size(), batch.size());
    for (std::size_t i = 0; i < batch.size(); ++i)
        CHECK(streamed[i] == batch[i], "i=%zu streamed=%.8f batch=%.8f",
            i, streamed[i], batch[i]);
}

TEST(correctness, stream_callback_state_on_exception) {
    for (uint32_t start : {0u, 1u, 4u, 0xfffffffdu, 0xfffffffcu}) {
        Generator<> g(7, 43);
        g.skip_to(start);
        unsigned seen = 0;
        try {
            g.generate_stream(12, [&](const float*) {
                if (++seen == 3) throw 1;
            });
        } catch (int) {}
        CHECK(seen == 3 && g.index() == start + 4 + (start == 0), "group at %u", start);
        const auto expected = sample_owen(g.index(), 0, 43);
        std::vector<float> next(g.padded_dims());
        g.next(next.data());
        CHECK(next.front() == expected[0], "resume at %u", start);
    }
}

TEST(correctness, generate_stream_matches_batch) {
    for (uint32_t n_points : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 9u, 17u}) {
        check_generate_stream_matches_batch<Scramble::None>(n_points, 0);
        check_generate_stream_matches_batch<Scramble::DigitalShift>(n_points, 42);
        check_generate_stream_matches_batch<Scramble::LinearMatrixShift>(n_points, 42);
        check_generate_stream_matches_batch<Scramble::Owen>(n_points, 42);
    }
    check_generate_stream_matches_batch<Scramble::Owen>(17, 42, 2, 0xfffffffau);
}

template <Scramble Mode>
static void check_packed_matches_next() {
    for (uint32_t dims : {1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 10u, 11u, 12u,
                          15u, 16u, 17u, 19u, 23u, 64u, 120u, 1000u}) {
        for (uint32_t start : {0u, 1u, 3u, 17u, 0x80000001u, 0xffffffe8u, 0xfffffffau}) {
            Generator<Mode> packed(dims, 0xa1b2c3d4u), sequential(dims, 0xa1b2c3d4u);
            packed.skip_to(start);
            sequential.skip_to(start);
            const auto stride = packed.padded_dims();
            std::vector<float> point(stride), padded(5 * stride);
            for (uint32_t count : {0u, 1u, 4u, 8u, 9u, 16u, 33u, 257u}) {
                std::vector<float> result(count * dims + 2, -1.0f);
                packed.generate_packed(count, result.data() + 1);
                CHECK(result.front() == -1.0f && result.back() == -1.0f,
                    "packed buffer overrun for dims=%u count=%u", dims, count);
                bool matches = true;
                for (uint32_t i = 0; i < count; ++i) {
                    sequential.next(point.data());
                    matches &= std::equal(point.begin(), point.begin() + dims,
                        result.begin() + 1 + i * dims);
                }
                CHECK(matches, "packed parity for dims=%u start=%u count=%u", dims, start, count);

                packed.generate(5, padded.data());
                for (uint32_t i = 0; i < 5; ++i) {
                    sequential.next(point.data());
                    CHECK(std::equal(point.begin(), point.end(), padded.begin() + i * stride),
                        "padded parity after packed generation for dims=%u start=%u", dims, start);
                }
                CHECK(packed.index() == sequential.index(), "index parity for dims=%u", dims);
            }
        }
    }
}

TEST(correctness, packed_matches_next_and_preserves_state) {
    check_packed_matches_next<Scramble::None>();
    check_packed_matches_next<Scramble::DigitalShift>();
    check_packed_matches_next<Scramble::Owen>();
    check_packed_matches_next<Scramble::LinearMatrixShift>();
}

// generate(0) / generate_stream(0) must be no-ops: no points emitted, no
// index advance, no buffer writes, no consumer call. The early-return
// guards in generate_owen_to_buffer and generate_stream pin this; without
// them the Owen path could emit point 0 on an empty request.
template <Scramble Mode>
static void check_zero_generate_is_noop(uint32_t seed) {
    constexpr uint32_t D = 16;
    for (bool mid_sequence : {false, true}) {
        Generator<Mode> g(D, seed);
        const std::size_t stride = g.padded_dims();
        std::vector<float> buf(stride, 12345.0f);
        const std::vector<float> sentinel = buf;
        if (mid_sequence) {
            std::vector<float> tmp(stride);
            for (uint32_t i = 0; i < 37; ++i) g.next(tmp.data());
        }
        const uint32_t before = g.index();
        g.generate(0, buf.data());
        CHECK(g.index() == before, "generate(0) advanced index %u -> %u",
            before, g.index());
        CHECK(buf == sentinel, "generate(0) wrote to the output buffer");
        uint32_t calls = 0;
        g.generate_stream(0, [&](const float*) { ++calls; });
        CHECK(calls == 0u, "generate_stream(0) invoked the consumer %u times", calls);
        CHECK(g.index() == before, "generate_stream(0) advanced index %u -> %u",
            before, g.index());
    }
}

TEST(correctness, zero_generate_is_noop) {
    check_zero_generate_is_noop<Scramble::None>(0);
    check_zero_generate_is_noop<Scramble::DigitalShift>(12345);
    check_zero_generate_is_noop<Scramble::LinearMatrixShift>(12345);
    check_zero_generate_is_noop<Scramble::Owen>(42);
}

TEST(reproducibility, modes_produce_distinct_sequences) {
    constexpr uint32_t D = 8;
    Generator<Scramble::None> g0(D);
    Generator<Scramble::DigitalShift> g1(D, 12345);
    Generator<Scramble::Owen> g2(D, 12345);
    std::vector<float> p0(g0.padded_dims()), p1(g1.padded_dims()),
        p2(g2.padded_dims());
    g0.next(p0.data()); g1.next(p1.data()); g2.next(p2.data());
    g0.next(p0.data()); g1.next(p1.data()); g2.next(p2.data());
    int diff01 = 0, diff02 = 0, diff12 = 0;
    for (uint32_t d = 0; d < D; ++d) {
        if (std::abs(p0[d] - p1[d]) > 1e-6) ++diff01;
        if (std::abs(p0[d] - p2[d]) > 1e-6) ++diff02;
        if (std::abs(p1[d] - p2[d]) > 1e-6) ++diff12;
    }
    CHECK(diff01 >= int(D) / 2, "None vs DigitalShift: %d/%u dims differ", diff01, D);
    CHECK(diff02 >= int(D) / 2, "None vs Owen: %d/%u dims differ", diff02, D);
    CHECK(diff12 >= int(D) / 2, "DigitalShift vs Owen: %d/%u dims differ", diff12, D);
}

TEST(reproducibility, owen_seeds_produce_distinct_sequences) {
    Generator<Scramble::Owen> g1(8, 100), g2(8, 200);
    std::vector<float> p1(g1.padded_dims()), p2(g2.padded_dims());
    g1.next(p1.data()); g2.next(p2.data());
    g1.next(p1.data()); g2.next(p2.data());
    bool any_diff = false;
    for (uint32_t d = 0; d < 8; ++d)
        if (std::abs(p1[d] - p2[d]) > 1e-7) { any_diff = true; break; }
    CHECK(any_diff, "seeds 100 vs 200 produce identical output");
}

TEST(reproducibility, none_ignores_seed_and_digital_shift_seeds_differ) {
    // The constructor documents the seed as ignored by Scramble::None; pin
    // that, and that DigitalShift actually uses it (mirroring the Owen test
    // above).
    constexpr uint32_t D = 16, N = 64;
    Generator<Scramble::None> n1(D, 100), n2(D, 200);
    Generator<Scramble::DigitalShift> s1(D, 100), s2(D, 200);
    std::vector<float> pn1(n1.padded_dims()), pn2(n2.padded_dims());
    std::vector<float> ps1(s1.padded_dims()), ps2(s2.padded_dims());
    bool shift_differs = false;
    for (uint32_t i = 0; i < N; ++i) {
        n1.next(pn1.data()); n2.next(pn2.data());
        s1.next(ps1.data()); s2.next(ps2.data());
        for (uint32_t d = 0; d < D; ++d) {
            CHECK(pn1[d] == pn2[d],
                  "None seed leaked at point %u dim %u: %g vs %g", i, d,
                  double(pn1[d]), double(pn2[d]));
            if (ps1[d] != ps2[d]) shift_differs = true;
        }
    }
    CHECK(shift_differs,
          "DigitalShift seeds 100 vs 200 produce identical output");
}

TEST(reproducibility, path_net_none_ignores_seed_and_shifted_seeds_differ) {
    // Mirror the Generator seed contract for the path API: the seed must not
    // leak into a None net (its shifts stay zero), and both shifted modes
    // must actually use it. D=17 also covers the unpaired final dimension.
    constexpr uint32_t D = 17;
    const PathNet n1(D, uint64_t{100}, Scramble::None);
    const PathNet n2(D, uint64_t{200}, Scramble::None);
    const auto basis1 = n1.packed_basis();
    const auto basis2 = n2.packed_basis();
    CHECK(basis1.size() == basis2.size(), "None basis size depends on seed");
    for (std::size_t i = 0; i < basis1.size(); ++i)
        CHECK(std::memcmp(&basis1[i], &basis2[i], sizeof(PathBasis)) == 0,
              "None seed leaked into packed_basis pair %zu", i);
    PathNet::Cursor c1(n1), c2(n2);
    for (uint32_t block : {0u, uint32_t(W), 65536u, 0x89abcde0u}) {
        c1.seek_block(block & ~uint32_t(W - 1));
        c2.seek_block(block & ~uint32_t(W - 1));
        for (uint32_t d = 0; d < D; ++d)
            for (std::size_t lane = 0; lane < W; ++lane)
                CHECK(c1.words(d)[lane] == c2.words(d)[lane],
                      "None seed leaked into cursor words block %u dim %u lane %zu",
                      block, d, lane);
    }
    for (auto mode : {Scramble::DigitalShift, Scramble::LinearMatrixShift}) {
        const auto shifted1 = PathNet(D, uint64_t{100}, mode).packed_basis();
        const auto shifted2 = PathNet(D, uint64_t{200}, mode).packed_basis();
        bool differs = false;
        for (std::size_t i = 0; i < shifted1.size(); ++i)
            if (std::memcmp(&shifted1[i], &shifted2[i], sizeof(PathBasis)) != 0)
                differs = true;
        CHECK(differs, "shifted PathNet seeds 100 vs 200 produce identical basis");
    }
}

TEST(reproducibility, owen_streaming_matches_random_access) {
    alignas(64) float ra[W];
    // dim_start=0 plus later chunks: sample_owen offsets into the reversed
    // direction rows and derive_seeds' iota by dim_start, neither of which a
    // first-chunk-only comparison exercises. 1000-W ends exactly at the last
    // real dimension for every width.
    for (uint32_t dim_start : {0u, uint32_t(W), 2u * uint32_t(W),
                               1000u - uint32_t(W)}) {
        Generator<Scramble::Owen> gen(dim_start + uint32_t(W), 42);
        std::vector<float> pt(gen.padded_dims());
        for (uint32_t n = 0; n < 100; ++n) {
            gen.next(pt.data());
            FloatV v = sample_owen(n, dim_start, 42);
            v.copy_to(ra, stdx::element_aligned);
            for (std::size_t d = 0; d < W; ++d)
                CHECK_NEAR(pt[dim_start + d], ra[d], 1e-6,
                    "n=%u d=%zu", n, dim_start + d);
        }
    }
}

namespace golden {
    constexpr uint32_t D = 32;
    constexpr uint32_t N = 1u << 14;
}

TEST(reproducibility, golden_hash_scramble_none) {
    Generator<Scramble::None> gen(golden::D);
    std::vector<float> pt(gen.padded_dims());
    uint64_t h = FNV_OFFSET;
    for (uint32_t i = 0; i < golden::N; ++i) {
        gen.next(pt.data());
        h = fnv1a_update(h, pt.data(), golden::D * sizeof(float));
    }
    constexpr uint64_t EXPECTED = 0x87cf3d075d732849;  // pinned from a W=4 build; W-independent
    CHECK(h == EXPECTED, "golden hash drift: got 0x%016llx want 0x%016llx",
        (unsigned long long)h, (unsigned long long)EXPECTED);
}

TEST(reproducibility, golden_hash_scramble_owen) {
    Generator<Scramble::Owen> gen(golden::D, 0xC0FFEE);
    std::vector<float> pt(gen.padded_dims());
    uint64_t h = FNV_OFFSET;
    for (uint32_t i = 0; i < golden::N; ++i) {
        gen.next(pt.data());
        h = fnv1a_update(h, pt.data(), golden::D * sizeof(float));
    }
    constexpr uint64_t EXPECTED = 0x8de7bd99f5f39bb2;  // pinned from a W=4 build; W-independent
    CHECK(h == EXPECTED, "golden hash drift: got 0x%016llx want 0x%016llx",
        (unsigned long long)h, (unsigned long long)EXPECTED);
}

TEST(reproducibility, golden_hash_scramble_digital_shift) {
    Generator<Scramble::DigitalShift> gen(golden::D, 0xC0FFEE);
    std::vector<float> pt(gen.padded_dims());
    uint64_t h = FNV_OFFSET;
    for (uint32_t i = 0; i < golden::N; ++i) {
        gen.next(pt.data());
        h = fnv1a_update(h, pt.data(), golden::D * sizeof(float));
    }
    constexpr uint64_t EXPECTED = 0x551239379a51b812;  // pinned from a W=4 build; W-independent
    CHECK(h == EXPECTED, "golden hash drift: got 0x%016llx want 0x%016llx",
        (unsigned long long)h, (unsigned long long)EXPECTED);
}

TEST(reproducibility, golden_hash_scramble_linear_matrix_shift) {
    Generator<Scramble::LinearMatrixShift> gen(golden::D, 0xC0FFEE);
    std::vector<float> pt(gen.padded_dims());
    uint64_t h = FNV_OFFSET;
    for (uint32_t i = 0; i < golden::N; ++i) {
        gen.next(pt.data());
        h = fnv1a_update(h, pt.data(), golden::D * sizeof(float));
    }
    constexpr uint64_t EXPECTED = 0x8ea0e2ce0d8c12dc;  // pinned from a W=4 build; W-independent
    CHECK(h == EXPECTED, "golden hash drift: got 0x%016llx want 0x%016llx",
        (unsigned long long)h, (unsigned long long)EXPECTED);
}

TEST(statistics, owen_uniformity_range_and_mean) {
    constexpr uint32_t N = 1u << 14;
    Generator<Scramble::Owen> gen(8, 42);
    std::vector<float> pt(gen.padded_dims());
    double sum[8] = {};
    for (uint32_t i = 0; i < N; ++i) {
        gen.next(pt.data());
        for (uint32_t d = 0; d < 8; ++d) {
            sum[d] += pt[d];
            CHECK(pt[d] >= 0.0f && pt[d] < 1.0f,
                "i=%u d=%u val=%.8f", i, d, pt[d]);
        }
    }
    for (uint32_t d = 0; d < 8; ++d)
        CHECK_NEAR(sum[d] / N, 0.5, 0.01, "dim %u mean", d);
}

TEST(statistics, linear_matrix_strata_and_replay) {
    constexpr uint32_t n = 1024, dims = 17;
    std::vector<float> values(n * dims), replay(values.size());
    Generator<Scramble::LinearMatrixShift> g(dims, 72);
    g.generate_packed(n, values.data());
    // The two-dimensional Rainbow net uses only a prefix of a SIMD block.
    // Skipping the padded matrices must leave both requested dimensions intact.
    PathNet net(2, 72, Scramble::LinearMatrixShift);
    PathNet::Cursor cursor(net);
    for (unsigned i = 0; i < n; i += W, cursor.advance_block()) {
        for (unsigned d = 0; d < net.num_dims(); ++d) {
            const auto points = uint_to_float01(cursor.words(d));
            for (unsigned lane = 0; lane < W; ++lane)
                CHECK(points[lane] == values[(i + lane) * dims + d], "LMS prefix i=%u d=%u", i + lane, d);
        }
    }
    for (unsigned d = 0; d < dims; ++d) {
        std::array<bool, n> used{};
        for (unsigned i = 0; i < n; ++i) {
            const auto cell = unsigned(values[i*dims+d] * n);
            CHECK(cell < n && !used.at(cell), "repeated cell d=%u i=%u", d, i);
            used.at(cell) = true;
        }
    }
    g.reset();
    g.generate_packed(n, replay.data());
    CHECK(replay == values, "reset mismatch");
    Generator<Scramble::LinearMatrixShift>(dims, 73).generate_packed(n, replay.data());
    CHECK(replay != values, "different seeds");
}

TEST(statistics, digital_shift_uniformity_mean) {
    constexpr uint32_t N = 1u << 14;
    Generator<Scramble::DigitalShift> gen(8, 77);
    std::vector<float> pt(gen.padded_dims());
    double sum[8] = {};
    for (uint32_t i = 0; i < N; ++i) {
        gen.next(pt.data());
        for (uint32_t d = 0; d < 8; ++d) sum[d] += pt[d];
    }
    for (uint32_t d = 0; d < 8; ++d)
        CHECK_NEAR(sum[d] / N, 0.5, 0.01, "dim %u mean", d);
}

TEST(statistics, kolmogorov_smirnov_marginals) {
    constexpr uint32_t N = 1u << 14, D = 16;
    Generator<Scramble::Owen> gen(D, 42);
    std::vector<float> pt(gen.padded_dims());
    std::vector<std::vector<float>> cols(D);
    for (auto& c : cols) c.reserve(N);
    for (uint32_t i = 0; i < N; ++i) {
        gen.next(pt.data());
        for (uint32_t d = 0; d < D; ++d) cols[d].push_back(pt[d]);
    }
    double worst = 0;
    for (uint32_t d = 0; d < D; ++d) {
        double k = ks_stat(cols[d]);
        worst = std::max(worst, k);
        CHECK(k < 0.005, "dim %u KS=%.5f", d, k);
    }
    std::printf("      [info] worst marginal KS over %u dims = %.6f "
        "(MC 99%% crit ~ %.4f)\n",
        D, worst, 1.628 / std::sqrt(double(N)));
}

TEST(statistics, kolmogorov_smirnov_marginals_digital_shift) {
    constexpr uint32_t N = 1u << 14, D = 16;
    Generator<Scramble::DigitalShift> gen(D, 42);
    std::vector<float> pt(gen.padded_dims());
    std::vector<std::vector<float>> cols(D);
    for (auto& c : cols) c.reserve(N);
    for (uint32_t i = 0; i < N; ++i) {
        gen.next(pt.data());
        for (uint32_t d = 0; d < D; ++d) cols[d].push_back(pt[d]);
    }
    double worst = 0;
    for (uint32_t d = 0; d < D; ++d) {
        double k = ks_stat(cols[d]);
        worst = std::max(worst, k);
        CHECK(k < 0.005, "dim %u KS=%.5f", d, k);
    }
    std::printf("      [info] worst DigitalShift marginal KS over %u dims "
        "= %.6f (MC 99%% crit ~ %.4f)\n",
        D, worst, 1.628 / std::sqrt(double(N)));
}

TEST(statistics, kolmogorov_smirnov_marginals_linear_matrix_shift) {
    constexpr uint32_t N = 1u << 14, D = 16;
    Generator<Scramble::LinearMatrixShift> gen(D, 42);
    std::vector<float> pt(gen.padded_dims());
    std::vector<std::vector<float>> cols(D);
    for (auto& c : cols) c.reserve(N);
    for (uint32_t i = 0; i < N; ++i) {
        gen.next(pt.data());
        for (uint32_t d = 0; d < D; ++d) cols[d].push_back(pt[d]);
    }
    double worst = 0;
    for (uint32_t d = 0; d < D; ++d) {
        double k = ks_stat(cols[d]);
        worst = std::max(worst, k);
        CHECK(k < 0.005, "dim %u KS=%.5f", d, k);
    }
    std::printf("      [info] worst LinearMatrixShift marginal KS over %u dims "
        "= %.6f (MC 99%% crit ~ %.4f)\n",
        D, worst, 1.628 / std::sqrt(double(N)));
}

TEST(statistics, projection_2d_stratification) {
    constexpr uint32_t k = 16;
    constexpr uint32_t N = k * k * 64;
    const double expected_count = double(N) / double(k * k);
    Generator<Scramble::Owen> gen(32, 7);
    std::vector<float> pt(gen.padded_dims());
    const std::pair<uint32_t, uint32_t> pairs[] = {
        {0, 1}, {2, 3}, {0, 10}, {5, 25}, {15, 30}
    };
    std::vector<std::vector<uint32_t>> bins(5, std::vector<uint32_t>(k * k, 0));
    for (uint32_t i = 0; i < N; ++i) {
        gen.next(pt.data());
        for (std::size_t p = 0; p < 5; ++p) {
            const uint32_t bx = std::min(uint32_t(pt[pairs[p].first] * k), k - 1);
            const uint32_t by = std::min(uint32_t(pt[pairs[p].second] * k), k - 1);
            ++bins[p][bx * k + by];
        }
    }
    for (std::size_t p = 0; p < 5; ++p) {
        const uint32_t mn = *std::min_element(bins[p].begin(), bins[p].end());
        const uint32_t mx = *std::max_element(bins[p].begin(), bins[p].end());
        const double dev = std::max(double(mx) - expected_count,
            expected_count - double(mn)) / expected_count;
        CHECK(dev < 0.25,
            "pair (%u,%u) min=%u max=%u exp=%.1f dev=%.1f%%",
            pairs[p].first, pairs[p].second, mn, mx, expected_count, dev * 100);
    }
}

TEST(statistics, projection_2d_high_dimensions) {
    constexpr uint32_t k = 16;
    constexpr uint32_t N = k * k * 64;
    const double expected_count = double(N) / double(k * k);
    Generator<Scramble::Owen> gen(1000, 7);
    std::vector<float> pt(gen.padded_dims());
    std::vector<uint32_t> bins(k * k, 0);
    for (uint32_t i = 0; i < N; ++i) {
        gen.next(pt.data());
        const uint32_t bx = std::min(uint32_t(pt[500] * k), k - 1);
        const uint32_t by = std::min(uint32_t(pt[999] * k), k - 1);
        ++bins[bx * k + by];
    }
    const uint32_t mn = *std::min_element(bins.begin(), bins.end());
    const uint32_t mx = *std::max_element(bins.begin(), bins.end());
    const double dev = std::max(double(mx) - expected_count,
        expected_count - double(mn)) / expected_count;
    CHECK(dev < 0.25,
        "pair (500,999) min=%u max=%u exp=%.1f dev=%.1f%%",
        mn, mx, expected_count, dev * 100);
}

TEST(statistics, qmc_convergence_product_integrand) {
    constexpr uint32_t D = 4;
    constexpr double exact = 1.0 / 16.0;
    constexpr uint32_t N = 1u << 16;
    Generator<Scramble::Owen> gen(D, 2024);
    std::vector<float> pt(gen.padded_dims());
    double sum = 0;
    for (uint32_t i = 0; i < N; ++i) {
        gen.next(pt.data());
        double p = 1.0;
        for (uint32_t d = 0; d < D; ++d) p *= pt[d];
        sum += p;
    }
    const double est = sum / N;
    const double err = std::abs(est - exact);
    // MC 1-sigma at N=2^16 for this integrand is ~3.6e-4; Owen-Sobol should beat 1e-3 comfortably.
    CHECK(err < 1e-3, "err=%.3e est=%.8f exact=%.8f", err, est, exact);
    std::printf("      [info] int(prod x_i) D=%u N=%u err=%.3e "
        "(MC 1-sigma ~3.6e-4)\n", D, N, err);
}

template <Scramble S>
static double rmse_product_integrand(uint32_t D, uint32_t N, uint32_t M,
    double exact) {
    double sse = 0;
    for (uint32_t s = 0; s < M; ++s) {
        Generator<S> gen(D, s + 1);
        std::vector<float> pt(gen.padded_dims());
        double sum = 0;
        for (uint32_t i = 0; i < N; ++i) {
            gen.next(pt.data());
            double p = 1.0;
            for (uint32_t d = 0; d < D; ++d) p *= pt[d];
            sum += p;
        }
        const double err = sum / N - exact;
        sse += err * err;
    }
    return std::sqrt(sse / M);
}

TEST(statistics, qmc_rmse_improves_superlinearly_with_N) {
    constexpr uint32_t D = 2, M = 16;
    constexpr double exact = 0.25;
    const double r_small = rmse_product_integrand<Scramble::Owen>(D, 1u << 10, M, exact);
    const double r_large = rmse_product_integrand<Scramble::Owen>(D, 1u << 14, M, exact);
    const double speedup = r_small / r_large;
    CHECK(speedup >= 8.0,
        "RMSE ratio N=1024 -> N=16384 = %.2fx (MC baseline 4x)", speedup);
    std::printf("      [info] RMSE(N=1024) = %.3e, RMSE(N=16384) = %.3e, "
        "speedup = %.2fx\n", r_small, r_large, speedup);
}

TEST(statistics, owen_competitive_with_digital_shift) {
    // On smooth integrands Owen should be no worse than digital shift.
    constexpr uint32_t D = 4, N = 1u << 12, M = 32;
    constexpr double exact = 1.0 / 16.0;
    const double r_owen =
        rmse_product_integrand<Scramble::Owen>(D, N, M, exact);
    const double r_ds =
        rmse_product_integrand<Scramble::DigitalShift>(D, N, M, exact);
    std::printf("      [info] RMSE over %u seeds: Owen=%.3e DS=%.3e "
        "ratio=%.2fx\n", M, r_owen, r_ds, r_ds / r_owen);
    // Slack factor of 1.5 since neither mode dominates on every integrand.
    CHECK(r_owen <= r_ds * 1.5, "Owen RMSE lagging DS on smooth integrand");
}

TEST(statistics, high_dimensional_range_check) {
    Generator<Scramble::Owen> gen(1000, 12345);
    std::vector<float> pt(gen.padded_dims());
    for (uint32_t i = 0; i < 1024; ++i) {
        gen.next(pt.data());
        for (uint32_t d = 0; d < 1000; ++d)
            CHECK(pt[d] >= 0.0f && pt[d] < 1.0f,
                "i=%u d=%u val=%.8f", i, d, pt[d]);
    }
}

TEST(concurrency, free_functions_deterministic_under_parallelism) {
    constexpr uint32_t N = 4096;
    constexpr uint32_t seed = 0xBEEF;

    std::vector<float> ref(N);
    {
        alignas(64) float tmp[W];
        for (uint32_t i = 0; i < N; ++i) {
            FloatV v = sample_owen(i, 0, seed);
            v.copy_to(tmp, stdx::element_aligned);
            ref[i] = tmp[0];
        }
    }

    std::vector<float> par(N);
    std::atomic<uint32_t> counter{ 0 };
    const unsigned nt = std::max(2u, std::thread::hardware_concurrency());
    std::vector<std::thread> threads;
    threads.reserve(nt);
    for (unsigned t = 0; t < nt; ++t) {
        threads.emplace_back([&]() {
            alignas(64) float local[W];
            for (;;) {
                const uint32_t i = counter.fetch_add(1, std::memory_order_relaxed);
                if (i >= N) return;
                FloatV v = sample_owen(i, 0, seed);
                v.copy_to(local, stdx::element_aligned);
                par[i] = local[0];
            }
            });
    }
    for (auto& t : threads) t.join();
    for (uint32_t i = 0; i < N; ++i)
        CHECK(ref[i] == par[i], "i=%u ref=%.8f par=%.8f", i, ref[i], par[i]);
}


int main(int argc, char** argv) {
    const char* filter = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--filter=", 9) == 0 && argv[i][9] != '\0') {
            filter = argv[i] + 9;
        } else {
            std::fprintf(stderr, "Usage: %s [--filter=<category>]\n", argv[0]);
            return 2;
        }
    }
    if (filter) {
        bool any = false;
        for (const auto& tc : tf::registry())
            if (std::strcmp(tc.category, filter) == 0) any = true;
        if (!any) {
            std::fprintf(stderr,
                "No tests in category '%s'.\nUsage: %s [--filter=<category>]\n",
                filter, argv[0]);
            return 2;
        }
    }

    std::printf("Sobol test suite  (SIMD width W = %zu, %zu tests registered)\n\n",
        W, tf::registry().size());

    const char* current_cat = "";
    int tests_run = 0, tests_failed = 0;
    for (const auto& tc : tf::registry()) {
        if (filter && std::strcmp(tc.category, filter) != 0) continue;
        if (std::strcmp(current_cat, tc.category) != 0) {
            current_cat = tc.category;
            std::printf("[%s]\n", tc.category);
        }
        tf::current_fails() = 0;
        const auto t0 = std::chrono::steady_clock::now();
        tc.fn();
        const auto t1 = std::chrono::steady_clock::now();
        const double ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        const char* verdict = tf::current_fails() > 0 ? "FAIL" : "ok";
        std::printf("  %-54s %-4s  (%6.1f ms)\n", tc.name, verdict, ms);
        ++tests_run;
        if (tf::current_fails() > 0) ++tests_failed;
    }
    std::printf("\nSummary: %d tests run, %d failed  |  "
        "%d assertions passed, %d failed\n",
        tests_run, tests_failed, tf::pass_count(), tf::fail_count());
    return tests_failed > 0 ? 1 : 0;
}
