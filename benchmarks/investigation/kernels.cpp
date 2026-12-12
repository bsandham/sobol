// Isolated experiments. Only aligned whole tiles, starting at point zero.
#include <sobol/sobol.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <stdexcept>

using namespace sobol;
using namespace std::chrono;
constexpr unsigned tile = 64;
constexpr unsigned reps = 17;

template<class A, class B>
void compare(const char* name, unsigned outputs, unsigned repeats, A original, B candidate) {
    const auto time = [&](auto fn) {
        const auto t = steady_clock::now();
        for (unsigned i = 0; i < repeats; ++i) fn();
        return duration<double,std::nano>(steady_clock::now() - t).count() / (outputs * repeats);
    };
    std::array<double, reps> a, b;
    for (unsigned i = 0; i < reps; ++i) {
        if (i % 2) {
            a[i] = time(original);
            b[i] = time(candidate);
        } else {
            b[i] = time(candidate);
            a[i] = time(original);
        }
    }
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    std::printf("%-14s %.4f -> %.4f ns/coordinate  %.2fx\n",
                name, a[reps/2], b[reps/2], a[reps/2] / b[reps/2]);
}

void random_access() {
    constexpr unsigned n = 1 << 16;
    std::mt19937 rng(711);
    std::vector<uint32_t> indices(n);
    for (auto& i : indices) i = rng();
    std::vector<float> a(n * W), b(n * W);
    const auto original = [&] {
        for (unsigned i = 0; i < n; ++i)
            sample_owen(indices[i], 0, 42).copy_to(a.data()+i*W, stdx::element_aligned);
        asm volatile("" : : "r"(a.data()) : "memory");
    };
    const auto candidate = [&] {
        const auto seeds = derive_seeds(UIntV(42u), make_iota(0));
        for (unsigned i = 0; i < n; ++i) {
            UIntV x(0u);
            for (auto g = indices[i] ^ (indices[i] >> 1); g; g &= g - 1)
                x ^= UIntV(detail::reversed_directions[std::countr_zero(g)].data(), stdx::element_aligned);
            uint_to_float01(reverse_bits(lk_hash(x, seeds))).copy_to(b.data()+i*W, stdx::element_aligned);
        }
        asm volatile("" : : "r"(b.data()) : "memory");
    };
    original();
    candidate();
    if (a != b) throw std::runtime_error("random access mismatch");
    compare("sample_owen", n*W, 1, original, candidate);
}

// Fold the shift and float exponent into the initial state. XORs change
// only the mantissa. A four-point block ends at its first point XOR V1.
void shifted(unsigned dims) {
    const unsigned chunks = dims / W;
    const unsigned n = tile * dims;
    std::vector<float> a(n), b(n);
    Generator<Scramble::DigitalShift> gen(dims, 42);
    std::vector<UIntV> state(chunks), directions(32 * chunks);
    for (unsigned c = 0; c < chunks; ++c) {
        auto shift = derive_seeds(UIntV(42u ^ 0xDEADBEEFu), make_iota(c*W));
        state[c] = (shift >> 9) | UIntV(0x3f800000u);
        for (unsigned j = 0; j < 32; ++j)
            directions[j*chunks+c] = UIntV(sobol_data::DIRECTIONS_T[j]+c*W, stdx::element_aligned) >> 9;
    }
    unsigned index = 0;
    const auto original = [&] {
        gen.generate(tile, a.data());
        asm volatile("" : : "r"(a.data()) : "memory");
    };
    const auto candidate = [&] {
        for (unsigned i = 0; i < tile; i += 4, index += 4) {
            const auto bit = std::countr_zero(index);
            for (unsigned c = 0; c < chunks; ++c) {
                const auto first = index ? state[c] ^ directions[bit*chunks+c] : state[c];
                const auto flip = directions[c];
                const auto last = first ^ directions[chunks+c];
                state[c] = last;
                auto put = [&](unsigned k, UIntV x) {
                    (__builtin_bit_cast(FloatV, x) - FloatV(1.f)).copy_to(
                        b.data()+(i+k)*dims+c*W, stdx::element_aligned);
                };
                put(0, first);
                put(1, first ^ flip);
                put(2, last ^ flip);
                put(3, last);
            }
        }
        asm volatile("" : : "r"(b.data()) : "memory");
    };
    for (int i = 0; i < 512; ++i) {
        original();
        candidate();
        if (a != b) throw std::runtime_error("digital shift mismatch");
    }
    std::printf("D=%3u ", dims);
    compare("shift", n, (1 << 23) / n, original, candidate);
}

int main() {
    std::printf("W=%zu\n", W);
    random_access();
    for (unsigned dims : {8u, 64u, 256u}) if (dims % W == 0) shifted(dims);
}
