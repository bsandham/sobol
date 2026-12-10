# Contributing

Thanks for helping. This is a small header-only library; the fastest way to get a change
accepted is to keep it small, make the CI green, and add the test that would have caught it.

## Setup

```bash
git clone https://github.com/bsandham/sobol.git
cd sobol
cmake --preset linux-gcc14-release
cmake --build --preset linux-gcc14-release
ctest --preset linux-gcc14-release
```

The presets in `CMakePresets.json` use `/usr/bin/g++-14` and `ccache`; drop `CMAKE_CXX_COMPILER_LAUNCHER`
or use `cmake -S . -B build` if you don't have them. You need GCC 14+ or Clang 18+ and CMake ≥ 3.25.
Bazel works too (`bazel test //...`).

## What CI runs

`.github/workflows/ci.yml` builds and tests with **gcc-14** and **clang-18**, then installs the
CMake package and compiles a tiny `find_package` consumer against it. `.github/workflows/docs.yml`
regenerates the API reference and the docs site. If you change public headers, expect the docs
job to be the one that complains.

## Tests

The test suite is a 60-line home-grown harness (`TEST`, `CHECK`, `CHECK_NEAR`) so the library
stays dependency-free. Add tests in `src/tests/test_sobol.cpp` next to the ones they belong with:

```cpp
TEST(statistics, my_new_property) {
    Generator<> gen(32);
    // ...
    CHECK(condition, "what went wrong: %g", value);
}
```

Run one category while iterating:

```bash
./build/linux-gcc14-release/test_sobol --filter=statistics
```

Please keep these invariants covered if your change touches them:

* Requested coordinates agree across padded, packed, streaming and random-access generation.
* Bulk calls preserve the generator state across split batches, `skip_to()` and index wraparound.
* Owen-scrambled output is uniform and equidistributed enough to pass the statistics tests
* the three `reproducibility` golden hashes stay pinned to their constants — if you change the
  sequence on purpose, say so in the PR description and update all three at once

## Style

* C++23, standard library only — no new dependencies, no build-system-specific code in the headers
* 4 spaces, no tabs, `[[gnu::always_inline]]` on the arithmetic primitives, `noexcept` where the
  current API has it
* match the surrounding formatting rather than reformatting unrelated lines
* `assert` for programmer errors that must vanish in release builds; errors a caller can handle
  deserve a return value

## Benchmarks and direction numbers

* `bench_sobol` is microbenchmark-sensitive: report numbers from a Release build, on an idle
  machine, and include the `ISA:` line the binary prints.
* Never hand-edit `src/sobol/direction_numbers.hpp`. Regenerate it (see
  [the how-to](docs/how-to/regenerate-direction-numbers.md)) and keep the generated file in its
  own commit.

## Docs

Docs are Markdown under `docs/`, built with ProperDocs + Material, with an API reference generated
by Mr.Docs from the headers. To preview locally:

```bash
uv tool install properdocs --with properdocs-theme-mkdocs --with mkdocs-material
scripts/build-docs.sh                   # Mr.Docs + ProperDocs -> site/
properdocs serve                       # http://127.0.0.1:8000
```

`scripts/build-docs.sh` needs the `mrdocs` binary on `PATH` (or `MRDOCS=/path/to/mrdocs`); CI downloads
it from the [Mr.Docs releases](https://github.com/cppalliance/mrdocs/releases).

## Pull requests

* one concern per PR; generated files (direction numbers, docs) in their own commits
* describe *why* in the body, and how you verified it
* if the change alters point values, say it loudly — downstream users treat the sequence as an
  input, not an implementation detail
