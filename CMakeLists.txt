cmake_minimum_required(VERSION 3.25)
project(simd_mc_sobol LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_compile_options(
    -O3
    -march=native
    -fopenmp
)

add_library(simd_mc_sobol INTERFACE)
target_include_directories(simd_mc_sobol INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_executable(test_sobol src/tests/test_sobol.cpp)
target_link_libraries(test_sobol PRIVATE simd_mc_sobol)
target_link_options(test_sobol PRIVATE -fopenmp)


add_executable(bench_sobol benchmarks/bench_sobol.cpp)
target_link_libraries(bench_sobol PRIVATE simd_mc_sobol)
target_compile_options(bench_sobol PRIVATE -DNDEBUG)

enable_testing()
add_test(NAME sobol_tests COMMAND test_sobol)