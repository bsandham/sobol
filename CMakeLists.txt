cmake_minimum_required(VERSION 3.25)
project(simd_mc_sobol VERSION 0.5.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(SIMD_MC_NATIVE_ARCH "Tune test/benchmark builds for the host CPU" ON)

add_library(simd_mc_sobol INTERFACE)
add_library(simd_mc_sobol::simd_mc_sobol ALIAS simd_mc_sobol)
target_compile_features(simd_mc_sobol INTERFACE cxx_std_23)
target_include_directories(simd_mc_sobol INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

set(SIMD_MC_TUNE -O3)
if(SIMD_MC_NATIVE_ARCH AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    list(APPEND SIMD_MC_TUNE -march=native)
endif()
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(SIMD_MC_TUNE "")
endif()

add_executable(test_sobol src/tests/test_sobol.cpp src/tests/test_path_basis_header.cpp)
target_link_libraries(test_sobol PRIVATE simd_mc_sobol)
target_compile_options(test_sobol PRIVATE ${SIMD_MC_TUNE})

add_executable(bench_sobol benchmarks/bench_sobol.cpp)
target_link_libraries(bench_sobol PRIVATE simd_mc_sobol)
target_compile_options(bench_sobol PRIVATE ${SIMD_MC_TUNE} -DNDEBUG)

enable_testing()
add_test(NAME sobol_tests COMMAND test_sobol)

install(TARGETS simd_mc_sobol EXPORT simd_mc_sobolTargets)
install(DIRECTORY src/sobol DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT simd_mc_sobolTargets
    NAMESPACE simd_mc_sobol::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/simd_mc_sobol)

configure_package_config_file(cmake/simd_mc_sobolConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/simd_mc_sobolConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/simd_mc_sobol)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/simd_mc_sobolConfigVersion.cmake
    COMPATIBILITY SameMajorVersion
    ARCH_INDEPENDENT)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/simd_mc_sobolConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/simd_mc_sobolConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/simd_mc_sobol)

install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/simd_mc_sobol)

if(PROJECT_IS_TOP_LEVEL)
    set(CPACK_GENERATOR TGZ)
    set(CPACK_PACKAGE_FILE_NAME "simd_mc_sobol-${PROJECT_VERSION}-headers")
    set(CPACK_PACKAGE_CHECKSUM SHA256)
    include(CPack)
endif()
