cmake_minimum_required(VERSION 3.16)
project(numberwang VERSION 0.1.0 LANGUAGES C
    DESCRIPTION "Header-only C11 numerical substrate")

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(NUMBERWANG_BUILD_TESTS "Build tests" ON)
option(NUMBERWANG_BUILD_BENCHMARKS "Build benchmarks" ON)
option(NUMBERWANG_BUILD_EXAMPLES "Build examples" ON)
option(NUMBERWANG_ENABLE_NATIVE "Host-native CPU flags for tests/benches" ON)
set(NUMBERWANG_SANITIZE "off" CACHE STRING
    "Sanitizer: off, address,undefined, or thread")
set(NUMBERWANG_MEMENTO_SOURCE "" CACHE PATH
    "Optional local memento tree for a future adapter. Empty = disabled.")
option(NUMBERWANG_CBLAS "Link system CBLAS via official cblas.h (R09)" OFF)
option(NUMBERWANG_LAPACK "Link system LAPACKE via official lapacke.h" OFF)
option(NUMBERWANG_CUDA "Build compiled CUDA adapter (cuBLAS / cuSOLVER)" OFF)

add_library(numberwang INTERFACE)
add_library(numberwang::numberwang ALIAS numberwang)
target_include_directories(numberwang INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(numberwang INTERFACE c_std_11)
if(UNIX)
    target_link_libraries(numberwang INTERFACE m)
endif()

# Memento is opt-in and local-only. No network fetch.
if(NUMBERWANG_MEMENTO_SOURCE)
    if(NOT EXISTS "${NUMBERWANG_MEMENTO_SOURCE}/include/memento.h")
        message(FATAL_ERROR "NUMBERWANG_MEMENTO_SOURCE has no include/memento.h")
    endif()
    target_include_directories(numberwang SYSTEM INTERFACE
        "${NUMBERWANG_MEMENTO_SOURCE}/include")
endif()

# Optional CBLAS. Official headers only; no hand-written prototypes (R09).
# Offline default is off. Provider thread counts are never mutated.
if(NUMBERWANG_CBLAS)
    find_package(PkgConfig QUIET)
    set(_nw_cblas_ok FALSE)
    if(PKG_CONFIG_FOUND)
        pkg_check_modules(NW_PC_CBLAS QUIET openblas)
        if(NW_PC_CBLAS_FOUND)
            target_include_directories(numberwang INTERFACE ${NW_PC_CBLAS_INCLUDE_DIRS})
            if(NW_PC_CBLAS_LIBRARY_DIRS)
                target_link_directories(numberwang INTERFACE ${NW_PC_CBLAS_LIBRARY_DIRS})
            endif()
            target_link_libraries(numberwang INTERFACE ${NW_PC_CBLAS_LIBRARIES})
            set(_nw_cblas_ok TRUE)
        endif()
    endif()
    if(NOT _nw_cblas_ok)
        find_path(NUMBERWANG_CBLAS_INCLUDE_DIR cblas.h
            PATHS /usr/include /usr/include/openblas
                  /usr/include/aarch64-linux-gnu
                  /usr/include/x86_64-linux-gnu
            PATH_SUFFIXES openblas openblas-pthread)
        find_library(NUMBERWANG_CBLAS_LIBRARY NAMES openblas cblas blas)
        if(NOT NUMBERWANG_CBLAS_INCLUDE_DIR OR NOT NUMBERWANG_CBLAS_LIBRARY)
            message(FATAL_ERROR
                "NUMBERWANG_CBLAS=ON but cblas.h / CBLAS library were not found")
        endif()
        target_include_directories(numberwang INTERFACE
            ${NUMBERWANG_CBLAS_INCLUDE_DIR})
        target_link_libraries(numberwang INTERFACE ${NUMBERWANG_CBLAS_LIBRARY})
    endif()
    target_compile_definitions(numberwang INTERFACE NW_HAVE_CBLAS=1)
endif()

# Optional LAPACKE. Official headers only; no hand-written prototypes.
# Offline default is off. Provider thread counts are never mutated.
if(NUMBERWANG_LAPACK)
    find_package(PkgConfig QUIET)
    set(_nw_lapack_ok FALSE)
    if(PKG_CONFIG_FOUND)
        pkg_check_modules(NW_PC_LAPACK QUIET lapacke)
        if(NW_PC_LAPACK_FOUND)
            target_include_directories(numberwang INTERFACE ${NW_PC_LAPACK_INCLUDE_DIRS})
            if(NW_PC_LAPACK_LIBRARY_DIRS)
                target_link_directories(numberwang INTERFACE ${NW_PC_LAPACK_LIBRARY_DIRS})
            endif()
            target_link_libraries(numberwang INTERFACE ${NW_PC_LAPACK_LIBRARIES})
            set(_nw_lapack_ok TRUE)
        endif()
    endif()
    if(NOT _nw_lapack_ok)
        find_path(NUMBERWANG_LAPACK_INCLUDE_DIR lapacke.h
            PATHS /usr/include /usr/include/openblas
                  /usr/include/aarch64-linux-gnu
                  /usr/include/x86_64-linux-gnu)
        find_library(NUMBERWANG_LAPACK_LIBRARY NAMES lapacke openblas)
        if(NOT NUMBERWANG_LAPACK_INCLUDE_DIR OR NOT NUMBERWANG_LAPACK_LIBRARY)
            message(FATAL_ERROR
                "NUMBERWANG_LAPACK=ON but lapacke.h / LAPACKE library were not found")
        endif()
        target_include_directories(numberwang INTERFACE
            ${NUMBERWANG_LAPACK_INCLUDE_DIR})
        target_link_libraries(numberwang INTERFACE ${NUMBERWANG_LAPACK_LIBRARY})
    endif()
    target_compile_definitions(numberwang INTERFACE NW_HAVE_LAPACK=1)
endif()

# Optional compiled CUDA adapter. Not on the public INTERFACE. Not AUTO BLAS.
if(NUMBERWANG_CUDA)
    if(CMAKE_VERSION VERSION_LESS "3.18")
        message(FATAL_ERROR "NUMBERWANG_CUDA requires CMake 3.18 or newer")
    endif()
    if(NOT CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA SM list")
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED COMPONENTS cudart cublas cusolver)
    add_library(numberwang_cuda src/cuda/nw_cuda.cu)
    add_library(numberwang::cuda ALIAS numberwang_cuda)
    target_link_libraries(numberwang_cuda
        PUBLIC numberwang CUDA::cudart CUDA::cublas CUDA::cusolver)
    target_compile_definitions(numberwang_cuda PUBLIC NW_HAVE_CUDA=1)
    target_compile_features(numberwang_cuda PUBLIC c_std_11)
    set_target_properties(numberwang_cuda PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
    if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        target_compile_options(numberwang_cuda PRIVATE
            --expt-relaxed-constexpr
            -Xcompiler=-fPIC)
    endif()
endif()

# Internal flags — tests/examples/benches only. Never on the public target.
add_library(numberwang_internal INTERFACE)
target_link_libraries(numberwang_internal INTERFACE numberwang)
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(numberwang_internal INTERFACE
        -Wall -Wextra -Wpedantic
        -Werror
        -Wno-unused-function
    )
    if(NUMBERWANG_ENABLE_NATIVE)
        include(CheckCCompilerFlag)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
            target_compile_options(numberwang_internal INTERFACE -mcpu=native)
        else()
            check_c_compiler_flag("-march=native" HAS_MARCH_NATIVE)
            if(HAS_MARCH_NATIVE)
                target_compile_options(numberwang_internal INTERFACE -march=native)
            endif()
        endif()
    endif()
elseif(MSVC)
    target_compile_options(numberwang_internal INTERFACE /W4)
endif()

if(NOT NUMBERWANG_SANITIZE STREQUAL "off")
    target_compile_options(numberwang_internal INTERFACE
        -fsanitize=${NUMBERWANG_SANITIZE} -fno-omit-frame-pointer -g)
    target_link_options(numberwang_internal INTERFACE
        -fsanitize=${NUMBERWANG_SANITIZE})
endif()

if(NUMBERWANG_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
if(NUMBERWANG_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()
if(NUMBERWANG_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

include(GNUInstallDirs)
install(DIRECTORY include/numberwang DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES include/mathbits/mathbits.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/mathbits)
install(TARGETS numberwang EXPORT numberwang-targets)
if(NUMBERWANG_CUDA)
    install(TARGETS numberwang_cuda EXPORT numberwang-targets)
endif()
install(EXPORT numberwang-targets
    FILE numberwang-targets.cmake
    NAMESPACE numberwang::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/numberwang)

include(CMakePackageConfigHelpers)
configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/numberwang-config.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/numberwang-config.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/numberwang)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/numberwang-config-version.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/numberwang-config.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/numberwang-config-version.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/numberwang)

message(STATUS "")
message(STATUS "numberwang ${PROJECT_VERSION}")
message(STATUS "  tests:       ${NUMBERWANG_BUILD_TESTS}")
message(STATUS "  benchmarks:  ${NUMBERWANG_BUILD_BENCHMARKS}")
message(STATUS "  examples:    ${NUMBERWANG_BUILD_EXAMPLES}")
message(STATUS "  native:      ${NUMBERWANG_ENABLE_NATIVE}")
message(STATUS "  sanitizer:   ${NUMBERWANG_SANITIZE}")
message(STATUS "  cblas:       ${NUMBERWANG_CBLAS}")
message(STATUS "  lapack:      ${NUMBERWANG_LAPACK}")
message(STATUS "  cuda:        ${NUMBERWANG_CUDA}")
if(NUMBERWANG_CUDA)
    message(STATUS "  cuda arch:   ${CMAKE_CUDA_ARCHITECTURES}")
endif()
message(STATUS "  processor:   ${CMAKE_SYSTEM_PROCESSOR}")
message(STATUS "")
