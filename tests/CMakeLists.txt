add_executable(numberwang_test
    test_main.c
    test_status.c
    test_core.c
    test_view.c
    test_convert.c
    test_quant.c
    test_workspace.c
    test_backend.c
    test_blas.c
    test_linalg.c
    test_geom.c
    test_ad.c
    test_ode.c
    test_funm.c
    test_krylov.c
    test_optim.c
    test_isa.c
    test_cuda.c
)
target_link_libraries(numberwang_test PRIVATE numberwang_internal)
add_test(NAME numberwang_unit COMMAND numberwang_test)

add_executable(numberwang_view_only test_view_only.c)
target_link_libraries(numberwang_view_only PRIVATE numberwang_internal)
add_test(NAME numberwang_view_only COMMAND numberwang_view_only)

add_executable(numberwang_convert_only test_convert_only.c)
target_link_libraries(numberwang_convert_only PRIVATE numberwang_internal)
add_test(NAME numberwang_convert_only COMMAND numberwang_convert_only)

add_executable(numberwang_quant_only test_quant_only.c)
target_link_libraries(numberwang_quant_only PRIVATE numberwang_internal)
add_test(NAME numberwang_quant_only COMMAND numberwang_quant_only)

add_executable(numberwang_blas_only test_blas_only.c)
target_link_libraries(numberwang_blas_only PRIVATE numberwang_internal)
add_test(NAME numberwang_blas_only COMMAND numberwang_blas_only)

add_executable(numberwang_linalg_only test_linalg_only.c)
target_link_libraries(numberwang_linalg_only PRIVATE numberwang_internal)
add_test(NAME numberwang_linalg_only COMMAND numberwang_linalg_only)

add_executable(numberwang_geom_only test_geom_only.c)
target_link_libraries(numberwang_geom_only PRIVATE numberwang_internal)
add_test(NAME numberwang_geom_only COMMAND numberwang_geom_only)

add_executable(numberwang_ad_only test_ad_only.c)
target_link_libraries(numberwang_ad_only PRIVATE numberwang_internal)
add_test(NAME numberwang_ad_only COMMAND numberwang_ad_only)

add_executable(numberwang_ode_only test_ode_only.c)
target_link_libraries(numberwang_ode_only PRIVATE numberwang_internal)
add_test(NAME numberwang_ode_only COMMAND numberwang_ode_only)

add_executable(numberwang_funm_only test_funm_only.c)
target_link_libraries(numberwang_funm_only PRIVATE numberwang_internal)
add_test(NAME numberwang_funm_only COMMAND numberwang_funm_only)

add_executable(numberwang_krylov_only test_krylov_only.c)
target_link_libraries(numberwang_krylov_only PRIVATE numberwang_internal)
add_test(NAME numberwang_krylov_only COMMAND numberwang_krylov_only)

add_executable(numberwang_optim_only test_optim_only.c)
target_link_libraries(numberwang_optim_only PRIVATE numberwang_internal)
add_test(NAME numberwang_optim_only COMMAND numberwang_optim_only)

if(NUMBERWANG_CBLAS)
    add_executable(numberwang_cblas_only test_cblas_only.c)
    target_link_libraries(numberwang_cblas_only PRIVATE numberwang_internal)
    add_test(NAME numberwang_cblas_only COMMAND numberwang_cblas_only)

    add_executable(numberwang_cblas_strict test_cblas_strict.c)
    target_link_libraries(numberwang_cblas_strict PRIVATE numberwang_internal)
    target_compile_definitions(numberwang_cblas_strict PRIVATE
        NW_BLAS_BACKEND=NW_BLAS_CBLAS)
    add_test(NAME numberwang_cblas_strict COMMAND numberwang_cblas_strict)

    add_executable(numberwang_cblas_isa test_cblas_isa.c)
    target_link_libraries(numberwang_cblas_isa PRIVATE numberwang_internal)
    target_compile_definitions(numberwang_cblas_isa PRIVATE
        NW_BLAS_BACKEND=NW_BLAS_ISA)
    add_test(NAME numberwang_cblas_isa COMMAND numberwang_cblas_isa)
endif()

if(NUMBERWANG_LAPACK)
    add_executable(numberwang_lapack_only test_lapack_only.c)
    target_link_libraries(numberwang_lapack_only PRIVATE numberwang_internal)
    target_compile_definitions(numberwang_lapack_only PRIVATE
        NW_LAPACK_BACKEND=NW_LAPACK_LAPACK)
    add_test(NAME numberwang_lapack_only COMMAND numberwang_lapack_only)
endif()

if(NUMBERWANG_CUDA)
    add_executable(numberwang_cuda_only test_cuda_only.c)
    target_link_libraries(numberwang_cuda_only PRIVATE numberwang_internal numberwang_cuda)
    add_test(NAME numberwang_cuda_only COMMAND numberwang_cuda_only)
endif()

add_executable(numberwang_number_abi test_number_abi.c)
target_link_libraries(numberwang_number_abi PRIVATE numberwang_internal)
add_test(NAME numberwang_number_abi COMMAND numberwang_number_abi)

add_executable(numberwang_complex test_complex.c)
target_link_libraries(numberwang_complex PRIVATE numberwang_internal)
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(numberwang_complex PRIVATE -ffp-contract=off)
endif()
add_test(NAME numberwang_complex COMMAND numberwang_complex)

add_executable(numberwang_complex_include test_complex_include.c)
target_link_libraries(numberwang_complex_include PRIVATE numberwang_internal)
add_test(NAME numberwang_complex_include COMMAND numberwang_complex_include)

add_executable(numberwang_multi_tu test_multi_tu_a.c test_multi_tu_b.c)
target_link_libraries(numberwang_multi_tu PRIVATE numberwang_internal)
add_test(NAME numberwang_multi_tu COMMAND numberwang_multi_tu)

add_executable(numberwang_regressions test_regressions.c)
target_link_libraries(numberwang_regressions PRIVATE numberwang_internal)
add_test(NAME numberwang_regressions COMMAND numberwang_regressions)

add_executable(numberwang_bench_check test_bench_check.c)
target_link_libraries(numberwang_bench_check PRIVATE numberwang_internal)
add_test(NAME numberwang_bench_check COMMAND numberwang_bench_check)

if(NOT CMAKE_CROSSCOMPILING)
    set(_nw_prefix "${CMAKE_BINARY_DIR}/consumer-prefix")
    add_test(NAME numberwang_install
        COMMAND ${CMAKE_COMMAND} --install "${CMAKE_BINARY_DIR}" --prefix "${_nw_prefix}")
    add_test(NAME numberwang_find_package
        COMMAND ${CMAKE_CTEST_COMMAND}
            --build-and-test
            "${CMAKE_SOURCE_DIR}/tests/consumer"
            "${CMAKE_BINARY_DIR}/consumer-build"
            --build-generator "${CMAKE_GENERATOR}"
            --build-options
                "-DCMAKE_PREFIX_PATH=${_nw_prefix}"
                "-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}"
                "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}"
            --test-command use_nw)
    set_tests_properties(numberwang_install PROPERTIES FIXTURES_SETUP nw_install)
    set_tests_properties(numberwang_find_package PROPERTIES
        FIXTURES_REQUIRED nw_install)
endif()
