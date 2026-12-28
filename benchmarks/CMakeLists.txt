add_executable(wangbench bench_main.c)
target_link_libraries(wangbench PRIVATE numberwang_internal)

add_executable(wangbench_scalar bench_main.c)
target_link_libraries(wangbench_scalar PRIVATE numberwang_internal)
target_compile_definitions(wangbench_scalar PRIVATE NW_BLAS_BACKEND=NW_BLAS_SCALAR)

if(NUMBERWANG_CUDA)
    target_link_libraries(wangbench PRIVATE numberwang_cuda)
endif()

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(wangbench PRIVATE -O3)
    target_compile_options(wangbench_scalar PRIVATE -O3)
endif()
