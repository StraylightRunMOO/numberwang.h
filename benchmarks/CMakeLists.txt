add_executable(wangbench bench_main.c)
target_link_libraries(wangbench PRIVATE numberwang_internal)

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(wangbench PRIVATE -O3)
endif()
