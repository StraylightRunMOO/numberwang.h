#include "../benchmarks/bench_check.h"
#include <stdio.h>

int main(void) {
    float a[4];
    float b[4];
    float y[3];
    float A[4];
    float B[4];
    float C[4];
    float M[4];
    float L[4];
    size_t idx = 99;
    float bg = 0.0f, br = 0.0f;
    size_t bi = 99, bj = 99;

    if (!nw_bench_close_f32(1.0f, 1.0f, 1.0f)) {
        printf("FAIL exact match\n");
        return 1;
    }
    if (nw_bench_close_f32(1.0f, 2.0f, 1.0f)) {
        printf("FAIL 1 vs 2 should reject\n");
        return 1;
    }
    if (nw_bench_close_f32(1.0f, 1.0f + 1.0e-8f, 1.0f) == 0) {
        printf("FAIL tiny delta should pass\n");
        return 1;
    }
    if (nw_bench_close_f32(1.0f, 1.1f, 1.0f)) {
        printf("FAIL 10%% relative should reject\n");
        return 1;
    }
    if (nw_bench_close_f32(1.0f, INFINITY, 1.0f)) {
        printf("FAIL inf should reject\n");
        return 1;
    }

    a[0] = 1.0f;
    a[1] = 2.0f;
    a[2] = 3.0f;
    a[3] = 4.0f;
    b[0] = 1.0f;
    b[1] = 2.0f;
    b[2] = 3.0f;
    b[3] = 4.0f;
    if (!nw_bench_allclose_f32(a, b, 4, 4.0f, &idx, &bg, &br)) {
        printf("FAIL allclose match\n");
        return 1;
    }
    a[2] = 1.0e30f;
    if (nw_bench_allclose_f32(a, b, 4, 4.0f, &idx, &bg, &br)) {
        printf("FAIL oversized C[2] should reject\n");
        return 1;
    }
    if (idx != 2) {
        printf("FAIL mismatch index %zu\n", idx);
        return 1;
    }

    y[0] = 1.0f;
    y[1] = 2.0f;
    y[2] = 3.0f;
    a[0] = 1.0f;
    a[1] = 2.0f;
    a[2] = 3.0f;
    b[0] = 1.0f;
    b[1] = 2.0f;
    b[2] = 3.0f;
    nw_bench_ref_axpy_f32(2.0f, a, b, y, 3);
    if (y[0] != 3.0f || y[1] != 6.0f || y[2] != 9.0f) {
        printf("FAIL ref axpy %g %g %g\n", y[0], y[1], y[2]);
        return 1;
    }

    A[0] = 1.0f;
    A[1] = 2.0f;
    A[2] = 3.0f;
    A[3] = 4.0f;
    B[0] = 5.0f;
    B[1] = 6.0f;
    B[2] = 7.0f;
    B[3] = 8.0f;
    nw_bench_ref_gemm_nn_f32(A, B, C, 2, 2, 2);
    if (C[0] != 19.0f || C[1] != 22.0f || C[2] != 43.0f || C[3] != 50.0f) {
        printf("FAIL ref gemm %g %g %g %g\n", C[0], C[1], C[2], C[3]);
        return 1;
    }

    /* A = [[2,1],[1,2]], L = [[sqrt2, 0],[1/sqrt2, sqrt(1.5)]] */
    M[0] = 2.0f;
    M[1] = 1.0f;
    M[2] = 1.0f;
    M[3] = 2.0f;
    L[0] = 1.41421356f;
    L[1] = 99.0f; /* upper ignored */
    L[2] = 0.70710678f;
    L[3] = 1.22474487f;
    if (!nw_bench_chol_recons_f32(M, L, 2, 2.0f, &bi, &bj)) {
        printf("FAIL chol recons at %zu %zu\n", bi, bj);
        return 1;
    }
    L[2] = 0.0f;
    if (nw_bench_chol_recons_f32(M, L, 2, 2.0f, &bi, &bj)) {
        printf("FAIL chol recons should reject broken L\n");
        return 1;
    }

    return 0;
}
