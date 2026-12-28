#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "numberwang/numberwang.h"
#include "test_common.h"
#include <stdint.h>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#ifndef MAP_ANONYMOUS
#ifdef MAP_ANON
#define MAP_ANONYMOUS MAP_ANON
#endif
#endif
#endif

static uint32_t rng_state = 0xC0FFEEu;

static uint32_t rng_u32(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state;
}

static float rng_f32(void) {
    return (float)((int)(rng_u32() % 65u) - 32) / 4.0f;
}

static double rng_f64(void) {
    return (double)((int)(rng_u32() % 65u) - 32) / 4.0;
}

static int near_f32(float a, float b, float scale) {
    float tol = 64.0f * FLT_EPSILON * (1.0f + fabsf(scale) + fabsf(b));
    if (tol < 1e-5f) {
        tol = 1e-5f;
    }
    return fabsf(a - b) <= tol;
}

static int near_f64(double a, double b, double scale) {
    double tol = 64.0 * DBL_EPSILON * (1.0 + fabs(scale) + fabs(b));
    if (tol < 1e-12) {
        tol = 1e-12;
    }
    return fabs(a - b) <= tol;
}

static int test_blas1(void) {
    float x[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    float y[8] = {10, 20, 30, 40, 50, 60, 70, 80};
    float pad[16];
    float d;
    float nrm;
    nw_vec_f32 vx, vy, vp;
    nw_cvec_f32 cx, cy;
    size_t i;

    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vx, x, 4), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vy, y, 4), NW_OK);
    cx = nw_vec_f32_as_const(vx);
    cy = nw_vec_f32_as_const(vy);

    ASSERT_EQ_STATUS(nw_dot_f32(cx, cy, &d), NW_OK);
    ASSERT_NEAR(d, 1 * 10 + 2 * 20 + 3 * 30 + 4 * 40, 1e-5);

    ASSERT_EQ_STATUS(nw_axpy_f32(2.0f, cx, vy), NW_OK);
    ASSERT_NEAR(y[0], 12.0f, 1e-6);
    ASSERT_NEAR(y[3], 48.0f, 1e-6);

    ASSERT_EQ_STATUS(nw_scal_f32(0.5f, vx), NW_OK);
    ASSERT_NEAR(x[0], 0.5f, 1e-6);
    ASSERT_NEAR(x[3], 2.0f, 1e-6);

    ASSERT_EQ_STATUS(nw_copy_f32(cy, vx), NW_OK);
    ASSERT_NEAR(x[1], y[1], 1e-6);

    x[0] = 3.0f; x[1] = 4.0f;
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vx, x, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_nrm2_f32(nw_vec_f32_as_const(vx), &nrm), NW_OK);
    ASSERT_NEAR(nrm, 5.0f, 1e-5);

    x[0] = 1e20f; x[1] = 1e20f;
    ASSERT_EQ_STATUS(nw_nrm2_f32(nw_vec_f32_as_const(vx), &nrm), NW_OK);
    ASSERT(isfinite(nrm));
    ASSERT_NEAR(nrm / 1e20f, sqrtf(2.0f), 1e-5f);

    x[0] = 1e-20f; x[1] = 1e-20f;
    ASSERT_EQ_STATUS(nw_nrm2_f32(nw_vec_f32_as_const(vx), &nrm), NW_OK);
    ASSERT(nrm > 0.0f);
    ASSERT_NEAR(nrm / 1e-20f, sqrtf(2.0f), 1e-4f);

    for (i = 0; i < 16; ++i) {
        pad[i] = (float)i;
    }
    ASSERT_EQ_STATUS(nw_vec_f32_make(&vp, pad, 16, 0, 4, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_fill_f32(vp, 9.0f), NW_OK);
    ASSERT_NEAR(pad[0], 9.0f, 0);
    ASSERT_NEAR(pad[3], 9.0f, 0);
    ASSERT_NEAR(pad[6], 9.0f, 0);
    ASSERT_NEAR(pad[9], 9.0f, 0);
    ASSERT_NEAR(pad[1], 1.0f, 0);
    ASSERT_NEAR(pad[2], 2.0f, 0);

    {
        float zb[1] = {42.0f};
        float empty_dot = 99.0f;
        nw_vec_f32 z;
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&z, zb, 0), NW_OK);
        ASSERT_EQ_STATUS(nw_dot_f32(nw_vec_f32_as_const(z), nw_vec_f32_as_const(z), &empty_dot), NW_OK);
        ASSERT_NEAR(empty_dot, 0.0f, 0);
        ASSERT_EQ_STATUS(nw_axpy_f32(3.0f, nw_vec_f32_as_const(z), z), NW_OK);
    }

    ASSERT_EQ_STATUS(nw_dot_f32(cx, cy, NULL), NW_INVALID_ARGUMENT);
    return 0;
}

static int test_r10_gemv_beta0(void) {
    float A[6] = {1, 2, 3, 4, 5, 6};
    float x[3] = {1, 1, 1};
    float y[2];
    nw_mat_f32 a;
    nw_vec_f32 vx, vy;
    y[0] = NAN;
    y[1] = NAN;
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, 2, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vx, x, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vy, y, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_gemv_f32(NW_NO_TRANS, 1.0f, nw_mat_f32_as_const(a),
                                 nw_vec_f32_as_const(vx), 0.0f, vy), NW_OK);
    ASSERT(isfinite(y[0]) && isfinite(y[1]));
    ASSERT_NEAR(y[0], 6.0f, 1e-6);
    ASSERT_NEAR(y[1], 15.0f, 1e-6);
    return 0;
}

static int test_r06_shape(void) {
    float A[6] = {1, 2, 3, 4, 5, 6};
    float B[6] = {1, 0, 0, 1, 0, 0};
    float C[4] = {9, 9, 9, 9};
    nw_mat_f32 a, b, c;
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, 2, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&b, B, 2, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&c, C, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                                 nw_mat_f32_as_const(a), nw_mat_f32_as_const(b),
                                 1.0f, c), NW_INVALID_SHAPE);
    ASSERT_NEAR(C[0], 9.0f, 0);
    ASSERT_NEAR(C[3], 9.0f, 0);
    return 0;
}

static int test_r02_transpose_gemm(void) {
    float A[6] = {1, 2, 3, 4, 5, 6}; /* 2x3 */
    float B[6] = {1, 0, 0, 1, 0, 0}; /* 2x3, used as B^T 3x2 via transpose view */
    float C[4];
    nw_mat_f32 a, b, bt, c;
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, 2, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&b, B, 2, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_transpose(&b, &bt), NW_OK);
    ASSERT(bt.rows == 3 && bt.cols == 2);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&c, C, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                                 nw_mat_f32_as_const(a), nw_mat_f32_as_const(bt),
                                 0.0f, c), NW_OK);
    /* A * B^T with B = [[1,0,0],[1,0,0]], B^T = [[1,1],[0,0],[0,0]]
       A B^T = [[1,1],[4,4]] */
    ASSERT_NEAR(nw_mat_f32_get(&c, 0, 0), 1.0f, 1e-6);
    ASSERT_NEAR(nw_mat_f32_get(&c, 0, 1), 1.0f, 1e-6);
    ASSERT_NEAR(nw_mat_f32_get(&c, 1, 0), 4.0f, 1e-6);
    ASSERT_NEAR(nw_mat_f32_get(&c, 1, 1), 4.0f, 1e-6);
    return 0;
}

static int test_gemv_trans_pad(void) {
    float A[12];
    float x[2] = {1, 2};
    float y[3];
    nw_mat_f32 a;
    nw_vec_f32 vx, vy;
    size_t i;
    for (i = 0; i < 12; ++i) {
        A[i] = 0.0f;
    }
    /* 3x2 row-major padded rs=4 */
    A[0] = 1; A[1] = 2;
    A[4] = 3; A[5] = 4;
    A[8] = 5; A[9] = 6;
    ASSERT_EQ_STATUS(nw_mat_f32_make(&a, A, 12, 0, 3, 2, 4, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vx, x, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vy, y, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_gemv_f32(NW_NO_TRANS, 1.0f, nw_mat_f32_as_const(a),
                                 nw_vec_f32_as_const(vx), 0.0f, vy), NW_OK);
    ASSERT_NEAR(y[0], 5.0f, 1e-6);
    ASSERT_NEAR(y[1], 11.0f, 1e-6);
    ASSERT_NEAR(y[2], 17.0f, 1e-6);
    ASSERT_EQ_STATUS(nw_gemv_f32(NW_TRANS, 1.0f, nw_mat_f32_as_const(a),
                                 nw_vec_f32_as_const(vy), 0.0f, vx), NW_OK);
    ASSERT_NEAR(x[0], 1 * 5 + 3 * 11 + 5 * 17, 1e-4);
    ASSERT_NEAR(x[1], 2 * 5 + 4 * 11 + 6 * 17, 1e-4);
    return 0;
}

static int test_axpy_columns(void) {
    float M[12];
    nw_mat_f32 a;
    nw_vec_f32 c0, c1;
    size_t i;
    for (i = 0; i < 12; ++i) {
        M[i] = (float)i;
    }
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, M, 3, 4), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_col(&a, 0, &c0), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_col(&a, 1, &c1), NW_OK);
    ASSERT_EQ_STATUS(nw_axpy_f32(1.0f, nw_vec_f32_as_const(c0), c1), NW_OK);
    ASSERT_NEAR(M[1], 0 + 1, 1e-6);   /* row0 col1 was 1, + col0 0 */
    ASSERT_NEAR(M[5], 5 + 4, 1e-6);
    ASSERT_NEAR(M[9], 9 + 8, 1e-6);
    ASSERT_NEAR(M[0], 0.0f, 0);
    return 0;
}

static int test_ger_syrk_symv(void) {
    float A[9];
    float x[3] = {1, 2, 3};
    float y[3] = {4, 5, 6};
    float S[9];
    float z[3];
    nw_mat_f32 a, s;
    nw_vec_f32 vx, vy, vz;
    size_t i;
    for (i = 0; i < 9; ++i) {
        A[i] = 0.0f;
        S[i] = 0.0f;
    }
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, 3, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vx, x, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vy, y, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_ger_f32(1.0f, nw_vec_f32_as_const(vx), nw_vec_f32_as_const(vy), a), NW_OK);
    ASSERT_NEAR(nw_mat_f32_get(&a, 0, 2), 6.0f, 1e-6);
    ASSERT_NEAR(nw_mat_f32_get(&a, 2, 0), 12.0f, 1e-6);

    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&s, S, 3, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_syrk_f32(NW_UPLO_LOWER, NW_NO_TRANS, 1.0f,
                                 nw_mat_f32_as_const(a), 0.0f, s), NW_OK);
    /* only lower written; poison upper stays 0 */
    ASSERT_NEAR(S[1], 0.0f, 0);
    ASSERT_NEAR(S[2], 0.0f, 0);
    ASSERT(S[0] > 0.0f);

    z[0] = NAN; z[1] = NAN; z[2] = NAN;
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vz, z, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_symv_f32(NW_UPLO_LOWER, 1.0f, nw_mat_f32_as_const(s),
                                 nw_vec_f32_as_const(vx), 0.0f, vz), NW_OK);
    ASSERT(isfinite(z[0]) && isfinite(z[1]) && isfinite(z[2]));
    return 0;
}

static int test_trsm_trsv(void) {
    float L[9] = {
        2, 99, 99,
        1, 3, 99,
        4, 5, 6
    };
    float b[3] = {2, 7, 32};
    float B[6] = {2, 4, 7, 14, 32, 64};
    nw_mat_f32 l, bm;
    nw_vec_f32 vx;
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&l, L, 3, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vx, b, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_trsv_f32(NW_UPLO_LOWER, NW_NO_TRANS, NW_DIAG_NON_UNIT,
                                 nw_mat_f32_as_const(l), vx), NW_OK);
    /* Lx = b, L = [[2,0,0],[1,3,0],[4,5,6]], b=[2,7,32]
       x0=1, x1=2, x2=3 */
    ASSERT_NEAR(b[0], 1.0f, 1e-5);
    ASSERT_NEAR(b[1], 2.0f, 1e-5);
    ASSERT_NEAR(b[2], 3.0f, 1e-5);
    ASSERT_NEAR(L[1], 99.0f, 0); /* unspecified triangle unread/unwritten */

    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&bm, B, 3, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_trsm_f32(NW_SIDE_LEFT, NW_UPLO_LOWER, NW_NO_TRANS,
                                 NW_DIAG_NON_UNIT, 1.0f, nw_mat_f32_as_const(l), bm), NW_OK);
    ASSERT_NEAR(nw_mat_f32_get(&bm, 0, 0), 1.0f, 1e-5);
    ASSERT_NEAR(nw_mat_f32_get(&bm, 2, 0), 3.0f, 1e-5);
    ASSERT_NEAR(nw_mat_f32_get(&bm, 0, 1), 2.0f, 1e-5);
    ASSERT_NEAR(nw_mat_f32_get(&bm, 2, 1), 6.0f, 1e-4);

    {
        float identity[4] = {1, 0, 0, 1};
        float X[4] = {3, 4, 5, 6};
        nw_mat_f32 ident, x;
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&ident, identity, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&x, X, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_trsm_f32(NW_SIDE_LEFT, NW_UPLO_LOWER, NW_NO_TRANS,
                                     NW_DIAG_NON_UNIT, 1.0f, nw_mat_f32_as_const(ident), x), NW_OK);
        ASSERT_NEAR(X[0], 3.0f, 1e-6);
        ASSERT_NEAR(X[3], 6.0f, 1e-6);
    }

    {
        float Z[4] = {0, 0, 0, 1};
        float rhs[2] = {1, 1};
        nw_mat_f32 z;
        nw_vec_f32 r;
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&z, Z, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&r, rhs, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_trsv_f32(NW_UPLO_LOWER, NW_NO_TRANS, NW_DIAG_NON_UNIT,
                                     nw_mat_f32_as_const(z), r), NW_SINGULAR);
    }

    {
        float U[4] = {2, 1, 77, 3};
        float ru[2] = {5, 6};
        nw_mat_f32 u;
        nw_vec_f32 r;
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&u, U, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&r, ru, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_trsv_f32(NW_UPLO_UPPER, NW_NO_TRANS, NW_DIAG_NON_UNIT,
                                     nw_mat_f32_as_const(u), r), NW_OK);
        /* [[2,1],[0,3]] x = [5,6] => x1=2, 2 x0 + 2 = 5 => x0=1.5 */
        ASSERT_NEAR(ru[1], 2.0f, 1e-5);
        ASSERT_NEAR(ru[0], 1.5f, 1e-5);
        ASSERT_NEAR(U[2], 77.0f, 0);
    }
    return 0;
}

static int test_complex(void) {
    nw_c32 x[2];
    nw_c32 y[2];
    nw_c32 A[4];
    nw_c32 C[4];
    nw_c32 d;
    float nrm;
    nw_vec_c32 vx, vy;
    nw_mat_c32 a, c;
    x[0] = nw_c32_make(1, 1);
    x[1] = nw_c32_make(0, 1);
    y[0] = nw_c32_make(1, 0);
    y[1] = nw_c32_make(1, 1);
    ASSERT_EQ_STATUS(nw_vec_c32_from_span(&vx, x, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_c32_from_span(&vy, y, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_dotu_c32(nw_vec_c32_as_const(vx), nw_vec_c32_as_const(vy), &d), NW_OK);
    /* (1+i)(1) + (i)(1+i) = 1+i + i + i^2 = 1+i+i-1 = 2i */
    ASSERT_NEAR(d.re, 0.0f, 1e-5);
    ASSERT_NEAR(d.im, 2.0f, 1e-5);
    ASSERT_EQ_STATUS(nw_dotc_c32(nw_vec_c32_as_const(vx), nw_vec_c32_as_const(vy), &d), NW_OK);
    /* conj(1+i)*1 + conj(i)*(1+i) = (1-i) + (-i)(1+i) = 1-i -i +1 = 2 - 2i */
    ASSERT_NEAR(d.re, 2.0f, 1e-5);
    ASSERT_NEAR(d.im, -2.0f, 1e-5);
    ASSERT_EQ_STATUS(nw_nrm2_c32(nw_vec_c32_as_const(vx), &nrm), NW_OK);
    ASSERT_NEAR(nrm, sqrtf(1 + 1 + 0 + 1), 1e-5);

    A[0] = nw_c32_make(1, 0);
    A[1] = nw_c32_make(0, 1);
    A[2] = nw_c32_make(0, -1);
    A[3] = nw_c32_make(1, 0);
    C[0] = nw_c32_make(NAN, NAN);
    C[1] = nw_c32_make(NAN, NAN);
    C[2] = nw_c32_make(NAN, NAN);
    C[3] = nw_c32_make(NAN, NAN);
    ASSERT_EQ_STATUS(nw_mat_c32_from_rowmajor(&a, A, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_c32_from_rowmajor(&c, C, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_gemm_c32(NW_NO_TRANS, NW_CONJ_TRANS, nw_c32_one(),
                                 nw_mat_c32_as_const(a), nw_mat_c32_as_const(a),
                                 nw_c32_zero(), c), NW_OK);
    ASSERT(isfinite(C[0].re) && isfinite(C[0].im));

    {
        nw_c32 col[2];
        nw_c32 H[4];
        nw_c32 yv[2];
        nw_mat_c32 am, hm;
        nw_vec_c32 av, yvec;
        col[0] = nw_c32_make(1.0f, 1.0f);
        col[1] = nw_c32_make(2.0f, 0.0f);
        H[0] = nw_c32_make(NAN, NAN);
        H[1] = nw_c32_make(7.0f, 7.0f);
        H[2] = nw_c32_make(NAN, NAN);
        H[3] = nw_c32_make(NAN, NAN);
        ASSERT_EQ_STATUS(nw_mat_c32_from_colmajor(&am, col, 2, 1), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_c32_from_rowmajor(&hm, H, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_herk_c32(NW_UPLO_LOWER, NW_NO_TRANS, 1.0f,
                                     nw_mat_c32_as_const(am), 0.0f, hm), NW_OK);
        ASSERT_NEAR(H[0].re, 2.0f, 1e-5);
        ASSERT_NEAR(H[0].im, 0.0f, 1e-5);
        ASSERT_NEAR(H[2].re, 2.0f, 1e-5);
        ASSERT_NEAR(H[2].im, -2.0f, 1e-5);
        ASSERT_NEAR(H[3].re, 4.0f, 1e-5);
        ASSERT_NEAR(H[1].re, 7.0f, 0);
        yv[0] = nw_c32_make(NAN, NAN);
        yv[1] = nw_c32_make(NAN, NAN);
        ASSERT_EQ_STATUS(nw_vec_c32_from_span(&av, col, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_c32_from_span(&yvec, yv, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_hemv_c32(NW_UPLO_LOWER, nw_c32_one(),
                                     nw_mat_c32_as_const(hm), nw_vec_c32_as_const(av),
                                     nw_c32_zero(), yvec), NW_OK);
        ASSERT_NEAR(yv[0].re, 6.0f, 1e-4);
        ASSERT_NEAR(yv[0].im, 6.0f, 1e-4);
        ASSERT_NEAR(yv[1].re, 12.0f, 1e-4);
        ASSERT_NEAR(yv[1].im, 0.0f, 1e-4);
    }
    return 0;
}

static int test_f64_parity(void) {
    double A[6] = {1, 2, 3, 4, 5, 6};
    double x[3] = {1, -1, 2};
    double y[2];
    double C[4];
    nw_mat_f64 a, c;
    nw_vec_f64 vx, vy;
    ASSERT_EQ_STATUS(nw_mat_f64_from_rowmajor(&a, A, 2, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f64_from_span(&vx, x, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f64_from_span(&vy, y, 2), NW_OK);
    y[0] = NAN;
    y[1] = NAN;
    ASSERT_EQ_STATUS(nw_gemv_f64(NW_NO_TRANS, 1.0, nw_mat_f64_as_const(a),
                                 nw_vec_f64_as_const(vx), 0.0, vy), NW_OK);
    ASSERT_NEAR(y[0], 1 - 2 + 6, 1e-12);
    ASSERT_NEAR(y[1], 4 - 5 + 12, 1e-12);
    ASSERT_EQ_STATUS(nw_mat_f64_from_rowmajor(&c, C, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_gemm_f64(NW_NO_TRANS, NW_TRANS, 1.0, nw_mat_f64_as_const(a),
                                 nw_mat_f64_as_const(a), 0.0, c), NW_OK);
    ASSERT_NEAR(nw_mat_f64_get(&c, 0, 0), 1 + 4 + 9, 1e-12);
    return 0;
}

static int test_empty_k(void) {
    float C[4] = {1, 2, 3, 4};
    nw_mat_f32 a, b, c;
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, NULL, 2, 0), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&b, NULL, 0, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&c, C, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                                 nw_mat_f32_as_const(a), nw_mat_f32_as_const(b),
                                 0.0f, c), NW_OK);
    ASSERT_NEAR(C[0], 0.0f, 0);
    ASSERT_NEAR(C[3], 0.0f, 0);
    return 0;
}

static int test_overlap_reject(void) {
    float M[9];
    nw_mat_f32 a;
    nw_vec_f32 col;
    size_t i;
    for (i = 0; i < 9; ++i) {
        M[i] = (float)i;
    }
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, M, 3, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_col(&a, 0, &col), NW_OK);
    ASSERT_EQ_STATUS(nw_gemv_f32(NW_NO_TRANS, 1.0f, nw_mat_f32_as_const(a),
                                 nw_vec_f32_as_const(col), 0.0f, col),
                     NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                                 nw_mat_f32_as_const(a), nw_mat_f32_as_const(a),
                                 0.0f, a), NW_INVALID_ARGUMENT);
    return 0;
}

static int test_random_gemm_gemv(void) {
    int trial;
    for (trial = 0; trial < 40; ++trial) {
        size_t m = (size_t)(rng_u32() % 6u);
        size_t n = (size_t)(rng_u32() % 6u);
        size_t k = (size_t)(rng_u32() % 6u);
        size_t lda = k + (rng_u32() % 3u);
        size_t ldb = n + (rng_u32() % 3u);
        size_t ldc = n + (rng_u32() % 3u);
        float A[64];
        float B[64];
        float C[64];
        float Cref[64];
        float x[8];
        float y[8];
        float yref[8];
        float alpha = rng_f32();
        float beta = (trial % 4 == 0) ? 0.0f : rng_f32();
        nw_trans ta = (trial & 1) ? NW_TRANS : NW_NO_TRANS;
        nw_trans tb = (trial & 2) ? NW_TRANS : NW_NO_TRANS;
        nw_mat_f32 a, b, c;
        nw_vec_f32 vx, vy;
        size_t i, j, p;
        size_t a_rows = (ta == NW_NO_TRANS) ? m : k;
        size_t a_cols = (ta == NW_NO_TRANS) ? k : m;
        size_t b_rows = (tb == NW_NO_TRANS) ? k : n;
        size_t b_cols = (tb == NW_NO_TRANS) ? n : k;
        if (a_cols > 0) {
            lda = a_cols + (rng_u32() % 3u);
        } else {
            lda = 1;
        }
        if (b_cols > 0) {
            ldb = b_cols + (rng_u32() % 3u);
        } else {
            ldb = 1;
        }
        if (n > 0) {
            ldc = n + (rng_u32() % 3u);
        } else {
            ldc = 1;
        }
        for (i = 0; i < 64; ++i) {
            A[i] = rng_f32();
            B[i] = rng_f32();
            C[i] = rng_f32();
            Cref[i] = C[i];
        }
        ASSERT_EQ_STATUS(nw_mat_f32_make(&a, A, 64, 0, a_rows, a_cols, (ptrdiff_t)lda, 1), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_make(&b, B, 64, 0, b_rows, b_cols, (ptrdiff_t)ldb, 1), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_make(&c, C, 64, 0, m, n, (ptrdiff_t)ldc, 1), NW_OK);
        ASSERT_EQ_STATUS(nw_gemm_f32(ta, tb, alpha, nw_mat_f32_as_const(a),
                                     nw_mat_f32_as_const(b), beta, c), NW_OK);
        for (i = 0; i < m; ++i) {
            for (j = 0; j < n; ++j) {
                double acc = 0.0;
                for (p = 0; p < k; ++p) {
                    double av, bv;
                    if (ta == NW_NO_TRANS) {
                        av = (double)A[i * lda + p];
                    } else {
                        av = (double)A[p * lda + i];
                    }
                    if (tb == NW_NO_TRANS) {
                        bv = (double)B[p * ldb + j];
                    } else {
                        bv = (double)B[j * ldb + p];
                    }
                    acc += av * bv;
                }
                acc *= (double)alpha;
                if (beta != 0.0f) {
                    acc += (double)beta * (double)Cref[i * ldc + j];
                }
                if (!near_f32(C[i * ldc + j], (float)acc, (float)acc)) {
                    printf("FAIL gemm trial %d m=%zu n=%zu k=%zu\n", trial, m, n, k);
                    return 1;
                }
            }
        }

        if (n == 0) {
            continue;
        }
        for (i = 0; i < 8; ++i) {
            x[i] = rng_f32();
            y[i] = rng_f32();
            yref[i] = y[i];
        }
        if (m == 0) {
            continue;
        }
        /* gemv on A as (a_rows x a_cols) with matching x */
        {
            size_t xn = a_cols;
            size_t yn = a_rows;
            ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vx, x, xn), NW_OK);
            ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vy, y, yn), NW_OK);
            ASSERT_EQ_STATUS(nw_gemv_f32(NW_NO_TRANS, alpha, nw_mat_f32_as_const(a),
                                         nw_vec_f32_as_const(vx), beta, vy), NW_OK);
            for (i = 0; i < yn; ++i) {
                double acc = 0.0;
                for (p = 0; p < xn; ++p) {
                    acc += (double)A[i * lda + p] * (double)x[p];
                }
                acc *= (double)alpha;
                if (beta != 0.0f) {
                    acc += (double)beta * (double)yref[i];
                }
                if (!near_f32(y[i], (float)acc, (float)acc)) {
                    printf("FAIL gemv trial %d\n", trial);
                    return 1;
                }
            }
        }
        (void)rng_f64;
    }
    return 0;
}

static int test_trsm_right_and_trans(void) {
    float U[9] = {
        2, 1, 1,
        0, 3, 1,
        0, 0, 4
    };
    float B[9] = {
        4, 5, 6,
        8, 9, 10,
        12, 13, 14
    };
    float X[9];
    nw_mat_f32 u, b, x;
    size_t i, j, p;
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&u, U, 3, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&b, B, 3, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&x, X, 3, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_copy_f32(nw_mat_f32_as_const(b), x), NW_OK);
    ASSERT_EQ_STATUS(nw_trsm_f32(NW_SIDE_RIGHT, NW_UPLO_UPPER, NW_NO_TRANS,
                                 NW_DIAG_NON_UNIT, 1.0f, nw_mat_f32_as_const(u), x), NW_OK);
    /* check X U ≈ B */
    for (i = 0; i < 3; ++i) {
        for (j = 0; j < 3; ++j) {
            double acc = 0.0;
            for (p = 0; p < 3; ++p) {
                double uel = (p <= j) ? (double)U[p * 3 + j] : 0.0;
                acc += (double)nw_mat_f32_get(&x, i, p) * uel;
            }
            if (!near_f32((float)acc, B[i * 3 + j], B[i * 3 + j])) {
                printf("FAIL trsm right residual %zu %zu got %.8g expect %.8g\n",
                       i, j, acc, (double)B[i * 3 + j]);
                return 1;
            }
        }
    }

    ASSERT_EQ_STATUS(nw_mat_copy_f32(nw_mat_f32_as_const(b), x), NW_OK);
    ASSERT_EQ_STATUS(nw_trsm_f32(NW_SIDE_LEFT, NW_UPLO_UPPER, NW_TRANS,
                                 NW_DIAG_NON_UNIT, 1.0f, nw_mat_f32_as_const(u), x), NW_OK);
    /* U^T is lower; U^T X = B */
    for (i = 0; i < 3; ++i) {
        for (j = 0; j < 3; ++j) {
            double acc = 0.0;
            for (p = 0; p < 3; ++p) {
                double ut = (p <= i) ? (double)U[p * 3 + i] : 0.0;
                acc += ut * (double)nw_mat_f32_get(&x, p, j);
            }
            if (!near_f32((float)acc, B[i * 3 + j], B[i * 3 + j])) {
                printf("FAIL trsm left-trans residual %zu %zu got %.8g expect %.8g\n",
                       i, j, acc, (double)B[i * 3 + j]);
                return 1;
            }
        }
    }
    return 0;
}

static int test_unit_diag(void) {
    float L[4] = {99, 99, 2, 99};
    float b[2] = {1, 5};
    nw_mat_f32 l;
    nw_vec_f32 vx;
    /* unit lower: [[1,0],[2,1]] x = [1,5] => x0=1, 2+x1=5 => x1=3 */
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&l, L, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vx, b, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_trsv_f32(NW_UPLO_LOWER, NW_NO_TRANS, NW_DIAG_UNIT,
                                 nw_mat_f32_as_const(l), vx), NW_OK);
    ASSERT_NEAR(b[0], 1.0f, 1e-5);
    ASSERT_NEAR(b[1], 3.0f, 1e-5);
    ASSERT_NEAR(L[0], 99.0f, 0);
    return 0;
}

static int test_pack_mat_vec(void) {
    float src[32];
    float dst[32];
    float vsrc[16];
    float vdst[16];
    unsigned char storage[1024] NW_ALIGNED(32);
    nw_workspace ws;
    nw_workspace_need need;
    nw_mat_f32 a, unpacked;
    nw_cmat_f32 packed;
    nw_vec_f32 vx, vy;
    nw_cvec_f32 vp;
    size_t i;
    size_t j;

    for (i = 0; i < 32; ++i) {
        src[i] = (float)i;
        dst[i] = -1.0f;
    }
    /* rs=3, cs=7: neither unit inner stride. 2x3 needs offset 1*3+2*7=17. */
    ASSERT_EQ_STATUS(nw_mat_f32_make(&a, src, 32, 0, 2, 3, 3, 7), NW_OK);
    ASSERT(!nw_cmat_blas_contiguous_f32(nw_mat_f32_as_const(a), 1));
    ASSERT(!nw_cmat_blas_contiguous_f32(nw_mat_f32_as_const(a), 0));

    ASSERT_EQ_STATUS(nw_pack_mat_work_f32(2, 3, &need), NW_OK);
    ASSERT(need.bytes >= 2 * 3 * sizeof(float));
    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT_EQ_STATUS(nw_pack_mat_f32(nw_mat_f32_as_const(a), 1, &ws, &packed), NW_OK);
    ASSERT(packed.rs == 1);
    ASSERT((size_t)packed.cs >= packed.rows);
    ASSERT(nw_cmat_blas_contiguous_f32(packed, 1));
    for (i = 0; i < 2; ++i) {
        for (j = 0; j < 3; ++j) {
            ASSERT_NEAR(nw_cmat_f32_get(&packed, i, j), nw_mat_f32_get(&a, i, j), 0);
        }
    }

    ASSERT_EQ_STATUS(nw_mat_f32_make(&unpacked, dst, 32, 0, 2, 3, 4, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_copy_f32(packed, unpacked), NW_OK);
    for (i = 0; i < 2; ++i) {
        for (j = 0; j < 3; ++j) {
            ASSERT_NEAR(nw_mat_f32_get(&unpacked, i, j), nw_mat_f32_get(&a, i, j), 0);
        }
    }

    /* Already col-major: alias, ws NULL is OK. */
    {
        float tight[6] = {1, 2, 3, 4, 5, 6};
        nw_mat_f32 col;
        nw_cmat_f32 alias;
        ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&col, tight, 3, 2), NW_OK);
        ASSERT(nw_cmat_blas_contiguous_f32(nw_mat_f32_as_const(col), 1));
        ASSERT_EQ_STATUS(nw_pack_mat_f32(nw_mat_f32_as_const(col), 1, NULL, &alias), NW_OK);
        ASSERT(alias.data == col.data);
        ASSERT_EQ_STATUS(nw_pack_mat_f32(nw_mat_f32_as_const(a), 1, NULL, &alias),
                         NW_INSUFFICIENT_WORKSPACE);
    }

    /* Empty. */
    {
        nw_mat_f32 empty;
        nw_cmat_f32 pe;
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&empty, NULL, 4, 0), NW_OK);
        ASSERT_EQ_STATUS(nw_pack_mat_f32(nw_mat_f32_as_const(empty), 1, NULL, &pe), NW_OK);
        ASSERT(pe.rows == 4);
        ASSERT(pe.cols == 0);
        ASSERT_EQ_STATUS(nw_pack_mat_work_f32(0, 5, &need), NW_OK);
        ASSERT(need.bytes == 0);
    }

    for (i = 0; i < 16; ++i) {
        vsrc[i] = (float)(i + 1);
        vdst[i] = 0.0f;
    }
    ASSERT_EQ_STATUS(nw_vec_f32_make(&vx, vsrc, 16, 0, 4, 3), NW_OK);
    nw_workspace_reset(&ws);
    ASSERT_EQ_STATUS(nw_pack_vec_f32(nw_vec_f32_as_const(vx), &ws, &vp), NW_OK);
    ASSERT(vp.stride == 1);
    ASSERT(vp.n == 4);
    ASSERT_NEAR(vp.data[0], 1.0f, 0);
    ASSERT_NEAR(vp.data[3], 10.0f, 0);
    ASSERT_EQ_STATUS(nw_vec_f32_make(&vy, vdst, 16, 0, 4, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_unpack_vec_f32(vp, vy), NW_OK);
    ASSERT_NEAR(vdst[0], 1.0f, 0);
    ASSERT_NEAR(vdst[6], 10.0f, 0);

    ASSERT_EQ_STATUS(nw_pack_vec_f32(nw_vec_f32_as_const(vx), NULL, &vp),
                     NW_INSUFFICIENT_WORKSPACE);
    {
        nw_vec_f32 unit;
        nw_cvec_f32 alias;
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&unit, vsrc, 4), NW_OK);
        ASSERT_EQ_STATUS(nw_pack_vec_f32(nw_vec_f32_as_const(unit), NULL, &alias), NW_OK);
        ASSERT(alias.data == unit.data);
    }
    return 0;
}

static int test_gemm_packed(void) {
    float A[64];
    float B[64];
    float C[64];
    float Cref[64];
    unsigned char storage[4096] NW_ALIGNED(32);
    nw_workspace ws;
    nw_workspace_need need;
    nw_mat_f32 a, b, c, cref;
    size_t i;
    size_t j;

    for (i = 0; i < 64; ++i) {
        A[i] = rng_f32();
        B[i] = rng_f32();
        C[i] = rng_f32();
        Cref[i] = C[i];
    }
    /* 3x4 and 4x2, both with rs!=1 and cs!=1. */
    ASSERT_EQ_STATUS(nw_mat_f32_make(&a, A, 64, 0, 3, 4, 2, 9), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_make(&b, B, 64, 0, 4, 2, 3, 11), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_make(&c, C, 64, 0, 3, 2, 5, 8), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_make(&cref, Cref, 64, 0, 3, 2, 5, 8), NW_OK);
    ASSERT(!nw_cmat_blas_contiguous_f32(nw_mat_f32_as_const(a), 1));
    ASSERT(!nw_cmat_blas_contiguous_f32(nw_mat_f32_as_const(a), 0));

    ASSERT_EQ_STATUS(nw_gemm_packed_work_f32(nw_mat_f32_as_const(a),
                                            nw_mat_f32_as_const(b), c, &need), NW_OK);
    ASSERT(need.bytes > 0);

    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT_EQ_STATUS(nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 1.25f,
                                 nw_mat_f32_as_const(a), nw_mat_f32_as_const(b),
                                 0.5f, cref), NW_OK);
    ASSERT_EQ_STATUS(nw_gemm_packed_f32(NW_NO_TRANS, NW_NO_TRANS, 1.25f,
                                        nw_mat_f32_as_const(a), nw_mat_f32_as_const(b),
                                        0.5f, c, &ws), NW_OK);
    for (i = 0; i < 3; ++i) {
        for (j = 0; j < 2; ++j) {
            if (!near_f32(nw_mat_f32_get(&c, i, j), nw_mat_f32_get(&cref, i, j),
                          nw_mat_f32_get(&cref, i, j))) {
                printf("FAIL packed gemm %zu %zu\n", i, j);
                return 1;
            }
        }
    }

    /* ws NULL when packing is required. */
    ASSERT_EQ_STATUS(nw_gemm_packed_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                                        nw_mat_f32_as_const(a), nw_mat_f32_as_const(b),
                                        0.0f, c, NULL),
                     NW_INSUFFICIENT_WORKSPACE);

    /* Tiny workspace. */
    {
        unsigned char tiny[8];
        nw_workspace small;
        ASSERT_EQ_STATUS(nw_workspace_init(&small, tiny, sizeof(tiny), 8), NW_OK);
        ASSERT_EQ_STATUS(nw_gemm_packed_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                                            nw_mat_f32_as_const(a),
                                            nw_mat_f32_as_const(b),
                                            0.0f, c, &small),
                         NW_INSUFFICIENT_WORKSPACE);
    }

    /* Already contiguous: ws NULL is OK and work is 0. */
    {
        float Ac[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        float Bc[8] = {1, 0, 0, 1, 1, 1, 0, 1};
        float Cc[8];
        float Cd[8];
        nw_mat_f32 am, bm, cm, dm;
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&am, Ac, 3, 4), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&bm, Bc, 4, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&cm, Cc, 3, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&dm, Cd, 3, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_gemm_packed_work_f32(nw_mat_f32_as_const(am),
                                                nw_mat_f32_as_const(bm), cm, &need),
                         NW_OK);
        ASSERT(need.bytes == 0);
        ASSERT_EQ_STATUS(nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                                     nw_mat_f32_as_const(am), nw_mat_f32_as_const(bm),
                                     0.0f, dm), NW_OK);
        ASSERT_EQ_STATUS(nw_gemm_packed_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                                            nw_mat_f32_as_const(am),
                                            nw_mat_f32_as_const(bm),
                                            0.0f, cm, NULL), NW_OK);
        for (i = 0; i < 6; ++i) {
            ASSERT_NEAR(Cc[i], Cd[i], 1e-5f);
        }
    }

    /* Transpose on strided A. */
    for (i = 0; i < 64; ++i) {
        C[i] = rng_f32();
        Cref[i] = C[i];
    }
    ASSERT_EQ_STATUS(nw_mat_f32_make(&a, A, 64, 0, 4, 3, 2, 9), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_make(&b, B, 64, 0, 4, 2, 3, 11), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_make(&c, C, 64, 0, 3, 2, 5, 8), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_make(&cref, Cref, 64, 0, 3, 2, 5, 8), NW_OK);
    nw_workspace_reset(&ws);
    ASSERT_EQ_STATUS(nw_gemm_f32(NW_TRANS, NW_NO_TRANS, -0.75f,
                                 nw_mat_f32_as_const(a), nw_mat_f32_as_const(b),
                                 0.0f, cref), NW_OK);
    ASSERT_EQ_STATUS(nw_gemm_packed_f32(NW_TRANS, NW_NO_TRANS, -0.75f,
                                        nw_mat_f32_as_const(a), nw_mat_f32_as_const(b),
                                        0.0f, c, &ws), NW_OK);
    for (i = 0; i < 3; ++i) {
        for (j = 0; j < 2; ++j) {
            if (!near_f32(nw_mat_f32_get(&c, i, j), nw_mat_f32_get(&cref, i, j),
                          nw_mat_f32_get(&cref, i, j))) {
                printf("FAIL packed gemm trans %zu %zu\n", i, j);
                return 1;
            }
        }
    }

    /* Empty C. */
    {
        nw_mat_f32 ae, be, ce;
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&ae, NULL, 0, 4), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&be, B, 4, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&ce, NULL, 0, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_gemm_packed_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                                            nw_mat_f32_as_const(ae),
                                            nw_mat_f32_as_const(be),
                                            0.0f, ce, NULL), NW_OK);
    }

    /* f64 strided. */
    {
        double Ad[64];
        double Bd[64];
        double Cd[64];
        double Cdr[64];
        nw_mat_f64 ad, bd, cd, cdr;
        unsigned char st64[4096] NW_ALIGNED(32);
        nw_workspace w64;
        for (i = 0; i < 64; ++i) {
            Ad[i] = rng_f64();
            Bd[i] = rng_f64();
            Cd[i] = rng_f64();
            Cdr[i] = Cd[i];
        }
        ASSERT_EQ_STATUS(nw_mat_f64_make(&ad, Ad, 64, 0, 2, 3, 2, 7), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f64_make(&bd, Bd, 64, 0, 3, 2, 2, 8), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f64_make(&cd, Cd, 64, 0, 2, 2, 3, 5), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f64_make(&cdr, Cdr, 64, 0, 2, 2, 3, 5), NW_OK);
        ASSERT_EQ_STATUS(nw_workspace_init(&w64, st64, sizeof(st64), 32), NW_OK);
        ASSERT_EQ_STATUS(nw_gemm_f64(NW_NO_TRANS, NW_NO_TRANS, 2.0,
                                     nw_mat_f64_as_const(ad), nw_mat_f64_as_const(bd),
                                     1.0, cdr), NW_OK);
        ASSERT_EQ_STATUS(nw_gemm_packed_f64(NW_NO_TRANS, NW_NO_TRANS, 2.0,
                                            nw_mat_f64_as_const(ad),
                                            nw_mat_f64_as_const(bd),
                                            1.0, cd, &w64), NW_OK);
        for (i = 0; i < 2; ++i) {
            for (j = 0; j < 2; ++j) {
                if (!near_f64(nw_mat_f64_get(&cd, i, j), nw_mat_f64_get(&cdr, i, j),
                              nw_mat_f64_get(&cdr, i, j))) {
                    printf("FAIL packed gemm f64\n");
                    return 1;
                }
            }
        }
    }

    /* c32 strided. */
    {
        nw_c32 Ac[32];
        nw_c32 Bc[32];
        nw_c32 Cc[32];
        nw_c32 Cr[32];
        nw_mat_c32 am, bm, cm, rm;
        unsigned char stc[2048] NW_ALIGNED(32);
        nw_workspace wc;
        for (i = 0; i < 32; ++i) {
            Ac[i] = nw_c32_make(rng_f32(), rng_f32());
            Bc[i] = nw_c32_make(rng_f32(), rng_f32());
            Cc[i] = nw_c32_make(rng_f32(), rng_f32());
            Cr[i] = Cc[i];
        }
        ASSERT_EQ_STATUS(nw_mat_c32_make(&am, Ac, 32, 0, 2, 2, 2, 5), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_c32_make(&bm, Bc, 32, 0, 2, 2, 2, 5), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_c32_make(&cm, Cc, 32, 0, 2, 2, 3, 6), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_c32_make(&rm, Cr, 32, 0, 2, 2, 3, 6), NW_OK);
        ASSERT_EQ_STATUS(nw_workspace_init(&wc, stc, sizeof(stc), 32), NW_OK);
        ASSERT_EQ_STATUS(nw_gemm_c32(NW_NO_TRANS, NW_NO_TRANS, nw_c32_one(),
                                     nw_mat_c32_as_const(am), nw_mat_c32_as_const(bm),
                                     nw_c32_zero(), rm), NW_OK);
        ASSERT_EQ_STATUS(nw_gemm_packed_c32(NW_NO_TRANS, NW_NO_TRANS, nw_c32_one(),
                                            nw_mat_c32_as_const(am),
                                            nw_mat_c32_as_const(bm),
                                            nw_c32_zero(), cm, &wc), NW_OK);
        for (i = 0; i < 2; ++i) {
            for (j = 0; j < 2; ++j) {
                nw_c32 g = nw_mat_c32_get(&cm, i, j);
                nw_c32 e = nw_mat_c32_get(&rm, i, j);
                ASSERT_NEAR(g.re, e.re, 1e-4f);
                ASSERT_NEAR(g.im, e.im, 1e-4f);
            }
        }
    }

    return 0;
}

static int test_pack_mat_into(void) {
    float src[32];
    float buf[16];
    nw_mat_f32 a;
    nw_cmat_f32 packed;
    size_t i;
    size_t j;

    for (i = 0; i < 32; ++i) {
        src[i] = (float)i;
    }
    ASSERT_EQ_STATUS(nw_mat_f32_make(&a, src, 32, 0, 2, 3, 3, 7), NW_OK);

    ASSERT_EQ_STATUS(nw_pack_mat_into_f32(nw_mat_f32_as_const(a), 0, NULL, 0, &packed),
                     NW_INSUFFICIENT_WORKSPACE);
    ASSERT_EQ_STATUS(nw_pack_mat_into_f32(nw_mat_f32_as_const(a), 0, buf, 5, &packed),
                     NW_INSUFFICIENT_WORKSPACE);
    ASSERT_EQ_STATUS(nw_pack_mat_into_f32(nw_mat_f32_as_const(a), 0, buf, 6, &packed),
                     NW_OK);
    ASSERT(packed.data == buf);
    ASSERT(packed.data != src);
    ASSERT(packed.cs == 1);
    ASSERT((size_t)packed.rs >= packed.cols);
    for (i = 0; i < 2; ++i) {
        for (j = 0; j < 3; ++j) {
            ASSERT_NEAR(nw_cmat_f32_get(&packed, i, j), nw_mat_f32_get(&a, i, j), 0);
        }
    }

    /* Copy never aliases even when src is already contiguous. */
    {
        float tight[6] = {1, 2, 3, 4, 5, 6};
        float copy_buf[6];
        nw_mat_f32 row;
        nw_cmat_f32 copied;
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&row, tight, 2, 3), NW_OK);
        ASSERT_EQ_STATUS(nw_pack_cmat_copy_f32(nw_mat_f32_as_const(row), 0, copy_buf, 6,
                                              &copied), NW_OK);
        ASSERT(copied.data == copy_buf);
        ASSERT(copied.data != row.data);
        ASSERT_NEAR(copy_buf[0], 1.0f, 0);
        ASSERT_NEAR(copy_buf[5], 6.0f, 0);
    }

    /* Already row-contiguous: borrow, buf unused. */
    {
        float tight[6] = {1, 2, 3, 4, 5, 6};
        nw_mat_f32 row;
        nw_cmat_f32 alias;
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&row, tight, 2, 3), NW_OK);
        ASSERT_EQ_STATUS(nw_cmat_borrow_packed_f32(nw_mat_f32_as_const(row), 0,
                                                  &alias), NW_OK);
        ASSERT(alias.data == row.data);
        ASSERT(alias.rs == row.rs);
        ASSERT_EQ_STATUS(nw_pack_mat_into_f32(nw_mat_f32_as_const(row), 0, NULL, 0,
                                             &alias), NW_OK);
        ASSERT(alias.data == row.data);
        ASSERT_EQ_STATUS(nw_cmat_borrow_packed_f32(nw_mat_f32_as_const(a), 0, &alias),
                         NW_UNSUPPORTED);
    }

    /* Empty. */
    {
        nw_mat_f32 empty;
        nw_cmat_f32 pe;
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&empty, NULL, 4, 0), NW_OK);
        ASSERT_EQ_STATUS(nw_pack_mat_into_f32(nw_mat_f32_as_const(empty), 1, NULL, 0,
                                             &pe), NW_OK);
        ASSERT(pe.rows == 4);
        ASSERT(pe.cols == 0);
    }
    return 0;
}

static int test_gemv_packed(void) {
    float A[64];
    float x[16];
    float y[16];
    float yref[16];
    unsigned char storage[2048] NW_ALIGNED(32);
    nw_workspace ws;
    nw_workspace_need need;
    nw_mat_f32 a;
    nw_vec_f32 vy, vref;
    nw_cvec_f32 vx;
    size_t i;

    for (i = 0; i < 64; ++i) {
        A[i] = rng_f32();
    }
    for (i = 0; i < 16; ++i) {
        x[i] = rng_f32();
        y[i] = rng_f32();
        yref[i] = y[i];
    }
    /* 3×4, neither unit inner stride. x stride 3, y stride 2. */
    ASSERT_EQ_STATUS(nw_mat_f32_make(&a, A, 64, 0, 3, 4, 2, 9), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_make(&vy, y, 16, 0, 3, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_make(&vref, yref, 16, 0, 3, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_cvec_f32_make(&vx, x, 16, 1, 4, 3), NW_OK);

    ASSERT_EQ_STATUS(nw_gemv_packed_work_f32(nw_mat_f32_as_const(a), vx, vy, &need),
                     NW_OK);
    ASSERT(need.bytes > 0);
    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT_EQ_STATUS(nw_gemv_f32(NW_NO_TRANS, 1.25f, nw_mat_f32_as_const(a), vx,
                                 0.5f, vref), NW_OK);
    ASSERT_EQ_STATUS(nw_gemv_packed_f32(NW_NO_TRANS, 1.25f, nw_mat_f32_as_const(a),
                                        vx, 0.5f, vy, &ws), NW_OK);
    for (i = 0; i < 3; ++i) {
        if (!near_f32(y[i * 2], yref[i * 2], yref[i * 2])) {
            printf("FAIL packed gemv %zu\n", i);
            return 1;
        }
    }

    ASSERT_EQ_STATUS(nw_gemv_packed_f32(NW_NO_TRANS, 1.0f, nw_mat_f32_as_const(a),
                                        vx, 0.0f, vy, NULL),
                     NW_INSUFFICIENT_WORKSPACE);

    /* Already contiguous: ws NULL is OK. */
    {
        float Ac[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        float xc[4] = {1, 0, -1, 2};
        float yc[3];
        float yd[3];
        nw_mat_f32 am;
        nw_vec_f32 ycm, ydm;
        nw_cvec_f32 xcm;
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&am, Ac, 3, 4), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&ycm, yc, 3), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&ydm, yd, 3), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&xcm, xc, 4), NW_OK);
        ASSERT_EQ_STATUS(nw_gemv_packed_work_f32(nw_mat_f32_as_const(am), xcm, ycm,
                                                 &need), NW_OK);
        ASSERT(need.bytes == 0);
        ASSERT_EQ_STATUS(nw_gemv_f32(NW_NO_TRANS, 1.0f, nw_mat_f32_as_const(am),
                                     xcm, 0.0f, ydm), NW_OK);
        ASSERT_EQ_STATUS(nw_gemv_packed_f32(NW_NO_TRANS, 1.0f,
                                            nw_mat_f32_as_const(am), xcm, 0.0f,
                                            ycm, NULL), NW_OK);
        for (i = 0; i < 3; ++i) {
            ASSERT_NEAR(yc[i], yd[i], 1e-5f);
        }
    }

    /* Persistent pack_mat_into then gemv_packed (A aliases packed buf). */
    {
        float packed_buf[12];
        float xc[4] = {1, 1, 1, 1};
        float yc[3] = {0, 0, 0};
        float yd[3];
        nw_cmat_f32 packed;
        nw_vec_f32 ycm, ydm;
        nw_cvec_f32 xcm;
        nw_workspace_reset(&ws);
        ASSERT_EQ_STATUS(nw_pack_mat_into_f32(nw_mat_f32_as_const(a), 0, packed_buf,
                                             12, &packed), NW_OK);
        ASSERT(packed.data == packed_buf);
        ASSERT(nw_cmat_blas_contiguous_f32(packed, 0));
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&ycm, yc, 3), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&ydm, yd, 3), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&xcm, xc, 4), NW_OK);
        ASSERT_EQ_STATUS(nw_gemv_f32(NW_NO_TRANS, 1.0f, nw_mat_f32_as_const(a),
                                     xcm, 0.0f, ydm), NW_OK);
        ASSERT_EQ_STATUS(nw_gemv_packed_work_f32(packed, xcm, ycm, &need), NW_OK);
        ASSERT(need.bytes == 0);
        ASSERT_EQ_STATUS(nw_gemv_packed_f32(NW_NO_TRANS, 1.0f, packed, xcm, 0.0f,
                                            ycm, NULL), NW_OK);
        for (i = 0; i < 3; ++i) {
            ASSERT_NEAR(yc[i], yd[i], 1e-5f);
        }
    }

    /* Transpose + strided. */
    {
        float yt[16];
        float yr[16];
        nw_vec_f32 vyt, vyr;
        for (i = 0; i < 16; ++i) {
            yt[i] = rng_f32();
            yr[i] = yt[i];
        }
        ASSERT_EQ_STATUS(nw_mat_f32_make(&a, A, 64, 0, 4, 3, 2, 9), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_make(&vyt, yt, 16, 0, 3, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_make(&vyr, yr, 16, 0, 3, 2), NW_OK);
        nw_workspace_reset(&ws);
        ASSERT_EQ_STATUS(nw_gemv_f32(NW_TRANS, -0.75f, nw_mat_f32_as_const(a), vx,
                                     0.0f, vyr), NW_OK);
        ASSERT_EQ_STATUS(nw_gemv_packed_f32(NW_TRANS, -0.75f, nw_mat_f32_as_const(a),
                                            vx, 0.0f, vyt, &ws), NW_OK);
        for (i = 0; i < 3; ++i) {
            if (!near_f32(yt[i * 2], yr[i * 2], yr[i * 2])) {
                printf("FAIL packed gemv trans %zu\n", i);
                return 1;
            }
        }
    }

    /* beta==0 strided y: NaN previous contents overwritten, no pack-copy. */
    {
        float yt[8];
        float yr[8];
        nw_vec_f32 vyt, vyr;
        ASSERT_EQ_STATUS(nw_mat_f32_make(&a, A, 64, 0, 3, 4, 2, 9), NW_OK);
        for (i = 0; i < 8; ++i) {
            yt[i] = NAN;
            yr[i] = NAN;
        }
        nw_workspace_reset(&ws);
        ASSERT_EQ_STATUS(nw_vec_f32_make(&vyt, yt, 8, 0, 3, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_make(&vyr, yr, 8, 0, 3, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_gemv_f32(NW_NO_TRANS, 1.0f, nw_mat_f32_as_const(a), vx,
                                     0.0f, vyr), NW_OK);
        ASSERT_EQ_STATUS(nw_gemv_packed_f32(NW_NO_TRANS, 1.0f, nw_mat_f32_as_const(a),
                                            vx, 0.0f, vyt, &ws), NW_OK);
        for (i = 0; i < 3; ++i) {
            ASSERT(isfinite(yt[i * 2]));
            if (!near_f32(yt[i * 2], yr[i * 2], yr[i * 2])) {
                printf("FAIL packed gemv beta0 %zu\n", i);
                return 1;
            }
        }
    }
    return 0;
}

static int test_packed_zero_coeff(void) {
#if defined(__unix__) || defined(__APPLE__)
    long ps;
    void *guard;
    float y[8];
    float C[16];
    nw_cmat_f32 a;
    nw_cvec_f32 x;
    nw_vec_f32 vy;
    nw_mat_f32 c;
    nw_cmat_f32 b;
    size_t i;
    nw_status st;

    ps = sysconf(_SC_PAGESIZE);
    if (ps < 4096) {
        ps = 4096;
    }
    guard = mmap(NULL, (size_t)ps, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT(guard != MAP_FAILED);

    /* Non-contiguous 2×3 A and strided x over PROT_NONE. alpha==0 must not read. */
    st = nw_cmat_f32_make(&a, (const float *)guard, 32, 0, 2, 3, 3, 7);
    ASSERT_EQ_STATUS(st, NW_OK);
    st = nw_cvec_f32_make(&x, (const float *)guard, 16, 0, 3, 2);
    ASSERT_EQ_STATUS(st, NW_OK);
    for (i = 0; i < 8; ++i) {
        y[i] = 4.0f;
    }
    ASSERT_EQ_STATUS(nw_vec_f32_make(&vy, y, 8, 0, 2, 2), NW_OK);

    ASSERT_EQ_STATUS(nw_gemv_f32(NW_NO_TRANS, 0.0f, a, x, 0.0f, vy), NW_OK);
    ASSERT_NEAR(y[0], 0.0f, 0);
    ASSERT_NEAR(y[2], 0.0f, 0);
    y[0] = 4.0f;
    y[2] = 4.0f;
    ASSERT_EQ_STATUS(nw_gemv_packed_f32(NW_NO_TRANS, 0.0f, a, x, 0.0f, vy, NULL),
                     NW_OK);
    ASSERT_NEAR(y[0], 0.0f, 0);
    ASSERT_NEAR(y[2], 0.0f, 0);

    y[0] = 3.0f;
    y[2] = 5.0f;
    ASSERT_EQ_STATUS(nw_gemv_packed_f32(NW_NO_TRANS, 0.0f, a, x, 2.0f, vy, NULL),
                     NW_OK);
    ASSERT_NEAR(y[0], 6.0f, 0);
    ASSERT_NEAR(y[2], 10.0f, 0);

    for (i = 0; i < 16; ++i) {
        C[i] = 2.0f;
    }
    ASSERT_EQ_STATUS(nw_mat_f32_make(&c, C, 16, 0, 2, 2, 3, 5), NW_OK);
    st = nw_cmat_f32_make(&b, (const float *)guard, 32, 0, 3, 2, 3, 7);
    ASSERT_EQ_STATUS(st, NW_OK);
    ASSERT_EQ_STATUS(nw_gemm_packed_f32(NW_NO_TRANS, NW_NO_TRANS, 0.0f, a, b,
                                        0.0f, c, NULL), NW_OK);
    ASSERT_NEAR(nw_mat_f32_get(&c, 0, 0), 0.0f, 0);
    ASSERT_NEAR(nw_mat_f32_get(&c, 1, 1), 0.0f, 0);
    C[0] = 2.0f;
    C[5] = 2.0f;
    C[3] = 2.0f;
    C[8] = 2.0f;
    ASSERT_EQ_STATUS(nw_gemm_packed_f32(NW_NO_TRANS, NW_NO_TRANS, 0.0f, a, b,
                                        3.0f, c, NULL), NW_OK);
    ASSERT_NEAR(nw_mat_f32_get(&c, 0, 0), 6.0f, 0);
    ASSERT_NEAR(nw_mat_f32_get(&c, 1, 1), 6.0f, 0);

    munmap(guard, (size_t)ps);
#else
    (void)0;
#endif
    return 0;
}

int test_blas(void) {
    if (test_blas1()) return 1;
    if (test_r10_gemv_beta0()) return 1;
    if (test_r06_shape()) return 1;
    if (test_r02_transpose_gemm()) return 1;
    if (test_gemv_trans_pad()) return 1;
    if (test_axpy_columns()) return 1;
    if (test_ger_syrk_symv()) return 1;
    if (test_trsm_trsv()) return 1;
    if (test_trsm_right_and_trans()) return 1;
    if (test_unit_diag()) return 1;
    if (test_complex()) return 1;
    if (test_f64_parity()) return 1;
    if (test_empty_k()) return 1;
    if (test_overlap_reject()) return 1;
    if (test_random_gemm_gemv()) return 1;
    if (test_pack_mat_vec()) return 1;
    if (test_gemm_packed()) return 1;
    if (test_pack_mat_into()) return 1;
    if (test_gemv_packed()) return 1;
    if (test_packed_zero_coeff()) return 1;
    printf("PASS test_blas\n");
    return 0;
}
