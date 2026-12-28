/*
 * Catalog regressions R01–R14. Each case asserts the Numberwang contract
 * against the mathbits failure recorded in docs/regressions.md.
 */
#include "numberwang/numberwang.h"
#include "test_common.h"

#if !defined(NW_HAVE_CBLAS)
#  if defined(CBLAS_H) || defined(_CBLAS_H) || defined(CBLAS_H_)
#    error "R09: numberwang.h must not include cblas.h unless NW_HAVE_CBLAS"
#  endif
#endif
#if defined(mathbits_set_alloc) || defined(nw_set_alloc)
#  error "R12: no process-global allocator on the hot path"
#endif

static int test_r01_chol_inplace(void) {
    float A[4] = {4.0f, 1.0f, 1.0f, 3.0f};
    float Lbuf[4];
    nw_mat_f32 a, l;
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(a), a), NW_OK);
    ASSERT_NEAR(A[0], 2.0f, 1e-5);
    ASSERT_NEAR(A[2], 0.5f, 1e-5);
    ASSERT_NEAR(A[0] * A[0], 4.0f, 1e-4);
    ASSERT_NEAR(A[2] * A[0], 1.0f, 1e-4);
    ASSERT_NEAR(A[2] * A[2] + A[3] * A[3], 3.0f, 1e-4);

    {
        float A2[4] = {4.0f, 1.0f, 1.0f, 3.0f};
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A2, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&l, Lbuf, 2, 2), NW_OK);
        Lbuf[0] = Lbuf[1] = Lbuf[2] = Lbuf[3] = 99.0f;
        ASSERT_EQ_STATUS(nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(a), l), NW_OK);
        ASSERT_NEAR(Lbuf[0], 2.0f, 1e-5);
        ASSERT_NEAR(Lbuf[2], 0.5f, 1e-5);
        ASSERT_NEAR(Lbuf[1], 99.0f, 0);
    }
    return 0;
}

static int test_r02_transpose_gemm(void) {
    float A[6] = {1, 2, 3, 4, 5, 6};
    float B[6] = {1, 0, 0, 1, 0, 0};
    float C[4];
    nw_mat_f32 a, b, bt, c;
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, 2, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&b, B, 2, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_transpose(&b, &bt), NW_OK);
    ASSERT(bt.rows == 3 && bt.cols == 2);
    ASSERT(bt.rs == 1 && bt.cs == 3);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&c, C, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                                 nw_mat_f32_as_const(a), nw_mat_f32_as_const(bt),
                                 0.0f, c), NW_OK);
    ASSERT_NEAR(nw_mat_f32_get(&c, 0, 0), 1.0f, 1e-6);
    ASSERT_NEAR(nw_mat_f32_get(&c, 0, 1), 1.0f, 1e-6);
    ASSERT_NEAR(nw_mat_f32_get(&c, 1, 0), 4.0f, 1e-6);
    ASSERT_NEAR(nw_mat_f32_get(&c, 1, 1), 4.0f, 1e-6);
    return 0;
}

static int test_r03_column_view(void) {
    float buf[6] = {1, 2, 3, 4, 5, 6};
    nw_mat_f32 a;
    nw_vec_f32 col;
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, buf, 2, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_col(&a, 2, &col), NW_OK);
    ASSERT(col.n == 2 && col.stride == a.rs);
    ASSERT_NEAR(nw_vec_f32_get(&col, 0), 3.0f, 0);
    ASSERT_NEAR(nw_vec_f32_get(&col, 1), 6.0f, 0);
    return 0;
}

static int test_r04_diagonal_view(void) {
    float buf[6] = {1, 2, 3, 4, 5, 6};
    nw_mat_f32 a;
    nw_vec_f32 diag;
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, buf, 2, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_diag(&a, &diag), NW_OK);
    ASSERT(diag.n == 2);
    ASSERT(diag.stride == a.rs + a.cs);
    ASSERT_NEAR(nw_vec_f32_get(&diag, 0), 1.0f, 0);
    ASSERT_NEAR(nw_vec_f32_get(&diag, 1), 5.0f, 0);
    return 0;
}

static int test_r05_qr_householder(void) {
    float A0[6] = {1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f};
    float A[6];
    float tau_b[2];
    float Q[9];
    nw_mat_f32 a, q;
    nw_vec_f32 tau;
    nw_factor_stats stats;
    size_t i, j;
    for (i = 0; i < 6; ++i) {
        A[i] = A0[i];
    }
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, 3, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&tau, tau_b, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_qr_factor_f32(a, tau, NULL, &stats), NW_OK);
    ASSERT(stats.rank == 2);
    for (i = 0; i < 3; ++i) {
        for (j = 0; j < 3; ++j) {
            Q[i * 3 + j] = (i == j) ? 1.0f : 0.0f;
        }
    }
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&q, Q, 3, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_qr_apply_f32(NW_SIDE_LEFT, NW_NO_TRANS, nw_mat_f32_as_const(a),
                                     nw_vec_f32_as_const(tau), q, NULL), NW_OK);
    ASSERT(fabsf(A[1 * 2 + 0] - Q[1 * 3 + 0]) > 1e-3f);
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

static int test_r07_workspace(void) {
    nw_workspace_need need;
    nw_workspace ws;
    float A[6] = {1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f};
    float b[3] = {3.0f, 1.0f, 2.0f};
    nw_mat_f32 am, bm;
    nw_factor_stats stats;
    ASSERT_EQ_STATUS(nw_qr_factor_work_f32(3, 2, &need), NW_OK);
    ASSERT(need.bytes == 0);
    ASSERT_EQ_STATUS(nw_lstsq_work_f32(3, 2, 1, &need), NW_OK);
    ASSERT(need.bytes > 0);
    ASSERT_EQ_STATUS(nw_workspace_init(&ws, NULL, 0, 32), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&am, A, 3, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&bm, b, 3, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_lstsq_f32(am, bm, 0.0f, &ws, &stats), NW_INSUFFICIENT_WORKSPACE);
    return 0;
}

static int test_r08_f64_parity(void) {
    double A[4] = {4.0, 1.0, 1.0, 3.0};
    double b[2] = {1.0, 2.0};
    nw_mat_f64 a, bm;
    nw_backend_info info = nw_backend_scalar_info();
    ASSERT((info.caps & NW_CAP_F64) != 0);
    ASSERT((info.caps & NW_CAP_C32) != 0);
    ASSERT((info.caps & NW_CAP_C64) != 0);
    ASSERT_EQ_STATUS(nw_mat_f64_from_rowmajor(&a, A, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_chol_factor_f64(NW_UPLO_LOWER, nw_mat_f64_as_const(a), a), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f64_from_colmajor(&bm, b, 2, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_chol_solve_f64(NW_UPLO_LOWER, nw_mat_f64_as_const(a), bm), NW_OK);
    ASSERT_NEAR(A[0], 2.0, 1e-12);
    ASSERT(isfinite(b[0]) && isfinite(b[1]));
    return 0;
}

static int test_r09_cblas_dispatch(void) {
    nw_backend_info active = nw_backend_active_info();
#ifdef NW_HAVE_CBLAS
    ASSERT((active.caps & NW_CAP_CBLAS) != 0);
#else
    ASSERT((active.caps & NW_CAP_CBLAS) == 0);
#endif
    (void)active;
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

static int test_r11_statuses(void) {
    float bad[4] = {1.0f, 0.0f, 0.0f, -1.0f};
    float nanA[4] = {NAN, 0.0f, 0.0f, 1.0f};
    float S[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    size_t ipiv[2];
    nw_mat_f32 am;
    nw_factor_stats stats;
    ASSERT(NW_INVALID_SHAPE != NW_SINGULAR);
    ASSERT(NW_SINGULAR != NW_NOT_POSITIVE_DEFINITE);
    ASSERT(NW_NOT_POSITIVE_DEFINITE != NW_NONFINITE);
    ASSERT(NW_NONFINITE != NW_INSUFFICIENT_WORKSPACE);
    ASSERT(NW_RANK_DEFICIENT != NW_NO_CONVERGENCE);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&am, bad, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(am), am),
                     NW_NOT_POSITIVE_DEFINITE);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&am, nanA, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(am), am),
                     NW_NONFINITE);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&am, S, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_lu_factor_f32(am, ipiv, 2, &stats), NW_SINGULAR);
    ASSERT(stats.rank < 2);
    return 0;
}

static int test_r12_no_global_alloc(void) {
    unsigned char storage[64] NW_ALIGNED(32);
    nw_workspace ws;
    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT(ws.base == storage);
    ASSERT(ws.cap == sizeof(storage));
    ASSERT(ws.used == 0);
    return 0;
}

static int test_r13_svd(void) {
    float A0[6] = {3.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f};
    float A[6];
    float sbuf[2];
    float U[6];
    float V[4];
    unsigned char storage[1024] NW_ALIGNED(32);
    nw_workspace ws;
    nw_workspace_need need;
    nw_mat_f32 a, u, v;
    nw_vec_f32 s;
    nw_factor_stats stats;
    size_t i, j, k;
    ASSERT_EQ_STATUS(nw_svd_work_f32(3, 2, &need), NW_OK);
    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    for (i = 0; i < 6; ++i) {
        A[i] = A0[i];
    }
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, 3, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&s, sbuf, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&u, U, 3, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&v, V, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_svd_f32(a, s, &u, &v, &ws, &stats), NW_OK);
    ASSERT(stats.rank == 2);
    ASSERT(fabsf(sbuf[0] - 3.0f) < 1e-4f);
    ASSERT(fabsf(sbuf[1] - 2.0f) < 1e-4f);
    for (i = 0; i < 3; ++i) {
        for (j = 0; j < 2; ++j) {
            float acc = 0.0f;
            for (k = 0; k < 2; ++k) {
                acc += U[i * 2 + k] * sbuf[k] * V[j * 2 + k];
            }
            ASSERT(fabsf(acc - A0[i * 2 + j]) < 1e-4f);
        }
    }
    return 0;
}

static int test_r14_lstsq(void) {
    float A0[6] = {1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f};
    float A[6];
    float b[3] = {3.0f, 1.0f, 2.0f};
    unsigned char storage[1024] NW_ALIGNED(32);
    nw_workspace ws;
    nw_workspace_need need;
    nw_mat_f32 am, bm;
    nw_factor_stats stats;
    size_t i;
    ASSERT_EQ_STATUS(nw_lstsq_work_f32(3, 2, 1, &need), NW_OK);
    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    for (i = 0; i < 6; ++i) {
        A[i] = A0[i];
    }
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&am, A, 3, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&bm, b, 3, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_lstsq_f32(am, bm, 0.0f, &ws, &stats), NW_OK);
    ASSERT(stats.rank == 2);
    ASSERT(fabsf(b[0] - 1.0f) < 1e-4f);
    ASSERT(fabsf(b[1] - 2.0f) < 1e-4f);
    return 0;
}

int main(void) {
    if (test_r01_chol_inplace()) return 1;
    if (test_r02_transpose_gemm()) return 1;
    if (test_r03_column_view()) return 1;
    if (test_r04_diagonal_view()) return 1;
    if (test_r05_qr_householder()) return 1;
    if (test_r06_shape()) return 1;
    if (test_r07_workspace()) return 1;
    if (test_r08_f64_parity()) return 1;
    if (test_r09_cblas_dispatch()) return 1;
    if (test_r10_gemv_beta0()) return 1;
    if (test_r11_statuses()) return 1;
    if (test_r12_no_global_alloc()) return 1;
    if (test_r13_svd()) return 1;
    if (test_r14_lstsq()) return 1;
    puts("PASS test_regressions R01-R14");
    return 0;
}
