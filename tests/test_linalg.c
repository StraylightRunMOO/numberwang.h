#include "numberwang/numberwang.h"
#include "test_common.h"

static int near_f32(float a, float b, float scale) {
    float tol = 128.0f * FLT_EPSILON * (1.0f + fabsf(scale) + fabsf(b));
    if (tol < 1e-5f) {
        tol = 1e-5f;
    }
    return fabsf(a - b) <= tol;
}

static int near_f64(double a, double b, double scale) {
    double tol = 128.0 * DBL_EPSILON * (1.0 + fabs(scale) + fabs(b));
    if (tol < 1e-12) {
        tol = 1e-12;
    }
    return fabs(a - b) <= tol;
}

static int fill_identity_f32(float *q, size_t m, size_t n) {
    size_t i, j;
    for (i = 0; i < m; ++i) {
        for (j = 0; j < n; ++j) {
            q[i * n + j] = (i == j) ? 1.0f : 0.0f;
        }
    }
    return 0;
}

/* R01: in-place Cholesky must read A before writing L. Zeroing first fails. */
static int test_r01_chol_inplace(void) {
    float A[4] = {4.0f, 1.0f, 1.0f, 3.0f};
    float Lbuf[4];
    nw_mat_f32 a, l;
    float l00, l10, l11;
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(a), a), NW_OK);
    l00 = A[0];
    l10 = A[2];
    l11 = A[3];
    ASSERT(l00 > 0.0f);
    ASSERT_NEAR(l00, 2.0f, 1e-5);
    ASSERT_NEAR(l10, 0.5f, 1e-5);
    ASSERT_NEAR(l11 * l11, 2.75f, 1e-4);
    /* Reconstruct L L^T against the original SPD matrix. */
    ASSERT_NEAR(l00 * l00, 4.0f, 1e-4);
    ASSERT_NEAR(l10 * l00, 1.0f, 1e-4);
    ASSERT_NEAR(l10 * l10 + l11 * l11, 3.0f, 1e-4);

    /* Out of place, upper triangle of L is not required to be zeroed. */
    {
        float A2[4] = {4.0f, 1.0f, 1.0f, 3.0f};
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A2, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&l, Lbuf, 2, 2), NW_OK);
        Lbuf[0] = Lbuf[1] = Lbuf[2] = Lbuf[3] = 99.0f;
        ASSERT_EQ_STATUS(nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(a), l), NW_OK);
        ASSERT_NEAR(Lbuf[0], 2.0f, 1e-5);
        ASSERT_NEAR(Lbuf[2], 0.5f, 1e-5);
        ASSERT_NEAR(Lbuf[1], 99.0f, 0); /* unspecified triangle unchanged */
    }
    return 0;
}

static int test_chol_solve_update_status(void) {
    float A[4] = {4.0f, 1.0f, 1.0f, 3.0f};
    float b[2] = {1.0f, 2.0f};
    float x[2];
    float bad[4] = {1.0f, 0.0f, 0.0f, -1.0f};
    float nanA[4] = {NAN, 0.0f, 0.0f, 1.0f};
    unsigned char storage[256] NW_ALIGNED(32);
    nw_workspace ws;
    nw_workspace_need need;
    nw_mat_f32 am, bm;
    nw_vec_f32 xv;
    float u[2] = {1.0f, 0.0f};

    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&am, A, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&bm, b, 2, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(am), am), NW_OK);
    ASSERT_EQ_STATUS(nw_chol_solve_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(am), bm), NW_OK);
    /* A [x0,x1] = [1,2] with original A; x = A^{-1} b. */
    ASSERT(isfinite(b[0]) && isfinite(b[1]));

    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&am, bad, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(am), am),
                     NW_NOT_POSITIVE_DEFINITE);

    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&am, nanA, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(am), am),
                     NW_NONFINITE);

    {
        float rect[6] = {1, 0, 0, 1, 0, 0};
        nw_mat_f32 r;
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&r, rect, 2, 3), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(r), r),
                         NW_INVALID_SHAPE);
    }

    /* Rank-1 update of a fresh factor. */
    {
        float F[4] = {4.0f, 1.0f, 1.0f, 3.0f};
        float G[4] = {5.0f, 1.0f, 1.0f, 3.0f}; /* F + u u^T */
        ASSERT_EQ_STATUS(nw_chol_update_work_f32(2, &need), NW_OK);
        ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
        ASSERT(need.bytes <= sizeof(storage));
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&am, F, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(am), am), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&xv, u, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_update_f32(NW_UPLO_LOWER, am, 1.0f,
                                           nw_vec_f32_as_const(xv), &ws), NW_OK);
        x[0] = 1.0f;
        x[1] = 0.0f;
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&bm, x, 2, 1), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_solve_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(am), bm), NW_OK);
        /* G [x] = [1,0] → check G x_sol ≈ [1,0] via explicit mul. */
        {
            float y0 = G[0] * x[0] + G[1] * x[1];
            float y1 = G[2] * x[0] + G[3] * x[1];
            ASSERT(near_f32(y0, 1.0f, 1.0f));
            ASSERT(near_f32(y1, 0.0f, 1.0f));
        }
        ASSERT_EQ_STATUS(nw_chol_update_f32(NW_UPLO_UPPER, am, 1.0f,
                                           nw_vec_f32_as_const(xv), &ws),
                         NW_UNSUPPORTED);
        nw_workspace_reset(&ws);
        ASSERT_EQ_STATUS(nw_workspace_init(&ws, NULL, 0, 32), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_update_f32(NW_UPLO_LOWER, am, 1.0f,
                                           nw_vec_f32_as_const(xv), &ws),
                         NW_INSUFFICIENT_WORKSPACE);
    }
    return 0;
}

static int test_lu(void) {
    float A[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float b[2] = {5.0f, 11.0f}; /* A [1,2] = [5,11] */
    size_t ipiv[2];
    nw_mat_f32 a, bm;
    nw_factor_stats stats;
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_lu_factor_f32(a, ipiv, 2, &stats), NW_OK);
    ASSERT(stats.rank == 2);
    ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&bm, b, 2, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_lu_solve_f32(NW_NO_TRANS, nw_mat_f32_as_const(a), ipiv, 2, bm), NW_OK);
    ASSERT(near_f32(b[0], 1.0f, 1.0f));
    ASSERT(near_f32(b[1], 2.0f, 2.0f));

    {
        float S[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, S, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_lu_factor_f32(a, ipiv, 2, &stats), NW_SINGULAR);
        ASSERT(stats.rank < 2);
    }
    {
        float Z[4] = {0, 0, 0, 0};
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, Z, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_lu_factor_f32(a, ipiv, 2, &stats), NW_SINGULAR);
        ASSERT(stats.rank == 0);
    }
    return 0;
}

static int test_r05_qr(void) {
    float A0[6] = {1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f}; /* 3x2 row-major */
    float A[6];
    float tau_b[2];
    float Q[9];
    float R[4];
    float C[6];
    nw_mat_f32 a, q;
    nw_vec_f32 tau;
    nw_factor_stats stats;
    size_t i, j, k;
    for (i = 0; i < 6; ++i) {
        A[i] = A0[i];
    }
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, 3, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&tau, tau_b, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_qr_factor_f32(a, tau, NULL, &stats), NW_OK);
    ASSERT(stats.rank == 2);

    /* Compact Householder: below-diagonal is v, not Q (R05). */
    fill_identity_f32(Q, 3, 3);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&q, Q, 3, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_qr_apply_f32(NW_SIDE_LEFT, NW_NO_TRANS, nw_mat_f32_as_const(a),
                                     nw_vec_f32_as_const(tau), q, NULL), NW_OK);
    ASSERT(fabsf(A[1 * 2 + 0] - Q[1 * 3 + 0]) > 1e-3f);

    /* Thin R from the factored triangle; Q_thin is first 2 columns of Q. */
    R[0] = A[0];
    R[1] = A[1];
    R[2] = 0.0f;
    R[3] = A[1 * 2 + 1];
    /* C = Q[:, :2] R */
    for (i = 0; i < 3; ++i) {
        for (j = 0; j < 2; ++j) {
            float acc = 0.0f;
            for (k = 0; k < 2; ++k) {
                float qik = Q[i * 3 + k];
                float rkj = (k <= j) ? ((k == 0) ? ((j == 0) ? R[0] : R[1]) : ((j == 0) ? 0.0f : R[3])) : 0.0f;
                acc += qik * rkj;
            }
            C[i * 2 + j] = acc;
        }
    }
    for (i = 0; i < 6; ++i) {
        if (!near_f32(C[i], A0[i], A0[i])) {
            printf("FAIL qr reconstruct %zu got %g expect %g\n", i, (double)C[i], (double)A0[i]);
            return 1;
        }
    }
    /* Q^T Q ≈ I on the leading 2 columns. */
    for (i = 0; i < 2; ++i) {
        for (j = 0; j < 2; ++j) {
            float acc = 0.0f;
            for (k = 0; k < 3; ++k) {
                acc += Q[k * 3 + i] * Q[k * 3 + j];
            }
            if (!near_f32(acc, (i == j) ? 1.0f : 0.0f, 1.0f)) {
                printf("FAIL qr ortho %zu %zu %g\n", i, j, (double)acc);
                return 1;
            }
        }
    }
    ASSERT_EQ_STATUS(nw_qr_apply_f32(NW_SIDE_RIGHT, NW_NO_TRANS, nw_mat_f32_as_const(a),
                                     nw_vec_f32_as_const(tau), q, NULL),
                     NW_UNSUPPORTED);
    return 0;
}

static int test_r14_lstsq(void) {
    float A0[6] = {1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f}; /* 3x2 */
    float A[6];
    float b[3] = {3.0f, 1.0f, 2.0f}; /* A [1,2] */
    unsigned char storage[1024] NW_ALIGNED(32);
    nw_workspace ws;
    nw_workspace_need need;
    nw_mat_f32 am, bm;
    nw_factor_stats stats;
    size_t i;

    ASSERT_EQ_STATUS(nw_lstsq_work_f32(3, 2, 1, &need), NW_OK);
    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT(need.bytes <= sizeof(storage));
    for (i = 0; i < 6; ++i) {
        A[i] = A0[i];
    }
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&am, A, 3, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&bm, b, 3, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_lstsq_f32(am, bm, 0.0f, &ws, &stats), NW_OK);
    ASSERT(stats.rank == 2);
    ASSERT(near_f32(b[0], 1.0f, 1.0f));
    ASSERT(near_f32(b[1], 2.0f, 2.0f));

    /* Underdetermined is not implemented. */
    {
        float W[6] = {1, 0, 0, 1, 0, 0};
        float y[2] = {1, 1};
        nw_mat_f32 wm, ym;
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&wm, W, 2, 3), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&ym, y, 2, 1), NW_OK);
        ASSERT_EQ_STATUS(nw_lstsq_f32(wm, ym, 0.0f, &ws, &stats), NW_UNSUPPORTED);
    }

    /* Rank-deficient: columns of A are parallel. Solution is written; status reports it. */
    {
        float D[6] = {1, 1, 2, 2, 3, 3};
        float y[3] = {1, 2, 3};
        nw_mat_f32 dm, ym;
        nw_workspace_reset(&ws);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&dm, D, 3, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&ym, y, 3, 1), NW_OK);
        ASSERT_EQ_STATUS(nw_lstsq_f32(dm, ym, 0.0f, &ws, &stats), NW_RANK_DEFICIENT);
        ASSERT(stats.rank == 1);
    }

    nw_workspace_reset(&ws);
    ASSERT_EQ_STATUS(nw_workspace_init(&ws, NULL, 0, 32), NW_OK);
    for (i = 0; i < 6; ++i) {
        A[i] = A0[i];
    }
    b[0] = 3.0f;
    b[1] = 1.0f;
    b[2] = 2.0f;
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&am, A, 3, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&bm, b, 3, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_lstsq_f32(am, bm, 0.0f, &ws, &stats), NW_INSUFFICIENT_WORKSPACE);
    return 0;
}

static int test_r13_svd(void) {
    float A0[6] = {3.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f}; /* 3x2, s = 3, 2 */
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
    ASSERT(near_f32(sbuf[0], 3.0f, 3.0f));
    ASSERT(near_f32(sbuf[1], 2.0f, 2.0f));
    /* A ≈ U S V^T */
    for (i = 0; i < 3; ++i) {
        for (j = 0; j < 2; ++j) {
            float acc = 0.0f;
            for (k = 0; k < 2; ++k) {
                acc += U[i * 2 + k] * sbuf[k] * V[j * 2 + k];
            }
            if (!near_f32(acc, A0[i * 2 + j], A0[i * 2 + j])) {
                printf("FAIL svd recon %zu %zu got %g expect %g\n",
                       i, j, (double)acc, (double)A0[i * 2 + j]);
                return 1;
            }
        }
    }
    /* V^T V ≈ I */
    for (i = 0; i < 2; ++i) {
        for (j = 0; j < 2; ++j) {
            float acc = 0.0f;
            for (k = 0; k < 2; ++k) {
                acc += V[k * 2 + i] * V[k * 2 + j];
            }
            if (!near_f32(acc, (i == j) ? 1.0f : 0.0f, 1.0f)) {
                printf("FAIL svd V ortho %zu %zu %g\n", i, j, (double)acc);
                return 1;
            }
        }
    }

    nw_workspace_reset(&ws);
    ASSERT_EQ_STATUS(nw_workspace_init(&ws, NULL, 0, 32), NW_OK);
    for (i = 0; i < 6; ++i) {
        A[i] = A0[i];
    }
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, 3, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_svd_f32(a, s, &u, &v, &ws, &stats), NW_INSUFFICIENT_WORKSPACE);
    return 0;
}

static int test_r08_parity(void) {
    /* f64 Cholesky + solve */
    {
        double A[4] = {4.0, 1.0, 1.0, 3.0};
        double b[2] = {1.0, 2.0};
        nw_mat_f64 a, bm;
        ASSERT_EQ_STATUS(nw_mat_f64_from_rowmajor(&a, A, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_factor_f64(NW_UPLO_LOWER, nw_mat_f64_as_const(a), a), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f64_from_colmajor(&bm, b, 2, 1), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_solve_f64(NW_UPLO_LOWER, nw_mat_f64_as_const(a), bm), NW_OK);
        ASSERT(near_f64(A[0], 2.0, 2.0));
        ASSERT(isfinite(b[0]) && isfinite(b[1]));
    }
    /* c32 Hermitian Cholesky: [[2, 1-i],[1+i, 2]] */
    {
        nw_c32 A[4];
        nw_c32 b[2];
        nw_c32 orig[4];
        nw_mat_c32 a, bm;
        size_t i, k;
        A[0] = nw_c32_make(2.0f, 0.0f);
        A[1] = nw_c32_make(1.0f, -1.0f);
        A[2] = nw_c32_make(1.0f, 1.0f);
        A[3] = nw_c32_make(2.0f, 0.0f);
        for (i = 0; i < 4; ++i) {
            orig[i] = A[i];
        }
        b[0] = nw_c32_make(1.0f, 0.0f);
        b[1] = nw_c32_make(0.0f, 1.0f);
        ASSERT_EQ_STATUS(nw_mat_c32_from_rowmajor(&a, A, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_factor_c32(NW_UPLO_LOWER, nw_mat_c32_as_const(a), a), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_c32_from_colmajor(&bm, b, 2, 1), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_solve_c32(NW_UPLO_LOWER, nw_mat_c32_as_const(a), bm), NW_OK);
        /* Reconstruct L L^H ≈ orig on the lower triangle / all entries via multiply. */
        {
            nw_c32 y0 = nw_c32_zero();
            nw_c32 y1 = nw_c32_zero();
            /* orig * x should equal the original rhs [1, i] */
            for (k = 0; k < 2; ++k) {
                y0 = nw_c32_add(y0, nw_c32_mul(orig[0 * 2 + k], b[k]));
                y1 = nw_c32_add(y1, nw_c32_mul(orig[1 * 2 + k], b[k]));
            }
            ASSERT(near_f32(y0.re, 1.0f, 1.0f) && near_f32(y0.im, 0.0f, 1.0f));
            ASSERT(near_f32(y1.re, 0.0f, 1.0f) && near_f32(y1.im, 1.0f, 1.0f));
        }
    }
    /* c64 QR reconstruct 2x2 */
    {
        nw_c64 A0[4];
        nw_c64 A[4];
        nw_c64 tau_b[2];
        nw_c64 Q[4];
        nw_mat_c64 a, q;
        nw_vec_c64 tau;
        size_t i, j, k;
        A0[0] = nw_c64_make(1.0, 0.0);
        A0[1] = nw_c64_make(0.0, 1.0);
        A0[2] = nw_c64_make(0.0, -1.0);
        A0[3] = nw_c64_make(1.0, 0.0);
        for (i = 0; i < 4; ++i) {
            A[i] = A0[i];
        }
        ASSERT_EQ_STATUS(nw_mat_c64_from_rowmajor(&a, A, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_c64_from_span(&tau, tau_b, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_qr_factor_c64(a, tau, NULL, NULL), NW_OK);
        for (i = 0; i < 2; ++i) {
            for (j = 0; j < 2; ++j) {
                Q[i * 2 + j] = (i == j) ? nw_c64_one() : nw_c64_zero();
            }
        }
        ASSERT_EQ_STATUS(nw_mat_c64_from_rowmajor(&q, Q, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_qr_apply_c64(NW_SIDE_LEFT, NW_NO_TRANS, nw_mat_c64_as_const(a),
                                         nw_vec_c64_as_const(tau), q, NULL), NW_OK);
        for (i = 0; i < 2; ++i) {
            for (j = 0; j < 2; ++j) {
                nw_c64 acc = nw_c64_zero();
                for (k = 0; k < 2; ++k) {
                    nw_c64 rkj = (k > j) ? nw_c64_zero() : A[k * 2 + j];
                    acc = nw_c64_add(acc, nw_c64_mul(Q[i * 2 + k], rkj));
                }
                if (!near_f64(acc.re, A0[i * 2 + j].re, 1.0) ||
                    !near_f64(acc.im, A0[i * 2 + j].im, 1.0)) {
                    printf("FAIL c64 qr recon\n");
                    return 1;
                }
            }
        }
        ASSERT_EQ_STATUS(nw_qr_apply_c64(NW_SIDE_LEFT, NW_TRANS, nw_mat_c64_as_const(a),
                                         nw_vec_c64_as_const(tau), q, NULL),
                         NW_UNSUPPORTED);
    }
    return 0;
}

static int test_empty_and_upper(void) {
    nw_mat_f32 a, b;
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, NULL, 0, 0), NW_OK);
    ASSERT_EQ_STATUS(nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(a), a), NW_OK);
    ASSERT_EQ_STATUS(nw_chol_solve_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(a), a), NW_OK);
    ASSERT_EQ_STATUS(nw_lu_factor_f32(a, NULL, 0, NULL), NW_OK);

    {
        float U[4] = {4.0f, 1.0f, 1.0f, 3.0f};
        float rhs[2] = {1.0f, 2.0f};
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, U, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_factor_f32(NW_UPLO_UPPER, nw_mat_f32_as_const(a), a), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&b, rhs, 2, 1), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_solve_f32(NW_UPLO_UPPER, nw_mat_f32_as_const(a), b), NW_OK);
        ASSERT(isfinite(rhs[0]) && isfinite(rhs[1]));
    }
    return 0;
}

static int test_chol_lapack_cutoff(void) {
    /* n == NW_LAPACK_MIN hits AUTO LAPACK when NUMBERWANG_LAPACK is on. */
    enum { N = 32 };
    float A[N * N];
    float b[N];
    nw_mat_f32 am, bm;
    size_t i, j;
    for (i = 0; i < (size_t)N; ++i) {
        for (j = 0; j < (size_t)N; ++j) {
            A[i * (size_t)N + j] = (i == j) ? 4.0f : 0.0f;
        }
        b[i] = 1.0f;
    }
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&am, A, (size_t)N, (size_t)N), NW_OK);
    ASSERT_EQ_STATUS(nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(am), am),
                     NW_OK);
    ASSERT_NEAR(A[0], 2.0f, 1e-5);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&bm, b, (size_t)N, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_chol_solve_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(am), bm),
                     NW_OK);
    for (i = 0; i < (size_t)N; ++i) {
        ASSERT_NEAR(b[i], 0.25f, 1e-5);
    }
    return 0;
}

int test_linalg(void) {
    if (test_r01_chol_inplace()) return 1;
    if (test_chol_solve_update_status()) return 1;
    if (test_chol_lapack_cutoff()) return 1;
    if (test_lu()) return 1;
    if (test_r05_qr()) return 1;
    if (test_r14_lstsq()) return 1;
    if (test_r13_svd()) return 1;
    if (test_r08_parity()) return 1;
    if (test_empty_and_upper()) return 1;
    printf("PASS test_linalg\n");
    return 0;
}
