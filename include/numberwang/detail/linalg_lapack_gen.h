/*
 * Included from linalg_gen.h. Official LAPACKE Cholesky dispatch.
 * Returns 1 if LAPACK executed the op (then *st is the result), 0 to
 * continue on the scalar path. Never mutates outputs when returning 0.
 */

NW_INLINE int NW_PASTE2(nw_chol_factor_try_lapack_, NW_SFX)(nw_uplo uplo, NW_CMAT a,
                                                            NW_MAT l, nw_status *st) {
#ifdef NW_HAVE_LAPACK
    lapack_int n, lda, lda_a;
    int layout_a, layout_l;
    lapack_int info;
    int inplace;
    size_t i, j;
    if (!st) {
        return 0;
    }
    if (a.rows != a.cols || l.rows != l.cols || a.rows != l.rows) {
        return 0;
    }
    if (a.rows == 0) {
        return 0;
    }
#if NW_LAPACK_BACKEND != NW_LAPACK_LAPACK
    if (a.rows < (size_t)NW_LAPACK_MIN) {
        return 0;
    }
#endif
    layout_a = nw_mat_lapack_layout(a.rows, a.cols, a.rs, a.cs, &lda_a);
    layout_l = nw_mat_lapack_layout(l.rows, l.cols, l.rs, l.cs, &lda);
    if (layout_a == 0 || layout_l == 0 || layout_a != layout_l) {
        return 0;
    }
    (void)lda_a;
    if (!nw_size_to_lapack_int(a.rows, &n)) {
        return 0;
    }
    inplace = (a.data == l.data && a.rs == l.rs && a.cs == l.cs);
    if (!inplace) {
        if (uplo == NW_UPLO_LOWER) {
            for (j = 0; j < a.rows; ++j) {
                for (i = j; i < a.rows; ++i) {
                    NW_MGET(l, i, j) = NW_MGET(a, i, j);
                }
            }
        } else {
            for (j = 0; j < a.rows; ++j) {
                for (i = 0; i <= j; ++i) {
                    NW_MGET(l, i, j) = NW_MGET(a, i, j);
                }
            }
        }
    }
    info = NW_PASTE2(LAPACKE_, NW_LAPACKE_POTRF)(layout_l, nw_uplo_to_lapack(uplo),
                                                 n, NW_LAPACK_CAST(l.data), lda);
    *st = nw_lapack_info_status(info);
    return 1;
#else
    (void)uplo;
    (void)a;
    (void)l;
    (void)st;
    return 0;
#endif
}

NW_INLINE int NW_PASTE2(nw_chol_solve_try_lapack_, NW_SFX)(nw_uplo uplo, NW_CMAT l,
                                                           NW_MAT b, nw_status *st) {
#ifdef NW_HAVE_LAPACK
    lapack_int n, nrhs, lda, ldb;
    int layout_l, layout_b;
    lapack_int info;
    if (!st) {
        return 0;
    }
    if (l.rows != l.cols || b.rows != l.rows) {
        return 0;
    }
    if (l.rows == 0 || b.cols == 0) {
        *st = NW_OK;
        return 1;
    }
#if NW_LAPACK_BACKEND != NW_LAPACK_LAPACK
    if (l.rows < (size_t)NW_LAPACK_MIN) {
        return 0;
    }
#endif
    layout_l = nw_mat_lapack_layout(l.rows, l.cols, l.rs, l.cs, &lda);
    layout_b = nw_mat_lapack_layout(b.rows, b.cols, b.rs, b.cs, &ldb);
    if (layout_l == 0 || layout_b == 0 || layout_l != layout_b) {
        return 0;
    }
    if (!nw_size_to_lapack_int(l.rows, &n) ||
        !nw_size_to_lapack_int(b.cols, &nrhs)) {
        return 0;
    }
    info = NW_PASTE2(LAPACKE_, NW_LAPACKE_POTRS)(layout_l, nw_uplo_to_lapack(uplo),
                                                 n, nrhs, NW_LAPACK_CCAST(l.data), lda,
                                                 NW_LAPACK_CAST(b.data), ldb);
    *st = nw_lapack_info_status(info);
    return 1;
#else
    (void)uplo;
    (void)l;
    (void)b;
    (void)st;
    return 0;
#endif
}
