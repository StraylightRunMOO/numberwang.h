/*
 * Included from blas_gen.h. Official CBLAS dispatch (R09).
 * Returns 1 if CBLAS executed the op, 0 if the caller should continue.
 * Does not mutate outputs when returning 0. Never sets provider threads.
 */

NW_INLINE int NW_PASTE2(nw_axpy_try_cblas_, NW_SFX)(NW_SCALAR alpha, NW_CVEC x, NW_VEC y) {
#ifdef NW_HAVE_CBLAS
    blasint n;
    blasint incx;
    blasint incy;
#if NW_BLAS_BACKEND == NW_BLAS_AUTO
    if (x.n < (size_t)NW_CBLAS_AXPY_MIN) {
        return 0;
    }
#endif
    if (!nw_size_to_blasint(x.n, &n) ||
        !nw_ptrdiff_to_blasint(x.stride, &incx) ||
        !nw_ptrdiff_to_blasint(y.stride, &incy)) {
        return 0;
    }
#if NW_IS_COMPLEX
    NW_PASTE2(cblas_, NW_CBLAS_AXPY)(n, (const void *)&alpha, (const void *)x.data, incx,
                                     (void *)y.data, incy);
#else
    NW_PASTE2(cblas_, NW_CBLAS_AXPY)(n, alpha, x.data, incx, y.data, incy);
#endif
    return 1;
#else
    (void)alpha;
    (void)x;
    (void)y;
    return 0;
#endif
}

NW_INLINE int NW_PASTE2(nw_scal_try_cblas_, NW_SFX)(NW_SCALAR alpha, NW_VEC x) {
#ifdef NW_HAVE_CBLAS
    blasint n;
    blasint incx;
#if NW_BLAS_BACKEND == NW_BLAS_AUTO
    if (x.n < (size_t)NW_CBLAS_SCAL_MIN) {
        return 0;
    }
#endif
    if (!nw_size_to_blasint(x.n, &n) || !nw_ptrdiff_to_blasint(x.stride, &incx)) {
        return 0;
    }
#if NW_IS_COMPLEX
    NW_PASTE2(cblas_, NW_CBLAS_SCAL)(n, (const void *)&alpha, (void *)x.data, incx);
#else
    NW_PASTE2(cblas_, NW_CBLAS_SCAL)(n, alpha, x.data, incx);
#endif
    return 1;
#else
    (void)alpha;
    (void)x;
    return 0;
#endif
}

NW_INLINE int NW_PASTE2(nw_copy_try_cblas_, NW_SFX)(NW_CVEC x, NW_VEC y) {
#ifdef NW_HAVE_CBLAS
    blasint n;
    blasint incx;
    blasint incy;
#if NW_BLAS_BACKEND == NW_BLAS_AUTO
    if (x.n < (size_t)NW_CBLAS_COPY_MIN) {
        return 0;
    }
#endif
    if (!nw_size_to_blasint(x.n, &n) ||
        !nw_ptrdiff_to_blasint(x.stride, &incx) ||
        !nw_ptrdiff_to_blasint(y.stride, &incy)) {
        return 0;
    }
    NW_PASTE2(cblas_, NW_CBLAS_COPY)(n, x.data, incx, y.data, incy);
    return 1;
#else
    (void)x;
    (void)y;
    return 0;
#endif
}

NW_INLINE int NW_PASTE2(nw_dotu_try_cblas_, NW_SFX)(NW_CVEC x, NW_CVEC y, NW_SCALAR *out) {
#ifdef NW_HAVE_CBLAS
    blasint n;
    blasint incx;
    blasint incy;
#if NW_BLAS_BACKEND == NW_BLAS_AUTO
    if (x.n < (size_t)NW_CBLAS_DOT_MIN) {
        return 0;
    }
#endif
    if (!nw_size_to_blasint(x.n, &n) ||
        !nw_ptrdiff_to_blasint(x.stride, &incx) ||
        !nw_ptrdiff_to_blasint(y.stride, &incy)) {
        return 0;
    }
#if NW_IS_COMPLEX
    NW_PASTE2(cblas_, NW_CBLAS_DOTU_SUB)(n, (const void *)x.data, incx,
                                         (const void *)y.data, incy, (void *)out);
#else
    *out = NW_PASTE2(cblas_, NW_CBLAS_DOT)(n, x.data, incx, y.data, incy);
#endif
    return 1;
#else
    (void)x;
    (void)y;
    (void)out;
    return 0;
#endif
}

NW_INLINE int NW_PASTE2(nw_dotc_try_cblas_, NW_SFX)(NW_CVEC x, NW_CVEC y, NW_SCALAR *out) {
#ifdef NW_HAVE_CBLAS
    blasint n;
    blasint incx;
    blasint incy;
#if NW_BLAS_BACKEND == NW_BLAS_AUTO
    if (x.n < (size_t)NW_CBLAS_DOT_MIN) {
        return 0;
    }
#endif
    if (!nw_size_to_blasint(x.n, &n) ||
        !nw_ptrdiff_to_blasint(x.stride, &incx) ||
        !nw_ptrdiff_to_blasint(y.stride, &incy)) {
        return 0;
    }
#if NW_IS_COMPLEX
    NW_PASTE2(cblas_, NW_CBLAS_DOTC_SUB)(n, (const void *)x.data, incx,
                                         (const void *)y.data, incy, (void *)out);
#else
    *out = NW_PASTE2(cblas_, NW_CBLAS_DOT)(n, x.data, incx, y.data, incy);
#endif
    return 1;
#else
    (void)x;
    (void)y;
    (void)out;
    return 0;
#endif
}

#ifdef NW_HAVE_CBLAS
NW_INLINE int NW_PASTE2(nw_cmat_cblas_layout_, NW_SFX)(NW_CMAT a, int *row_major, blasint *ld) {
    blasint lda;
    if (!row_major || !ld || a.rows == 0 || a.cols == 0) {
        return 0;
    }
    if (a.cs == 1 && (size_t)a.rs >= a.cols) {
        if (!nw_size_to_blasint((size_t)a.rs, &lda)) {
            return 0;
        }
        *row_major = 1;
        *ld = lda;
        return 1;
    }
    if (a.rs == 1 && (size_t)a.cs >= a.rows) {
        if (!nw_size_to_blasint((size_t)a.cs, &lda)) {
            return 0;
        }
        *row_major = 0;
        *ld = lda;
        return 1;
    }
    return 0;
}
#endif

NW_INLINE int NW_PASTE2(nw_gemv_try_cblas_, NW_SFX)(nw_trans trans, NW_SCALAR alpha, NW_CMAT a,
                                                     NW_CVEC x, NW_SCALAR beta, NW_VEC y) {
#ifdef NW_HAVE_CBLAS
    int row_major;
    blasint lda;
    blasint M;
    blasint N;
    blasint incx;
    blasint incy;
    CBLAS_ORDER order;
    CBLAS_TRANSPOSE ct;
#if NW_BLAS_BACKEND == NW_BLAS_AUTO
    if (a.rows * a.cols < (size_t)NW_CBLAS_GEMV_MIN) {
        return 0;
    }
#endif
    if (!NW_PASTE2(nw_cmat_cblas_layout_, NW_SFX)(a, &row_major, &lda)) {
        return 0;
    }
    if (!nw_size_to_blasint(a.rows, &M) || !nw_size_to_blasint(a.cols, &N) ||
        !nw_ptrdiff_to_blasint(x.stride, &incx) ||
        !nw_ptrdiff_to_blasint(y.stride, &incy)) {
        return 0;
    }
    order = row_major ? CblasRowMajor : CblasColMajor;
    ct = nw_trans_to_cblas(trans, NW_IS_COMPLEX);
#if NW_IS_COMPLEX
    NW_PASTE2(cblas_, NW_CBLAS_GEMV)(order, ct, M, N, (const void *)&alpha, (const void *)a.data,
                                     lda, (const void *)x.data, incx, (const void *)&beta,
                                     (void *)y.data, incy);
#else
    NW_PASTE2(cblas_, NW_CBLAS_GEMV)(order, ct, M, N, alpha, a.data, lda, x.data, incx,
                                     beta, y.data, incy);
#endif
    return 1;
#else
    (void)trans;
    (void)alpha;
    (void)a;
    (void)x;
    (void)beta;
    (void)y;
    return 0;
#endif
}

/* AUTO skinny skip is only valid when an ISA kernel would accept the
 * call (D028). Complex, portable scalar, and non-ISA layouts keep CBLAS. */
NW_INLINE int NW_PASTE2(nw_gemm_isa_takes_skinny_, NW_SFX)(nw_trans ta, nw_trans tb,
                                                           NW_CMAT a, NW_CMAT b, NW_MAT c) {
#if (NW_ISA_PREC == 32 && NW_HAS_ISA_F32) || (NW_ISA_PREC == 64 && NW_HAS_ISA_F64)
    NW_CMAT aop;
    NW_CMAT bop;
    int ca;
    int cb;
    int row_inner;
    int col_inner;
    if (NW_PASTE2(nw_cmat_effective_, NW_SFX)(a, ta, &aop, &ca) != NW_OK) {
        return 0;
    }
    if (NW_PASTE2(nw_cmat_effective_, NW_SFX)(b, tb, &bop, &cb) != NW_OK) {
        return 0;
    }
    (void)ca;
    (void)cb;
    row_inner = (c.cs == 1 && bop.cs == 1);
    col_inner = (c.rs == 1 && aop.rs == 1);
    if (row_inner || col_inner) {
        return 1;
    }
    if (c.cols == 1 && c.rs == 1 && bop.rs == 1) {
        return 1;
    }
    return 0;
#else
    (void)ta;
    (void)tb;
    (void)a;
    (void)b;
    (void)c;
    return 0;
#endif
}

NW_INLINE int NW_PASTE2(nw_gemm_try_cblas_, NW_SFX)(nw_trans ta, nw_trans tb,
                                                     NW_SCALAR alpha, NW_CMAT a, NW_CMAT b,
                                                     NW_SCALAR beta, NW_MAT c) {
#ifdef NW_HAVE_CBLAS
    int ra;
    int rb;
    int rc;
    blasint lda;
    blasint ldb;
    blasint ldc;
    blasint M;
    blasint N;
    blasint K;
    NW_CMAT cc;
    CBLAS_ORDER order;
    CBLAS_TRANSPOSE cta;
    CBLAS_TRANSPOSE ctb;
    cc.data = c.data;
    cc.rows = c.rows;
    cc.cols = c.cols;
    cc.rs = c.rs;
    cc.cs = c.cs;
    if (!NW_PASTE2(nw_cmat_cblas_layout_, NW_SFX)(a, &ra, &lda) ||
        !NW_PASTE2(nw_cmat_cblas_layout_, NW_SFX)(b, &rb, &ldb) ||
        !NW_PASTE2(nw_cmat_cblas_layout_, NW_SFX)(cc, &rc, &ldc)) {
        return 0;
    }
    if (ra != rb || ra != rc) {
        return 0;
    }
#if NW_BLAS_BACKEND == NW_BLAS_AUTO
    {
        size_t kdim = (ta == NW_NO_TRANS) ? a.cols : a.rows;
        size_t flops;
        if ((c.rows < (size_t)NW_CBLAS_GEMM_SKINNY ||
             c.cols < (size_t)NW_CBLAS_GEMM_SKINNY) &&
            NW_PASTE2(nw_gemm_isa_takes_skinny_, NW_SFX)(ta, tb, a, b, c)) {
            return 0;
        }
        if (nw_mul_size(c.rows, c.cols, &flops) != NW_OK ||
            nw_mul_size(flops, kdim, &flops) != NW_OK) {
            /* overflow: large enough for CBLAS */
        } else if (flops < (size_t)NW_CBLAS_GEMM_MIN * (size_t)NW_CBLAS_GEMM_MIN *
                           (size_t)NW_CBLAS_GEMM_MIN) {
            return 0;
        }
    }
#endif
    if (!nw_size_to_blasint(c.rows, &M) || !nw_size_to_blasint(c.cols, &N) ||
        !nw_size_to_blasint((ta == NW_NO_TRANS) ? a.cols : a.rows, &K)) {
        return 0;
    }
    order = ra ? CblasRowMajor : CblasColMajor;
    cta = nw_trans_to_cblas(ta, NW_IS_COMPLEX);
    ctb = nw_trans_to_cblas(tb, NW_IS_COMPLEX);
#if NW_IS_COMPLEX
    NW_PASTE2(cblas_, NW_CBLAS_GEMM)(order, cta, ctb, M, N, K, (const void *)&alpha,
                                     (const void *)a.data, lda, (const void *)b.data, ldb,
                                     (const void *)&beta, (void *)c.data, ldc);
#else
    NW_PASTE2(cblas_, NW_CBLAS_GEMM)(order, cta, ctb, M, N, K, alpha, a.data, lda, b.data, ldb,
                                     beta, c.data, ldc);
#endif
    return 1;
#else
    (void)ta;
    (void)tb;
    (void)alpha;
    (void)a;
    (void)b;
    (void)beta;
    (void)c;
    return 0;
#endif
}
