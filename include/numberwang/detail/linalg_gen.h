/*
 * Included repeatedly from linalg.h.
 * Requires the same NW_* macros as blas_gen.h plus NW_ABS, NW_EPS, NW_HYPOT.
 */

#ifndef NW_SCALAR
#  error "NW_SCALAR must be defined before including linalg_gen.h"
#endif
#ifndef NW_SFX
#  error "NW_SFX must be defined before including linalg_gen.h"
#endif

#define NW_VEC  NW_PASTE2(nw_vec_, NW_SFX)
#define NW_CVEC NW_PASTE2(nw_cvec_, NW_SFX)
#define NW_MAT  NW_PASTE2(nw_mat_, NW_SFX)
#define NW_CMAT NW_PASTE2(nw_cmat_, NW_SFX)

#define NW_VGET(v, i) ((v).data[(size_t)(i) * (size_t)(v).stride])
#define NW_MGET(a, i, j) ((a).data[(size_t)(i) * (size_t)(a).rs + (size_t)(j) * (size_t)(a).cs])

#define NW_SIGN_REAL(x) (((x) < (NW_REAL)0) ? (NW_REAL)-1 : (NW_REAL)1)

NW_INLINE nw_status NW_PASTE2(nw_alloc_n_, NW_SFX)(nw_workspace *ws, size_t n, size_t elem, void **p) {
    size_t bytes;
    nw_status st;
    if (!p) {
        return NW_INVALID_ARGUMENT;
    }
    if (n == 0) {
        *p = NULL;
        return NW_OK;
    }
    st = nw_mul_size(n, elem, &bytes);
    if (st != NW_OK) {
        return st;
    }
    if (!ws) {
        return NW_INSUFFICIENT_WORKSPACE;
    }
    return nw_workspace_alloc(ws, bytes, elem, p);
}

NW_INLINE void NW_PASTE2(nw_swap_rows_, NW_SFX)(NW_MAT a, size_t r1, size_t r2) {
    size_t j;
    if (r1 == r2) {
        return;
    }
    for (j = 0; j < a.cols; ++j) {
        NW_SCALAR t = NW_MGET(a, r1, j);
        NW_MGET(a, r1, j) = NW_MGET(a, r2, j);
        NW_MGET(a, r2, j) = t;
    }
}

NW_INLINE void NW_PASTE2(nw_swap_cols_, NW_SFX)(NW_MAT a, size_t c1, size_t c2) {
    size_t i;
    if (c1 == c2) {
        return;
    }
    for (i = 0; i < a.rows; ++i) {
        NW_SCALAR t = NW_MGET(a, i, c1);
        NW_MGET(a, i, c1) = NW_MGET(a, i, c2);
        NW_MGET(a, i, c2) = t;
    }
}

NW_INLINE NW_CVEC NW_PASTE2(nw_col_cvec_, NW_SFX)(NW_MAT a, size_t c, size_t r0, size_t n) {
    NW_CVEC v;
    v.data = (n == 0) ? NULL : (a.data + r0 * (size_t)a.rs + c * (size_t)a.cs);
    v.n = n;
    v.stride = a.rs;
    return v;
}

NW_INLINE NW_VEC NW_PASTE2(nw_col_vec_, NW_SFX)(NW_MAT a, size_t c, size_t r0, size_t n) {
    NW_VEC v;
    v.data = (n == 0) ? NULL : (a.data + r0 * (size_t)a.rs + c * (size_t)a.cs);
    v.n = n;
    v.stride = a.rs;
    return v;
}

NW_INLINE nw_status NW_PASTE2(nw_larfg_, NW_SFX)(NW_MAT a, size_t k, NW_SCALAR *tau) {
    size_t nlen;
    size_t i;
    NW_SCALAR alpha;
    NW_REAL xnorm;
    NW_REAL beta;
    nw_status st;
    if (!tau) {
        return NW_INVALID_ARGUMENT;
    }
    if (k >= a.rows) {
        *tau = NW_ZERO;
        return NW_OK;
    }
    nlen = a.rows - k;
    alpha = NW_MGET(a, k, k);
    xnorm = (NW_REAL)0;
    if (nlen > 1u) {
        st = NW_PASTE2(nw_nrm2_, NW_SFX)(NW_PASTE2(nw_col_cvec_, NW_SFX)(a, k, k + 1u, nlen - 1u), &xnorm);
        if (st != NW_OK) {
            return st;
        }
    }
#if NW_IS_COMPLEX
    {
        NW_REAL ar = NW_REAL_OF(alpha);
        NW_REAL ai = alpha.im;
        NW_SCALAR scale;
        if (xnorm == (NW_REAL)0 && ai == (NW_REAL)0) {
            *tau = NW_ZERO;
            return NW_OK;
        }
        beta = -NW_SIGN_REAL(ar) * NW_HYPOT(NW_HYPOT(ar, ai), xnorm);
        if (beta == (NW_REAL)0) {
            *tau = NW_ZERO;
            return NW_OK;
        }
        tau->re = (beta - ar) / beta;
        tau->im = -ai / beta;
        scale = NW_DIV(NW_ONE, NW_SUB(alpha, NW_FROM_REAL(beta)));
        for (i = k + 1u; i < a.rows; ++i) {
            NW_MGET(a, i, k) = NW_MUL(scale, NW_MGET(a, i, k));
        }
        NW_MGET(a, k, k) = NW_FROM_REAL(beta);
    }
#else
    if (xnorm == (NW_REAL)0) {
        *tau = NW_ZERO;
        return NW_OK;
    }
    beta = -NW_SIGN_REAL(alpha) * NW_HYPOT(alpha, xnorm);
    *tau = (beta - alpha) / beta;
    {
        NW_REAL scale = (NW_REAL)1 / (alpha - beta);
        for (i = k + 1u; i < a.rows; ++i) {
            NW_MGET(a, i, k) = NW_MGET(a, i, k) * scale;
        }
    }
    NW_MGET(a, k, k) = beta;
#endif
    return NW_OK;
}

/*
 * Apply H = I - tau v v^H from the left to columns [j0, j1) of `a`.
 * v lives in column k of `vsrc`: v[0] = 1 (implicit; vsrc[k,k] is R),
 * v[1:] = vsrc[k+1:, k]. `vsrc` and `a` may alias when the reflector
 * column is outside [j0, j1).
 */
NW_INLINE void NW_PASTE2(nw_larf_left_, NW_SFX)(NW_CMAT vsrc, size_t k, NW_SCALAR tau,
                                                NW_MAT a, size_t j0, size_t j1, int conj_tau) {
    size_t i;
    size_t j;
    size_t i1;
    NW_SCALAR tau_use = conj_tau ? NW_CONJ(tau) : tau;
    if (NW_IS_ZERO(tau) || k >= a.rows || k >= vsrc.rows) {
        return;
    }
    i1 = a.rows < vsrc.rows ? a.rows : vsrc.rows;
    for (j = j0; j < j1; ++j) {
        NW_SCALAR dot = NW_MGET(a, k, j);
        NW_SCALAR acc;
        for (i = k + 1u; i < i1; ++i) {
            dot = NW_ADD(dot, NW_MUL(NW_CONJ(NW_MGET(vsrc, i, k)), NW_MGET(a, i, j)));
        }
        acc = NW_MUL(tau_use, dot);
        NW_MGET(a, k, j) = NW_SUB(NW_MGET(a, k, j), acc);
        for (i = k + 1u; i < i1; ++i) {
            NW_MGET(a, i, j) = NW_SUB(NW_MGET(a, i, j), NW_MUL(acc, NW_MGET(vsrc, i, k)));
        }
    }
}

#include "linalg_lapack_gen.h"

NW_INLINE nw_status NW_PASTE2(nw_chol_factor_, NW_SFX)(nw_uplo uplo, NW_CMAT a, NW_MAT l) {
    nw_status st;
    size_t n;
    size_t i;
    size_t j;
    size_t k;
    int inplace;
    st = NW_PASTE2(nw_cmat_check_, NW_SFX)(a);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_mat_check_, NW_SFX)(l);
    if (st != NW_OK) {
        return st;
    }
    if (!nw_uplo_valid(uplo)) {
        return NW_INVALID_ARGUMENT;
    }
    if (a.rows != a.cols || l.rows != l.cols || a.rows != l.rows) {
        return NW_INVALID_SHAPE;
    }
    n = a.rows;
    inplace = (a.data == l.data && a.rs == l.rs && a.cs == l.cs);
    if (!inplace) {
        NW_CMAT lc;
        lc.data = l.data;
        lc.rows = l.rows;
        lc.cols = l.cols;
        lc.rs = l.rs;
        lc.cs = l.cs;
        if (NW_PASTE2(nw_cmat_span_overlap_, NW_SFX)(a, lc)) {
            return NW_INVALID_ARGUMENT;
        }
    }
    if (n == 0) {
        return NW_OK;
    }
#if NW_LAPACK_BACKEND != NW_LAPACK_SCALAR
    {
        nw_status lst = NW_OK;
        if (NW_PASTE2(nw_chol_factor_try_lapack_, NW_SFX)(uplo, a, l, &lst)) {
            nw_note_dispatch(NW_BACKEND_LAPACK);
            return lst;
        }
#  if NW_LAPACK_BACKEND == NW_LAPACK_LAPACK
        return NW_UNSUPPORTED;
#  endif
    }
#endif
    nw_note_dispatch(NW_BACKEND_SCALAR);
    if (uplo == NW_UPLO_LOWER) {
        for (j = 0; j < n; ++j) {
            NW_SCALAR t = NW_MGET(a, j, j);
            NW_REAL diag;
            NW_SCALAR ljj;
            t = NW_FROM_REAL(NW_REAL_OF(t));
            for (k = 0; k < j; ++k) {
                NW_SCALAR ljk = NW_MGET(l, j, k);
                t = NW_SUB(t, NW_MUL(ljk, NW_CONJ(ljk)));
            }
            diag = NW_REAL_OF(t);
            if (!isfinite(diag)) {
                return NW_NONFINITE;
            }
            if (diag <= (NW_REAL)0) {
                return NW_NOT_POSITIVE_DEFINITE;
            }
            ljj = NW_FROM_REAL(NW_SQRT_REAL(diag));
            NW_MGET(l, j, j) = ljj;
            for (i = j + 1u; i < n; ++i) {
                t = NW_MGET(a, i, j);
                for (k = 0; k < j; ++k) {
                    t = NW_SUB(t, NW_MUL(NW_MGET(l, i, k), NW_CONJ(NW_MGET(l, j, k))));
                }
                NW_MGET(l, i, j) = NW_DIV(t, ljj);
            }
        }
    } else {
        for (j = 0; j < n; ++j) {
            NW_SCALAR t;
            NW_REAL diag;
            NW_SCALAR ujj;
            for (i = 0; i < j; ++i) {
                t = NW_MGET(a, i, j);
                for (k = 0; k < i; ++k) {
                    t = NW_SUB(t, NW_MUL(NW_CONJ(NW_MGET(l, k, i)), NW_MGET(l, k, j)));
                }
                NW_MGET(l, i, j) = NW_DIV(t, NW_MGET(l, i, i));
            }
            t = NW_FROM_REAL(NW_REAL_OF(NW_MGET(a, j, j)));
            for (k = 0; k < j; ++k) {
                NW_SCALAR ukj = NW_MGET(l, k, j);
                t = NW_SUB(t, NW_MUL(ukj, NW_CONJ(ukj)));
            }
            diag = NW_REAL_OF(t);
            if (!isfinite(diag)) {
                return NW_NONFINITE;
            }
            if (diag <= (NW_REAL)0) {
                return NW_NOT_POSITIVE_DEFINITE;
            }
            ujj = NW_FROM_REAL(NW_SQRT_REAL(diag));
            NW_MGET(l, j, j) = ujj;
        }
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_chol_solve_, NW_SFX)(nw_uplo uplo, NW_CMAT l, NW_MAT b) {
    nw_status st;
    if (!nw_uplo_valid(uplo)) {
        return NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(nw_cmat_check_, NW_SFX)(l);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_mat_check_, NW_SFX)(b);
    if (st != NW_OK) {
        return st;
    }
    if (l.rows != l.cols || b.rows != l.rows) {
        return NW_INVALID_SHAPE;
    }
    if (l.rows == 0 || b.cols == 0) {
        return NW_OK;
    }
#if NW_LAPACK_BACKEND != NW_LAPACK_SCALAR
    {
        nw_status lst = NW_OK;
        if (NW_PASTE2(nw_chol_solve_try_lapack_, NW_SFX)(uplo, l, b, &lst)) {
            nw_note_dispatch(NW_BACKEND_LAPACK);
            return lst;
        }
#  if NW_LAPACK_BACKEND == NW_LAPACK_LAPACK
        return NW_UNSUPPORTED;
#  endif
    }
#endif
    nw_note_dispatch(NW_BACKEND_SCALAR);
    if (uplo == NW_UPLO_LOWER) {
        st = NW_PASTE2(nw_trsm_, NW_SFX)(NW_SIDE_LEFT, NW_UPLO_LOWER, NW_NO_TRANS,
                                         NW_DIAG_NON_UNIT, NW_ONE, l, b);
        if (st != NW_OK) {
            return st;
        }
        return NW_PASTE2(nw_trsm_, NW_SFX)(NW_SIDE_LEFT, NW_UPLO_LOWER, NW_CONJ_TRANS,
                                           NW_DIAG_NON_UNIT, NW_ONE, l, b);
    }
    st = NW_PASTE2(nw_trsm_, NW_SFX)(NW_SIDE_LEFT, NW_UPLO_UPPER, NW_CONJ_TRANS,
                                     NW_DIAG_NON_UNIT, NW_ONE, l, b);
    if (st != NW_OK) {
        return st;
    }
    return NW_PASTE2(nw_trsm_, NW_SFX)(NW_SIDE_LEFT, NW_UPLO_UPPER, NW_NO_TRANS,
                                       NW_DIAG_NON_UNIT, NW_ONE, l, b);
}

NW_INLINE nw_status NW_PASTE2(nw_chol_update_work_, NW_SFX)(size_t n, nw_workspace_need *need) {
    size_t bytes;
    nw_status st;
    if (!need) {
        return NW_INVALID_ARGUMENT;
    }
    need->bytes = 0;
    need->align = sizeof(NW_SCALAR);
    if (n == 0) {
        return NW_OK;
    }
    st = nw_mul_size(n, sizeof(NW_SCALAR), &bytes);
    if (st != NW_OK) {
        return st;
    }
    return nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_SCALAR));
}

NW_INLINE nw_status NW_PASTE2(nw_chol_update_, NW_SFX)(nw_uplo uplo, NW_MAT l, NW_REAL alpha,
                                                       NW_CVEC x, nw_workspace *ws) {
    nw_status st;
    size_t n;
    size_t i;
    size_t j;
    size_t mark = 0;
    NW_SCALAR *w;
    NW_REAL scale;
    int downdate;
    st = NW_PASTE2(nw_mat_check_, NW_SFX)(l);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_cvec_check_, NW_SFX)(x);
    if (st != NW_OK) {
        return st;
    }
    if (!nw_uplo_valid(uplo)) {
        return NW_INVALID_ARGUMENT;
    }
    if (l.rows != l.cols || x.n != l.rows) {
        return NW_INVALID_SHAPE;
    }
    n = l.rows;
    if (n == 0 || alpha == (NW_REAL)0) {
        return NW_OK;
    }
    downdate = alpha < (NW_REAL)0;
    scale = NW_SQRT_REAL(downdate ? -alpha : alpha);
    if (ws) {
        mark = nw_workspace_mark(ws);
    }
    st = NW_PASTE2(nw_alloc_n_, NW_SFX)(ws, n, sizeof(NW_SCALAR), (void **)&w);
    if (st != NW_OK) {
        return st;
    }
    for (i = 0; i < n; ++i) {
        w[i] = NW_MUL(NW_FROM_REAL(scale), NW_VGET(x, i));
    }
    if (uplo != NW_UPLO_LOWER) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return NW_UNSUPPORTED;
    }
    for (j = 0; j < n; ++j) {
        NW_REAL ljj = NW_REAL_OF(NW_MGET(l, j, j));
        NW_REAL xj = NW_REAL_OF(w[j]);
        NW_REAL r;
        NW_REAL c;
        NW_REAL s;
#if NW_IS_COMPLEX
        {
            NW_REAL xj_im = w[j].im;
            NW_REAL xabs = NW_HYPOT(xj, xj_im);
            if (xabs != (NW_REAL)0) {
                NW_SCALAR phase = NW_DIV(NW_CONJ(w[j]), NW_FROM_REAL(xabs));
                for (i = j; i < n; ++i) {
                    w[i] = NW_MUL(w[i], phase);
                }
                xj = xabs;
            }
        }
#endif
        if (downdate) {
            NW_REAL r2 = ljj * ljj - xj * xj;
            if (r2 <= (NW_REAL)0 || !isfinite(r2)) {
                if (ws) {
                    (void)nw_workspace_rewind(ws, mark);
                }
                return NW_NOT_POSITIVE_DEFINITE;
            }
            r = NW_SQRT_REAL(r2);
            c = r / ljj;
            s = xj / ljj;
        } else {
            r = NW_HYPOT(ljj, xj);
            if (r == (NW_REAL)0) {
                continue;
            }
            c = ljj / r;
            s = xj / r;
        }
        NW_MGET(l, j, j) = NW_FROM_REAL(r);
        for (i = j + 1u; i < n; ++i) {
            NW_SCALAR lij = NW_MGET(l, i, j);
            NW_SCALAR xi = w[i];
            if (downdate) {
                w[i] = NW_DIV(NW_SUB(xi, NW_MUL(NW_FROM_REAL(s), lij)), NW_FROM_REAL(c));
                NW_MGET(l, i, j) = NW_ADD(NW_MUL(NW_FROM_REAL(c), lij), NW_MUL(NW_FROM_REAL(s), w[i]));
            } else {
                NW_MGET(l, i, j) = NW_ADD(NW_MUL(NW_FROM_REAL(c), lij), NW_MUL(NW_FROM_REAL(s), xi));
                w[i] = NW_SUB(NW_MUL(NW_FROM_REAL(c), xi), NW_MUL(NW_FROM_REAL(s), lij));
            }
        }
    }
    if (ws) {
        (void)nw_workspace_rewind(ws, mark);
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_lu_factor_, NW_SFX)(NW_MAT a, size_t *ipiv, size_t n_ipiv,
                                                     nw_factor_stats *stats) {
    nw_status st;
    size_t m;
    size_t n;
    size_t k;
    size_t mn;
    nw_factor_stats_clear(stats);
    st = NW_PASTE2(nw_mat_check_, NW_SFX)(a);
    if (st != NW_OK) {
        return st;
    }
    m = a.rows;
    n = a.cols;
    mn = m < n ? m : n;
    if (mn > 0 && !ipiv) {
        return NW_INVALID_ARGUMENT;
    }
    if (n_ipiv < mn) {
        return NW_INVALID_ARGUMENT;
    }
    if (stats) {
        stats->rank = mn;
    }
    for (k = 0; k < mn; ++k) {
        size_t p = k;
        size_t i;
        size_t j;
        NW_REAL best = NW_ABS(NW_MGET(a, k, k));
        NW_SCALAR akk;
        for (i = k + 1u; i < m; ++i) {
            NW_REAL mag = NW_ABS(NW_MGET(a, i, k));
            if (mag > best) {
                best = mag;
                p = i;
            }
        }
        ipiv[k] = p;
        if (p != k) {
            NW_PASTE2(nw_swap_rows_, NW_SFX)(a, k, p);
        }
        akk = NW_MGET(a, k, k);
        if (!NW_IS_FINITE(akk)) {
            if (stats) {
                stats->rank = k;
            }
            return NW_NONFINITE;
        }
        if (NW_IS_ZERO(akk)) {
            if (stats) {
                stats->rank = k;
            }
            return NW_SINGULAR;
        }
        for (i = k + 1u; i < m; ++i) {
            NW_MGET(a, i, k) = NW_DIV(NW_MGET(a, i, k), akk);
            for (j = k + 1u; j < n; ++j) {
                NW_MGET(a, i, j) = NW_SUB(NW_MGET(a, i, j),
                                          NW_MUL(NW_MGET(a, i, k), NW_MGET(a, k, j)));
            }
        }
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_lu_solve_, NW_SFX)(nw_trans trans, NW_CMAT lu,
                                                    const size_t *ipiv, size_t n_ipiv, NW_MAT b) {
    nw_status st;
    size_t n;
    size_t k;
    size_t mn;
    NW_MAT bw;
    st = NW_PASTE2(nw_cmat_check_, NW_SFX)(lu);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_mat_check_, NW_SFX)(b);
    if (st != NW_OK) {
        return st;
    }
    if (!nw_trans_valid(trans)) {
        return NW_INVALID_ARGUMENT;
    }
    if (lu.rows != lu.cols || b.rows != lu.rows) {
        return NW_INVALID_SHAPE;
    }
    n = lu.rows;
    mn = n;
    if (mn > 0 && !ipiv) {
        return NW_INVALID_ARGUMENT;
    }
    if (n_ipiv < mn) {
        return NW_INVALID_ARGUMENT;
    }
    bw = b;
    if (trans == NW_NO_TRANS) {
        for (k = 0; k < mn; ++k) {
            if (ipiv[k] != k) {
                NW_PASTE2(nw_swap_rows_, NW_SFX)(bw, k, ipiv[k]);
            }
        }
        st = NW_PASTE2(nw_trsm_, NW_SFX)(NW_SIDE_LEFT, NW_UPLO_LOWER, NW_NO_TRANS,
                                         NW_DIAG_UNIT, NW_ONE, lu, bw);
        if (st != NW_OK) {
            return st;
        }
        return NW_PASTE2(nw_trsm_, NW_SFX)(NW_SIDE_LEFT, NW_UPLO_UPPER, NW_NO_TRANS,
                                           NW_DIAG_NON_UNIT, NW_ONE, lu, bw);
    }
    st = NW_PASTE2(nw_trsm_, NW_SFX)(NW_SIDE_LEFT, NW_UPLO_UPPER, trans,
                                     NW_DIAG_NON_UNIT, NW_ONE, lu, bw);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_trsm_, NW_SFX)(NW_SIDE_LEFT, NW_UPLO_LOWER, trans,
                                     NW_DIAG_UNIT, NW_ONE, lu, bw);
    if (st != NW_OK) {
        return st;
    }
    k = mn;
    while (k-- > 0) {
        if (ipiv[k] != k) {
            NW_PASTE2(nw_swap_rows_, NW_SFX)(bw, k, ipiv[k]);
        }
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_qr_factor_work_, NW_SFX)(size_t m, size_t n, nw_workspace_need *need) {
    (void)m;
    (void)n;
    if (!need) {
        return NW_INVALID_ARGUMENT;
    }
    need->bytes = 0;
    need->align = sizeof(NW_SCALAR);
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_qr_factor_, NW_SFX)(NW_MAT a, NW_VEC tau, nw_workspace *ws,
                                                     nw_factor_stats *stats) {
    nw_status st;
    size_t mn;
    size_t k;
    (void)ws;
    nw_factor_stats_clear(stats);
    st = NW_PASTE2(nw_mat_check_, NW_SFX)(a);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_vec_check_, NW_SFX)(tau);
    if (st != NW_OK) {
        return st;
    }
    mn = a.rows < a.cols ? a.rows : a.cols;
    if (tau.n < mn) {
        return NW_INVALID_SHAPE;
    }
    if (stats) {
        stats->rank = mn;
    }
    for (k = 0; k < mn; ++k) {
        NW_SCALAR tauk;
        st = NW_PASTE2(nw_larfg_, NW_SFX)(a, k, &tauk);
        if (st != NW_OK) {
            return st;
        }
        NW_VGET(tau, k) = tauk;
        if (k + 1u < a.cols) {
            NW_PASTE2(nw_larf_left_, NW_SFX)(NW_PASTE2(NW_MAT, _as_const)(a), k, tauk,
                                             a, k + 1u, a.cols, 0);
        }
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_qr_apply_, NW_SFX)(nw_side side, nw_trans trans, NW_CMAT qr,
                                                    NW_CVEC tau, NW_MAT c, nw_workspace *ws) {
    nw_status st;
    size_t mn;
    size_t k;
    int conj_tau;
    NW_CMAT cc;
    (void)ws;
    st = NW_PASTE2(nw_cmat_check_, NW_SFX)(qr);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_cvec_check_, NW_SFX)(tau);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_mat_check_, NW_SFX)(c);
    if (st != NW_OK) {
        return st;
    }
    if (!nw_side_valid(side) || !nw_trans_valid(trans)) {
        return NW_INVALID_ARGUMENT;
    }
    if (side != NW_SIDE_LEFT) {
        return NW_UNSUPPORTED;
    }
#if NW_IS_COMPLEX
    if (trans == NW_TRANS) {
        return NW_UNSUPPORTED;
    }
#endif
    if (c.rows != qr.rows) {
        return NW_INVALID_SHAPE;
    }
    mn = qr.rows < qr.cols ? qr.rows : qr.cols;
    if (tau.n < mn) {
        return NW_INVALID_SHAPE;
    }
    cc.data = c.data;
    cc.rows = c.rows;
    cc.cols = c.cols;
    cc.rs = c.rs;
    cc.cs = c.cs;
    if (NW_PASTE2(nw_cmat_span_overlap_, NW_SFX)(qr, cc)) {
        return NW_INVALID_ARGUMENT;
    }
    conj_tau = (trans != NW_NO_TRANS);
    if (trans == NW_NO_TRANS) {
        k = mn;
        while (k-- > 0) {
            NW_PASTE2(nw_larf_left_, NW_SFX)(qr, k, NW_VGET(tau, k), c, 0, c.cols, 0);
        }
    } else {
        for (k = 0; k < mn; ++k) {
            NW_PASTE2(nw_larf_left_, NW_SFX)(qr, k, NW_VGET(tau, k), c, 0, c.cols, conj_tau);
        }
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_qr_factor_pivoted_, NW_SFX)(NW_MAT a, NW_VEC tau, size_t *jpiv,
                                                             size_t n_jpiv, nw_workspace *ws,
                                                             nw_factor_stats *stats) {
    nw_status st;
    size_t mn;
    size_t k;
    size_t j;
    nw_factor_stats_clear(stats);
    (void)ws;
    st = NW_PASTE2(nw_mat_check_, NW_SFX)(a);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_vec_check_, NW_SFX)(tau);
    if (st != NW_OK) {
        return st;
    }
    mn = a.rows < a.cols ? a.rows : a.cols;
    if (tau.n < mn) {
        return NW_INVALID_SHAPE;
    }
    if (a.cols > 0 && !jpiv) {
        return NW_INVALID_ARGUMENT;
    }
    if (n_jpiv < a.cols) {
        return NW_INVALID_ARGUMENT;
    }
    for (j = 0; j < a.cols; ++j) {
        jpiv[j] = j;
    }
    for (k = 0; k < mn; ++k) {
        size_t p = k;
        NW_REAL best = (NW_REAL)-1;
        NW_SCALAR tauk;
        for (j = k; j < a.cols; ++j) {
            NW_REAL nrm;
            st = NW_PASTE2(nw_nrm2_, NW_SFX)(NW_PASTE2(nw_col_cvec_, NW_SFX)(a, j, k, a.rows - k), &nrm);
            if (st != NW_OK) {
                return st;
            }
            if (nrm > best) {
                best = nrm;
                p = j;
            }
        }
        if (p != k) {
            size_t tmp = jpiv[k];
            NW_PASTE2(nw_swap_cols_, NW_SFX)(a, k, p);
            jpiv[k] = jpiv[p];
            jpiv[p] = tmp;
        }
        st = NW_PASTE2(nw_larfg_, NW_SFX)(a, k, &tauk);
        if (st != NW_OK) {
            return st;
        }
        NW_VGET(tau, k) = tauk;
        if (k + 1u < a.cols) {
            NW_PASTE2(nw_larf_left_, NW_SFX)(NW_PASTE2(NW_MAT, _as_const)(a), k, tauk,
                                             a, k + 1u, a.cols, 0);
        }
    }
    if (stats) {
        stats->rank = mn;
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_lstsq_work_, NW_SFX)(size_t m, size_t n, size_t nrhs,
                                                      nw_workspace_need *need) {
    size_t mn;
    size_t bytes;
    nw_status st;
    if (!need) {
        return NW_INVALID_ARGUMENT;
    }
    need->bytes = 0;
    need->align = sizeof(NW_SCALAR);
    mn = m < n ? m : n;
    st = nw_mul_size(mn == 0 ? 1u : mn, sizeof(NW_SCALAR), &bytes);
    if (st != NW_OK) {
        return st;
    }
    st = nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_SCALAR));
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(n == 0 ? 1u : n, sizeof(size_t), &bytes);
    if (st != NW_OK) {
        return st;
    }
    st = nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(size_t));
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(n == 0 ? 1u : n, sizeof(NW_SCALAR), &bytes);
    if (st != NW_OK) {
        return st;
    }
    st = nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_SCALAR));
    if (st != NW_OK) {
        return st;
    }
    (void)nrhs;
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_lstsq_, NW_SFX)(NW_MAT a, NW_MAT b, NW_REAL rtol,
                                                 nw_workspace *ws, nw_factor_stats *stats) {
    nw_status st;
    size_t m;
    size_t n;
    size_t mn;
    size_t k;
    size_t j;
    size_t rank;
    size_t mark = 0;
    NW_SCALAR *tau_buf;
    size_t *jpiv;
    NW_SCALAR *perm_buf;
    NW_VEC tau;
    NW_REAL rmax;
    NW_REAL thresh;
    nw_factor_stats local;
    nw_factor_stats_clear(stats);
    st = NW_PASTE2(nw_mat_check_, NW_SFX)(a);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_mat_check_, NW_SFX)(b);
    if (st != NW_OK) {
        return st;
    }
    m = a.rows;
    n = a.cols;
    if (b.rows != m) {
        return NW_INVALID_SHAPE;
    }
    if (m < n) {
        return NW_UNSUPPORTED;
    }
    mn = n;
    if (ws) {
        mark = nw_workspace_mark(ws);
    }
    st = NW_PASTE2(nw_alloc_n_, NW_SFX)(ws, mn, sizeof(NW_SCALAR), (void **)&tau_buf);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_alloc_n_, NW_SFX)(ws, n, sizeof(size_t), (void **)&jpiv);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    st = NW_PASTE2(nw_alloc_n_, NW_SFX)(ws, n, sizeof(NW_SCALAR), (void **)&perm_buf);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    tau.data = tau_buf;
    tau.n = mn;
    tau.stride = 1;
    st = NW_PASTE2(nw_qr_factor_pivoted_, NW_SFX)(a, tau, jpiv, n, ws, &local);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    st = NW_PASTE2(nw_qr_apply_, NW_SFX)(NW_SIDE_LEFT, NW_CONJ_TRANS, NW_PASTE2(NW_MAT, _as_const)(a),
                                         NW_PASTE2(NW_VEC, _as_const)(tau), b, ws);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    rmax = (NW_REAL)0;
    for (k = 0; k < mn; ++k) {
        NW_REAL rik = NW_ABS(NW_MGET(a, k, k));
        if (rik > rmax) {
            rmax = rik;
        }
    }
    if (rtol < (NW_REAL)0) {
        rtol = (NW_REAL)0;
    }
    if (rtol == (NW_REAL)0) {
        thresh = (NW_REAL)((m > n ? m : n)) * (NW_REAL)NW_EPS * rmax;
    } else {
        thresh = rtol * rmax;
    }
    rank = 0;
    for (k = 0; k < mn; ++k) {
        if (NW_ABS(NW_MGET(a, k, k)) <= thresh) {
            break;
        }
        rank++;
    }
    if (stats) {
        stats->rank = rank;
    }
    if (rank < n) {
        for (k = rank; k < n; ++k) {
            for (j = 0; j < b.cols; ++j) {
                NW_MGET(b, k, j) = NW_ZERO;
            }
        }
    }
    if (rank > 0) {
        NW_CMAT r;
        NW_MAT y;
        r.data = a.data;
        r.rows = rank;
        r.cols = rank;
        r.rs = a.rs;
        r.cs = a.cs;
        y.data = b.data;
        y.rows = rank;
        y.cols = b.cols;
        y.rs = b.rs;
        y.cs = b.cs;
        st = NW_PASTE2(nw_trsm_, NW_SFX)(NW_SIDE_LEFT, NW_UPLO_UPPER, NW_NO_TRANS,
                                         NW_DIAG_NON_UNIT, NW_ONE, r, y);
        if (st != NW_OK) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return st;
        }
    }
    if (n > 0 && b.cols > 0) {
        size_t col;
        for (col = 0; col < b.cols; ++col) {
            for (k = 0; k < n; ++k) {
                perm_buf[k] = NW_ZERO;
            }
            for (k = 0; k < n; ++k) {
                perm_buf[jpiv[k]] = NW_MGET(b, k, col);
            }
            for (k = 0; k < n; ++k) {
                NW_MGET(b, k, col) = perm_buf[k];
            }
        }
    }
    if (ws) {
        (void)nw_workspace_rewind(ws, mark);
    }
    if (rank < n) {
        return NW_RANK_DEFICIENT;
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_svd_work_, NW_SFX)(size_t m, size_t n, nw_workspace_need *need) {
    size_t dim = m > n ? m : n;
    size_t bytes;
    nw_status st;
    if (!need) {
        return NW_INVALID_ARGUMENT;
    }
    need->bytes = 0;
    need->align = sizeof(NW_SCALAR);
    if (dim == 0) {
        return NW_OK;
    }
    st = nw_mul_size(n, n, &bytes);
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(bytes, sizeof(NW_SCALAR), &bytes);
    if (st != NW_OK) {
        return st;
    }
    return nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_SCALAR));
}

NW_INLINE nw_status NW_PASTE2(nw_svd_, NW_SFX)(NW_MAT a, NW_VEC s, NW_MAT *u, NW_MAT *v,
                                               nw_workspace *ws, nw_factor_stats *stats) {
    nw_status st;
    size_t m;
    size_t n;
    size_t minmn;
    size_t p;
    size_t q;
    size_t sweep;
    size_t mark = 0;
    size_t i;
    NW_SCALAR *vbuf = NULL;
    NW_MAT vm;
    int have_v;
    const size_t max_sweeps = 40;
    nw_factor_stats_clear(stats);
    st = NW_PASTE2(nw_mat_check_, NW_SFX)(a);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_vec_check_, NW_SFX)(s);
    if (st != NW_OK) {
        return st;
    }
    m = a.rows;
    n = a.cols;
    minmn = m < n ? m : n;
    if (s.n < minmn) {
        return NW_INVALID_SHAPE;
    }
    if (u) {
        st = NW_PASTE2(nw_mat_check_, NW_SFX)(*u);
        if (st != NW_OK) {
            return st;
        }
        if (u->rows != m || u->cols != minmn) {
            return NW_INVALID_SHAPE;
        }
    }
    if (v) {
        st = NW_PASTE2(nw_mat_check_, NW_SFX)(*v);
        if (st != NW_OK) {
            return st;
        }
        if (v->rows != n || v->cols != minmn) {
            return NW_INVALID_SHAPE;
        }
    }
    if (minmn == 0) {
        if (stats) {
            stats->rank = 0;
        }
        return NW_OK;
    }
    have_v = (v != NULL);
    if (have_v) {
        if (ws) {
            mark = nw_workspace_mark(ws);
        }
        st = NW_PASTE2(nw_alloc_n_, NW_SFX)(ws, n * n, sizeof(NW_SCALAR), (void **)&vbuf);
        if (st != NW_OK) {
            return st;
        }
        vm.data = vbuf;
        vm.rows = n;
        vm.cols = n;
        vm.rs = (ptrdiff_t)n;
        vm.cs = 1;
        for (p = 0; p < n; ++p) {
            for (q = 0; q < n; ++q) {
                NW_MGET(vm, p, q) = (p == q) ? NW_ONE : NW_ZERO;
            }
        }
    } else {
        vm.data = NULL;
        vm.rows = 0;
        vm.cols = 0;
        vm.rs = 0;
        vm.cs = 0;
    }
    for (sweep = 0; sweep < max_sweeps; ++sweep) {
        int rotated = 0;
        for (p = 0; p < n; ++p) {
            for (q = p + 1u; q < n; ++q) {
                NW_CVEC cp = NW_PASTE2(nw_col_cvec_, NW_SFX)(a, p, 0, m);
                NW_CVEC cq = NW_PASTE2(nw_col_cvec_, NW_SFX)(a, q, 0, m);
                NW_SCALAR cdot;
                NW_REAL aa;
                NW_REAL bb;
                NW_REAL cc;
                NW_REAL zeta;
                NW_REAL t;
                NW_REAL cs;
                NW_REAL sn;
                NW_REAL mag;
                st = NW_PASTE2(nw_dotc_, NW_SFX)(cp, cq, &cdot);
                if (st != NW_OK) {
                    goto svd_fail;
                }
                st = NW_PASTE2(nw_nrm2_, NW_SFX)(cp, &aa);
                if (st != NW_OK) {
                    goto svd_fail;
                }
                st = NW_PASTE2(nw_nrm2_, NW_SFX)(cq, &bb);
                if (st != NW_OK) {
                    goto svd_fail;
                }
                aa = aa * aa;
                bb = bb * bb;
                mag = NW_ABS(cdot);
                if (mag <= ((NW_REAL)n) * (NW_REAL)NW_EPS * NW_SQRT_REAL(aa * bb + (NW_REAL)1)) {
                    continue;
                }
#if NW_IS_COMPLEX
                if (mag > (NW_REAL)0) {
                    NW_SCALAR phase = NW_DIV(NW_CONJ(cdot), NW_FROM_REAL(mag));
                    NW_VEC cq_mut = NW_PASTE2(nw_col_vec_, NW_SFX)(a, q, 0, m);
                    st = NW_PASTE2(nw_scal_, NW_SFX)(phase, cq_mut);
                    if (st != NW_OK) {
                        goto svd_fail;
                    }
                    if (have_v) {
                        NW_VEC vq = NW_PASTE2(nw_col_vec_, NW_SFX)(vm, q, 0, n);
                        st = NW_PASTE2(nw_scal_, NW_SFX)(phase, vq);
                        if (st != NW_OK) {
                            goto svd_fail;
                        }
                    }
                    cdot = NW_FROM_REAL(mag);
                }
#endif
                cc = NW_REAL_OF(cdot);
                if (cc == (NW_REAL)0) {
                    continue;
                }
                zeta = (bb - aa) / ((NW_REAL)2 * cc);
                t = NW_SIGN_REAL(zeta) / (NW_ABS_REAL(zeta) + NW_SQRT_REAL((NW_REAL)1 + zeta * zeta));
                cs = (NW_REAL)1 / NW_SQRT_REAL((NW_REAL)1 + t * t);
                sn = cs * t;
                for (i = 0; i < m; ++i) {
                    NW_SCALAR ap = NW_MGET(a, i, p);
                    NW_SCALAR aq = NW_MGET(a, i, q);
                    NW_MGET(a, i, p) = NW_ADD(NW_MUL(NW_FROM_REAL(cs), ap), NW_MUL(NW_FROM_REAL(sn), aq));
                    NW_MGET(a, i, q) = NW_SUB(NW_MUL(NW_FROM_REAL(cs), aq), NW_MUL(NW_FROM_REAL(sn), ap));
                }
                if (have_v) {
                    for (i = 0; i < n; ++i) {
                        NW_SCALAR ap = NW_MGET(vm, i, p);
                        NW_SCALAR aq = NW_MGET(vm, i, q);
                        NW_MGET(vm, i, p) = NW_ADD(NW_MUL(NW_FROM_REAL(cs), ap), NW_MUL(NW_FROM_REAL(sn), aq));
                        NW_MGET(vm, i, q) = NW_SUB(NW_MUL(NW_FROM_REAL(cs), aq), NW_MUL(NW_FROM_REAL(sn), ap));
                    }
                }
                rotated = 1;
            }
        }
        if (stats) {
            stats->n_iter = sweep + 1u;
        }
        if (!rotated) {
            break;
        }
        if (sweep + 1u == max_sweeps) {
            st = NW_NO_CONVERGENCE;
            goto svd_fail;
        }
    }
    for (p = 0; p < minmn; ++p) {
        size_t best = p;
        NW_REAL bestn = (NW_REAL)-1;
        NW_REAL nrm;
        for (q = p; q < n; ++q) {
            st = NW_PASTE2(nw_nrm2_, NW_SFX)(NW_PASTE2(nw_col_cvec_, NW_SFX)(a, q, 0, m), &nrm);
            if (st != NW_OK) {
                goto svd_fail;
            }
            if (nrm > bestn) {
                bestn = nrm;
                best = q;
            }
        }
        if (best != p) {
            NW_PASTE2(nw_swap_cols_, NW_SFX)(a, p, best);
            if (have_v) {
                NW_PASTE2(nw_swap_cols_, NW_SFX)(vm, p, best);
            }
        }
        NW_VGET(s, p) = NW_FROM_REAL(bestn);
        if (u) {
            NW_REAL inv = (bestn > (NW_REAL)0) ? ((NW_REAL)1 / bestn) : (NW_REAL)0;
            for (i = 0; i < m; ++i) {
                NW_MGET(*u, i, p) = NW_MUL(NW_FROM_REAL(inv), NW_MGET(a, i, p));
            }
        }
        if (have_v) {
            for (i = 0; i < n; ++i) {
                NW_MGET(*v, i, p) = NW_MGET(vm, i, p);
            }
        }
    }
    if (stats) {
        NW_REAL s0 = NW_REAL_OF(NW_VGET(s, 0));
        stats->rank = minmn;
        for (p = 0; p < minmn; ++p) {
            NW_REAL nrm = NW_REAL_OF(NW_VGET(s, p));
            if (nrm <= ((NW_REAL)(m > n ? m : n)) * (NW_REAL)NW_EPS * s0) {
                stats->rank = p;
                break;
            }
        }
    }
    if (have_v && ws) {
        (void)nw_workspace_rewind(ws, mark);
    }
    return NW_OK;
svd_fail:
    if (have_v && ws) {
        (void)nw_workspace_rewind(ws, mark);
    }
    return st;
}

#undef NW_SIGN_REAL
#undef NW_VGET
#undef NW_MGET
#undef NW_VEC
#undef NW_CVEC
#undef NW_MAT
#undef NW_CMAT
#undef NW_SCALAR
#undef NW_REAL
#undef NW_SFX
#undef NW_IS_COMPLEX
#undef NW_ADD
#undef NW_SUB
#undef NW_MUL
#undef NW_DIV
#undef NW_CONJ
#undef NW_NEG
#undef NW_ZERO
#undef NW_ONE
#undef NW_IS_ZERO
#undef NW_IS_FINITE
#undef NW_ABS_REAL
#undef NW_ABS
#undef NW_SQRT_REAL
#undef NW_HYPOT
#undef NW_FROM_REAL
#undef NW_REAL_OF
#undef NW_EPS
#undef NW_NREALS
#ifdef NW_LAPACKE_POTRF
#  undef NW_LAPACKE_POTRF
#endif
#ifdef NW_LAPACKE_POTRS
#  undef NW_LAPACKE_POTRS
#endif
#ifdef NW_LAPACK_CAST
#  undef NW_LAPACK_CAST
#endif
#ifdef NW_LAPACK_CCAST
#  undef NW_LAPACK_CCAST
#endif
#ifdef NW_LAPACK_CTYPE
#  undef NW_LAPACK_CTYPE
#endif
