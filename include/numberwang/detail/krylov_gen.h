/*
 * Included repeatedly from krylov.h.
 * Requires NW_SCALAR, NW_REAL, NW_SFX, NW_ZERO, NW_ONE, NW_HYPOT.
 */

#ifndef NW_SCALAR
#  error "NW_SCALAR must be defined before including krylov_gen.h"
#endif
#ifndef NW_SFX
#  error "NW_SFX must be defined before including krylov_gen.h"
#endif

#define NW_MAT  NW_PASTE2(nw_mat_, NW_SFX)
#define NW_CMAT NW_PASTE2(nw_cmat_, NW_SFX)
#define NW_VEC  NW_PASTE2(nw_vec_, NW_SFX)
#define NW_CVEC NW_PASTE2(nw_cvec_, NW_SFX)

typedef nw_status (*NW_PASTE2(nw_matvec_, NW_SFX))(const NW_REAL *x, NW_REAL *y, size_t n, void *ud);

typedef struct {
    NW_CMAT a;
} NW_PASTE2(nw_krylov_dense_, NW_SFX);

NW_INLINE nw_status NW_PASTE2(nw_krylov_dense_matvec_, NW_SFX)(const NW_REAL *x, NW_REAL *y,
                                                              size_t n, void *ud) {
    const NW_PASTE2(nw_krylov_dense_, NW_SFX) *d = (const NW_PASTE2(nw_krylov_dense_, NW_SFX) *)ud;
    NW_CVEC xv;
    NW_VEC yv;
    nw_status st;
    if (!d || (n > 0 && (!x || !y))) {
        return NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(NW_CVEC, _from_span)(&xv, x, n);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(NW_VEC, _from_span)(&yv, y, n);
    if (st != NW_OK) {
        return st;
    }
    return NW_PASTE2(nw_gemv_, NW_SFX)(NW_NO_TRANS, NW_ONE, d->a, xv, NW_ZERO, yv);
}

NW_INLINE nw_status NW_PASTE2(nw_krylov_nrm_, NW_SFX)(const NW_REAL *x, size_t n, NW_REAL *out) {
    NW_CVEC v;
    nw_status st = NW_PASTE2(NW_CVEC, _from_span)(&v, x, n);
    if (st != NW_OK) {
        return st;
    }
    return NW_PASTE2(nw_nrm2_, NW_SFX)(v, out);
}

NW_INLINE void NW_PASTE2(nw_krylov_copy_, NW_SFX)(NW_REAL *dst, const NW_REAL *src, size_t n) {
    size_t i;
    for (i = 0; i < n; ++i) {
        dst[i] = src[i];
    }
}

NW_INLINE void NW_PASTE2(nw_krylov_axpy_, NW_SFX)(NW_REAL a, const NW_REAL *x, NW_REAL *y, size_t n) {
    size_t i;
    for (i = 0; i < n; ++i) {
        y[i] += a * x[i];
    }
}

NW_INLINE NW_REAL NW_PASTE2(nw_krylov_dot_, NW_SFX)(const NW_REAL *x, const NW_REAL *y, size_t n) {
    size_t i;
    NW_REAL acc = NW_ZERO;
    for (i = 0; i < n; ++i) {
        acc += x[i] * y[i];
    }
    return acc;
}

NW_INLINE void NW_PASTE2(nw_krylov_givens_, NW_SFX)(NW_REAL a, NW_REAL b, NW_REAL *c, NW_REAL *s) {
    if (b == NW_ZERO) {
        *c = (NW_REAL)1;
        *s = NW_ZERO;
        return;
    }
    {
        NW_REAL r = NW_HYPOT(a, b);
        if (r == NW_ZERO) {
            *c = (NW_REAL)1;
            *s = NW_ZERO;
            return;
        }
        *c = a / r;
        *s = b / r;
    }
}

NW_INLINE nw_status NW_PASTE2(nw_cg_work_, NW_SFX)(size_t n, nw_workspace_need *need) {
    size_t bytes, three_n;
    nw_status st;
    if (!need) {
        return NW_INVALID_ARGUMENT;
    }
    need->bytes = 0;
    need->align = sizeof(NW_REAL);
    if (n == 0) {
        return NW_OK;
    }
    st = nw_mul_size(n, 3u, &three_n);
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(three_n, sizeof(NW_REAL), &bytes);
    if (st != NW_OK) {
        return st;
    }
    return nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_REAL));
}

NW_INLINE nw_status NW_PASTE2(nw_gmres_work_, NW_SFX)(size_t n, size_t m, nw_workspace_need *need) {
    size_t bytes, count, dim, i;
    nw_status st;
    if (!need) {
        return NW_INVALID_ARGUMENT;
    }
    need->bytes = 0;
    need->align = sizeof(NW_REAL);
    if (n == 0 || m == 0) {
        return NW_OK;
    }
    /* V n*(m+1), w n, H (m+1)*m, cs m, sn m, g m+1, y m */
    st = nw_add_size(m, 1u, &dim);
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(n, dim, &count);
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(count, sizeof(NW_REAL), &bytes);
    if (st != NW_OK) {
        return st;
    }
    st = nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_REAL));
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(n, sizeof(NW_REAL), &bytes);
    if (st != NW_OK) {
        return st;
    }
    st = nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_REAL));
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(dim, m, &count);
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(count, sizeof(NW_REAL), &bytes);
    if (st != NW_OK) {
        return st;
    }
    st = nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_REAL));
    if (st != NW_OK) {
        return st;
    }
    for (i = 0; i < 2u; ++i) {
        st = nw_mul_size(m, sizeof(NW_REAL), &bytes);
        if (st != NW_OK) {
            return st;
        }
        st = nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_REAL));
        if (st != NW_OK) {
            return st;
        }
    }
    st = nw_mul_size(dim, sizeof(NW_REAL), &bytes);
    if (st != NW_OK) {
        return st;
    }
    st = nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_REAL));
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(m, sizeof(NW_REAL), &bytes);
    if (st != NW_OK) {
        return st;
    }
    return nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_REAL));
}

NW_INLINE nw_status NW_PASTE2(nw_expmv_buf_work_, NW_SFX)(size_t n, size_t m, nw_workspace_need *need) {
    size_t bytes, dim, n2;
    nw_status st;
    if (!need) {
        return NW_INVALID_ARGUMENT;
    }
    need->bytes = 0;
    need->align = sizeof(NW_REAL);
    if (n == 0 || m == 0) {
        return NW_OK;
    }
    st = nw_add_size(m, 1u, &dim);
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(n, dim, &bytes);
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(bytes, sizeof(NW_REAL), &bytes);
    if (st != NW_OK) {
        return st;
    }
    st = nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_REAL));
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(n, sizeof(NW_REAL), &bytes);
    if (st != NW_OK) {
        return st;
    }
    st = nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_REAL));
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(m, m, &n2);
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(n2, sizeof(NW_REAL), &bytes);
    if (st != NW_OK) {
        return st;
    }
    st = nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_REAL));
    if (st != NW_OK) {
        return st;
    }
    return nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_REAL));
}

NW_INLINE nw_status NW_PASTE2(nw_expmv_work_, NW_SFX)(size_t n, size_t m, nw_workspace_need *need) {
    nw_workspace_need ex;
    nw_status st;
    st = NW_PASTE2(nw_expmv_buf_work_, NW_SFX)(n, m, need);
    if (st != NW_OK) {
        return st;
    }
    if (m == 0) {
        return NW_OK;
    }
    st = NW_PASTE2(nw_expm_work_, NW_SFX)(m, &ex);
    if (st != NW_OK) {
        return st;
    }
    return nw_workspace_reserve(&need->bytes, &need->align, ex.bytes, ex.align);
}

NW_INLINE nw_status NW_PASTE2(nw_cg_, NW_SFX)(NW_PASTE2(nw_matvec_, NW_SFX) matvec,
                                             const NW_REAL *b, NW_REAL *x, size_t n,
                                             NW_REAL rtol, size_t max_iter, void *ud,
                                             nw_workspace *ws, nw_krylov_stats *stats) {
    nw_workspace_need need;
    nw_status st;
    size_t mark = 0, i, iter;
    void *p = NULL;
    NW_REAL *r, *pv, *ap;
    NW_REAL nrmb, nrmr, rho, tol;

    nw_krylov_stats_clear(stats);
    if (n == 0) {
        return NW_OK;
    }
    if (!matvec || !b || !x || rtol < NW_ZERO) {
        return NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(nw_cg_work_, NW_SFX)(n, &need);
    if (st != NW_OK) {
        return st;
    }
    if (need.bytes > 0) {
        if (!ws) {
            return NW_INSUFFICIENT_WORKSPACE;
        }
        mark = nw_workspace_mark(ws);
        st = nw_workspace_alloc(ws, need.bytes, need.align, &p);
        if (st != NW_OK) {
            return st;
        }
    }
    r = (NW_REAL *)p;
    pv = r + n;
    ap = pv + n;

    st = matvec(x, r, n, ud);
    if (st == NW_OK) {
        if (stats) {
            stats->n_matvec = 1;
        }
        for (i = 0; i < n; ++i) {
            r[i] = b[i] - r[i];
        }
        st = NW_PASTE2(nw_krylov_nrm_, NW_SFX)(b, n, &nrmb);
        if (st == NW_OK) {
            st = NW_PASTE2(nw_krylov_nrm_, NW_SFX)(r, n, &nrmr);
        }
    }
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    if (!isfinite(nrmb) || !isfinite(nrmr)) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return NW_NONFINITE;
    }
    tol = rtol * nrmb;
    if (stats) {
        stats->residual = (double)nrmr;
    }
    if (nrmr <= tol) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return NW_OK;
    }
    NW_PASTE2(nw_krylov_copy_, NW_SFX)(pv, r, n);
    rho = nrmr * nrmr;

    for (iter = 0; iter < max_iter; ++iter) {
        NW_REAL pap, alpha, rho_new, beta;
        st = matvec(pv, ap, n, ud);
        if (st != NW_OK) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return st;
        }
        if (stats) {
            stats->n_matvec += 1;
        }
        pap = NW_PASTE2(nw_krylov_dot_, NW_SFX)(pv, ap, n);
        if (!isfinite(pap)) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return NW_NONFINITE;
        }
        if (pap <= NW_ZERO) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return NW_NOT_POSITIVE_DEFINITE;
        }
        alpha = rho / pap;
        NW_PASTE2(nw_krylov_axpy_, NW_SFX)(alpha, pv, x, n);
        NW_PASTE2(nw_krylov_axpy_, NW_SFX)(-alpha, ap, r, n);
        st = NW_PASTE2(nw_krylov_nrm_, NW_SFX)(r, n, &nrmr);
        if (st != NW_OK) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return st;
        }
        if (!isfinite(nrmr)) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return NW_NONFINITE;
        }
        if (stats) {
            stats->n_iter = iter + 1u;
            stats->residual = (double)nrmr;
        }
        if (nrmr <= tol) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return NW_OK;
        }
        rho_new = nrmr * nrmr;
        beta = rho_new / rho;
        for (i = 0; i < n; ++i) {
            pv[i] = r[i] + beta * pv[i];
        }
        rho = rho_new;
    }
    if (ws) {
        (void)nw_workspace_rewind(ws, mark);
    }
    return NW_NO_CONVERGENCE;
}

NW_INLINE nw_status NW_PASTE2(nw_gmres_, NW_SFX)(NW_PASTE2(nw_matvec_, NW_SFX) matvec,
                                                const NW_REAL *b, NW_REAL *x, size_t n,
                                                size_t restart, NW_REAL rtol, size_t max_iter,
                                                void *ud, nw_workspace *ws, nw_krylov_stats *stats) {
    nw_workspace_need need;
    nw_status st;
    size_t mark = 0, i, ld;
    void *p = NULL;
    NW_REAL *V, *w, *H, *cs, *sn, *g, *y;
    NW_REAL nrmb, nrmr, tol;
    size_t n_iter = 0, n_matvec = 0;

    nw_krylov_stats_clear(stats);
    if (n == 0) {
        return NW_OK;
    }
    if (!matvec || !b || !x || rtol < NW_ZERO || restart == 0) {
        return NW_INVALID_ARGUMENT;
    }
    if (restart > n) {
        restart = n;
    }
    ld = restart + 1u;
    st = NW_PASTE2(nw_gmres_work_, NW_SFX)(n, restart, &need);
    if (st != NW_OK) {
        return st;
    }
    if (need.bytes > 0) {
        if (!ws) {
            return NW_INSUFFICIENT_WORKSPACE;
        }
        mark = nw_workspace_mark(ws);
        st = nw_workspace_alloc(ws, need.bytes, need.align, &p);
        if (st != NW_OK) {
            return st;
        }
    }
    V = (NW_REAL *)p;
    w = V + n * ld;
    H = w + n;
    cs = H + ld * restart;
    sn = cs + restart;
    g = sn + restart;
    y = g + ld;

    st = NW_PASTE2(nw_krylov_nrm_, NW_SFX)(b, n, &nrmb);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    if (!isfinite(nrmb)) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return NW_NONFINITE;
    }
    tol = rtol * nrmb;

    st = matvec(x, w, n, ud);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    n_matvec = 1;
    if (stats) {
        stats->n_matvec = n_matvec;
    }
    for (i = 0; i < n; ++i) {
        w[i] = b[i] - w[i];
    }
    st = NW_PASTE2(nw_krylov_nrm_, NW_SFX)(w, n, &nrmr);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    if (!isfinite(nrmr)) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return NW_NONFINITE;
    }
    if (stats) {
        stats->residual = (double)nrmr;
    }
    if (nrmr <= tol) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return NW_OK;
    }

    while (n_iter < max_iter) {
        size_t remaining = max_iter - n_iter;
        size_t inner = restart < remaining ? restart : remaining;
        size_t j, kdim = 0;
        int done = 0;
        if (inner == 0) {
            break;
        }
        {
            NW_REAL inv = ((NW_REAL)1) / nrmr;
            for (i = 0; i < n; ++i) {
                V[i] = w[i] * inv;
            }
        }
        for (i = 0; i < ld; ++i) {
            g[i] = NW_ZERO;
        }
        g[0] = nrmr;
        for (j = 0; j < inner; ++j) {
            size_t ii, jj;
            NW_REAL hjp1, cj, sj, tmp;
            st = matvec(V + j * n, w, n, ud);
            if (st != NW_OK) {
                if (ws) {
                    (void)nw_workspace_rewind(ws, mark);
                }
                return st;
            }
            n_matvec += 1;
            n_iter += 1;
            if (stats) {
                stats->n_matvec = n_matvec;
                stats->n_iter = n_iter;
            }
            for (ii = 0; ii <= j; ++ii) {
                NW_REAL hij = NW_PASTE2(nw_krylov_dot_, NW_SFX)(V + ii * n, w, n);
                H[ii + j * ld] = hij;
                NW_PASTE2(nw_krylov_axpy_, NW_SFX)(-hij, V + ii * n, w, n);
            }
            st = NW_PASTE2(nw_krylov_nrm_, NW_SFX)(w, n, &hjp1);
            if (st != NW_OK) {
                if (ws) {
                    (void)nw_workspace_rewind(ws, mark);
                }
                return st;
            }
            if (!isfinite(hjp1)) {
                if (ws) {
                    (void)nw_workspace_rewind(ws, mark);
                }
                return NW_NONFINITE;
            }
            H[(j + 1u) + j * ld] = hjp1;
            for (ii = 0; ii < j; ++ii) {
                tmp = cs[ii] * H[ii + j * ld] + sn[ii] * H[(ii + 1u) + j * ld];
                H[(ii + 1u) + j * ld] = -sn[ii] * H[ii + j * ld] + cs[ii] * H[(ii + 1u) + j * ld];
                H[ii + j * ld] = tmp;
            }
            NW_PASTE2(nw_krylov_givens_, NW_SFX)(H[j + j * ld], H[(j + 1u) + j * ld], &cj, &sj);
            cs[j] = cj;
            sn[j] = sj;
            tmp = cj * H[j + j * ld] + sj * H[(j + 1u) + j * ld];
            H[(j + 1u) + j * ld] = -sj * H[j + j * ld] + cj * H[(j + 1u) + j * ld];
            H[j + j * ld] = tmp;
            tmp = cj * g[j] + sj * g[j + 1u];
            g[j + 1u] = -sj * g[j] + cj * g[j + 1u];
            g[j] = tmp;
            nrmr = (g[j + 1u] < NW_ZERO) ? -g[j + 1u] : g[j + 1u];
            if (stats) {
                stats->residual = (double)nrmr;
            }
            kdim = j + 1u;
            if (nrmr <= tol) {
                done = 1;
                break;
            }
            if (hjp1 == NW_ZERO) {
                if (ws) {
                    (void)nw_workspace_rewind(ws, mark);
                }
                return NW_NUMERICAL_BREAKDOWN;
            }
            {
                NW_REAL inv = ((NW_REAL)1) / hjp1;
                for (jj = 0; jj < n; ++jj) {
                    V[(j + 1u) * n + jj] = w[jj] * inv;
                }
            }
        }
        if (kdim == 0) {
            break;
        }
        for (i = kdim; i-- > 0;) {
            NW_REAL s = g[i];
            size_t col;
            for (col = i + 1u; col < kdim; ++col) {
                s -= H[i + col * ld] * y[col];
            }
            if (H[i + i * ld] == NW_ZERO) {
                if (ws) {
                    (void)nw_workspace_rewind(ws, mark);
                }
                return NW_NUMERICAL_BREAKDOWN;
            }
            y[i] = s / H[i + i * ld];
        }
        for (i = 0; i < kdim; ++i) {
            NW_PASTE2(nw_krylov_axpy_, NW_SFX)(y[i], V + i * n, x, n);
        }
        if (done) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return NW_OK;
        }
        st = matvec(x, w, n, ud);
        if (st != NW_OK) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return st;
        }
        n_matvec += 1;
        if (stats) {
            stats->n_matvec = n_matvec;
        }
        for (i = 0; i < n; ++i) {
            w[i] = b[i] - w[i];
        }
        st = NW_PASTE2(nw_krylov_nrm_, NW_SFX)(w, n, &nrmr);
        if (st != NW_OK) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return st;
        }
        if (!isfinite(nrmr)) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return NW_NONFINITE;
        }
        if (stats) {
            stats->residual = (double)nrmr;
        }
        if (nrmr <= tol) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return NW_OK;
        }
    }
    if (ws) {
        (void)nw_workspace_rewind(ws, mark);
    }
    return NW_NO_CONVERGENCE;
}

NW_INLINE nw_status NW_PASTE2(nw_expmv_, NW_SFX)(NW_PASTE2(nw_matvec_, NW_SFX) matvec,
                                                NW_REAL t, const NW_REAL *v, NW_REAL *y, size_t n,
                                                size_t m, void *ud, nw_workspace *ws) {
    nw_workspace_need buf_need;
    nw_status st;
    size_t mark = 0, i, j, k, n2;
    void *p = NULL;
    NW_REAL *V, *w, *H, *F;
    NW_REAL beta, hjp1;
    NW_MAT Hm, Fm;
    size_t m_eff = 0;

    if (n == 0) {
        return NW_OK;
    }
    if (!matvec || !v || !y || m == 0) {
        return NW_INVALID_ARGUMENT;
    }
    if (!isfinite(t)) {
        return NW_NONFINITE;
    }
    if (m > n) {
        m = n;
    }
    st = NW_PASTE2(nw_expmv_buf_work_, NW_SFX)(n, m, &buf_need);
    if (st != NW_OK) {
        return st;
    }
    if (buf_need.bytes > 0) {
        if (!ws) {
            return NW_INSUFFICIENT_WORKSPACE;
        }
        mark = nw_workspace_mark(ws);
        st = nw_workspace_alloc(ws, buf_need.bytes, buf_need.align, &p);
        if (st != NW_OK) {
            return st;
        }
    }
    st = nw_mul_size(m, m, &n2);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    V = (NW_REAL *)p;
    w = V + n * (m + 1u);
    H = w + n;
    F = H + n2;
    for (i = 0; i < n2; ++i) {
        H[i] = NW_ZERO;
        F[i] = NW_ZERO;
    }

    st = NW_PASTE2(nw_krylov_nrm_, NW_SFX)(v, n, &beta);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    if (!isfinite(beta)) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return NW_NONFINITE;
    }
    if (t == NW_ZERO) {
        NW_PASTE2(nw_krylov_copy_, NW_SFX)(y, v, n);
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return NW_OK;
    }
    if (beta == NW_ZERO) {
        for (i = 0; i < n; ++i) {
            y[i] = NW_ZERO;
        }
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return NW_OK;
    }
    {
        NW_REAL inv = ((NW_REAL)1) / beta;
        for (i = 0; i < n; ++i) {
            V[i] = v[i] * inv;
        }
    }
    m_eff = 0;
    for (j = 0; j < m; ++j) {
        size_t ii;
        st = matvec(V + j * n, w, n, ud);
        if (st != NW_OK) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return st;
        }
        for (ii = 0; ii <= j; ++ii) {
            NW_REAL hij = NW_PASTE2(nw_krylov_dot_, NW_SFX)(V + ii * n, w, n);
            H[ii + j * m] = hij;
            NW_PASTE2(nw_krylov_axpy_, NW_SFX)(-hij, V + ii * n, w, n);
        }
        st = NW_PASTE2(nw_krylov_nrm_, NW_SFX)(w, n, &hjp1);
        if (st != NW_OK) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return st;
        }
        if (!isfinite(hjp1)) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return NW_NONFINITE;
        }
        m_eff = j + 1u;
        if (hjp1 == NW_ZERO || j + 1u == m) {
            if (j + 1u < m) {
                H[(j + 1u) + j * m] = hjp1;
            }
            if (hjp1 == NW_ZERO) {
                break;
            }
        } else {
            H[(j + 1u) + j * m] = hjp1;
        }
        if (j + 1u < m && hjp1 != NW_ZERO) {
            NW_REAL inv = ((NW_REAL)1) / hjp1;
            for (i = 0; i < n; ++i) {
                V[(j + 1u) * n + i] = w[i] * inv;
            }
        }
    }
    if (m_eff == 0) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return NW_NUMERICAL_BREAKDOWN;
    }
    for (i = 0; i < m_eff; ++i) {
        for (k = 0; k < m_eff; ++k) {
            H[i + k * m] *= t;
        }
    }
    st = NW_PASTE2(NW_MAT, _make)(&Hm, H, n2, 0, m_eff, m_eff, (ptrdiff_t)1, (ptrdiff_t)m);
    if (st == NW_OK) {
        st = NW_PASTE2(NW_MAT, _make)(&Fm, F, n2, 0, m_eff, m_eff, (ptrdiff_t)1, (ptrdiff_t)m);
    }
    if (st == NW_OK) {
        st = NW_PASTE2(nw_expm_, NW_SFX)(
            NW_PASTE2(nw_mat_, NW_PASTE2(NW_SFX, _as_const))(Hm), Fm, ws);
    }
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    for (i = 0; i < n; ++i) {
        NW_REAL acc = NW_ZERO;
        for (k = 0; k < m_eff; ++k) {
            acc += V[k * n + i] * F[k];
        }
        y[i] = beta * acc;
    }
    if (ws) {
        (void)nw_workspace_rewind(ws, mark);
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_cg_mat_, NW_SFX)(NW_CMAT a, const NW_REAL *b, NW_REAL *x, size_t n,
                                                 NW_REAL rtol, size_t max_iter, nw_workspace *ws,
                                                 nw_krylov_stats *stats) {
    NW_PASTE2(nw_krylov_dense_, NW_SFX) ud;
    nw_status st = NW_PASTE2(nw_cmat_check_, NW_SFX)(a);
    if (st != NW_OK) {
        return st;
    }
    if (a.rows != a.cols || a.rows != n) {
        return NW_INVALID_SHAPE;
    }
    ud.a = a;
    return NW_PASTE2(nw_cg_, NW_SFX)(NW_PASTE2(nw_krylov_dense_matvec_, NW_SFX),
                                    b, x, n, rtol, max_iter, &ud, ws, stats);
}

NW_INLINE nw_status NW_PASTE2(nw_gmres_mat_, NW_SFX)(NW_CMAT a, const NW_REAL *b, NW_REAL *x, size_t n,
                                                    size_t restart, NW_REAL rtol, size_t max_iter,
                                                    nw_workspace *ws, nw_krylov_stats *stats) {
    NW_PASTE2(nw_krylov_dense_, NW_SFX) ud;
    nw_status st = NW_PASTE2(nw_cmat_check_, NW_SFX)(a);
    if (st != NW_OK) {
        return st;
    }
    if (a.rows != a.cols || a.rows != n) {
        return NW_INVALID_SHAPE;
    }
    ud.a = a;
    return NW_PASTE2(nw_gmres_, NW_SFX)(NW_PASTE2(nw_krylov_dense_matvec_, NW_SFX),
                                       b, x, n, restart, rtol, max_iter, &ud, ws, stats);
}

NW_INLINE nw_status NW_PASTE2(nw_expmv_mat_, NW_SFX)(NW_CMAT a, NW_REAL t, const NW_REAL *v, NW_REAL *y,
                                                    size_t n, size_t m, nw_workspace *ws) {
    NW_PASTE2(nw_krylov_dense_, NW_SFX) ud;
    nw_status st = NW_PASTE2(nw_cmat_check_, NW_SFX)(a);
    if (st != NW_OK) {
        return st;
    }
    if (a.rows != a.cols || a.rows != n) {
        return NW_INVALID_SHAPE;
    }
    ud.a = a;
    return NW_PASTE2(nw_expmv_, NW_SFX)(NW_PASTE2(nw_krylov_dense_matvec_, NW_SFX),
                                       t, v, y, n, m, &ud, ws);
}

#undef NW_MAT
#undef NW_CMAT
#undef NW_VEC
#undef NW_CVEC
#undef NW_SCALAR
#undef NW_REAL
#undef NW_SFX
#undef NW_ZERO
#undef NW_ONE
#undef NW_HYPOT
