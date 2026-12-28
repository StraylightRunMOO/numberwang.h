/*
 * Included repeatedly from optim.h.
 * Requires NW_REAL, NW_SFX, NW_ZERO, NW_ONE.
 */

#ifndef NW_REAL
#  error "NW_REAL must be defined before including optim_gen.h"
#endif
#ifndef NW_SFX
#  error "NW_SFX must be defined before including optim_gen.h"
#endif

#define NW_MAT  NW_PASTE2(nw_mat_, NW_SFX)
#define NW_CMAT NW_PASTE2(nw_cmat_, NW_SFX)
#define NW_VEC  NW_PASTE2(nw_vec_, NW_SFX)
#define NW_CVEC NW_PASTE2(nw_cvec_, NW_SFX)

typedef nw_status (*NW_PASTE2(nw_optim_fg_, NW_SFX))(const NW_REAL *theta, size_t n,
                                                    NW_REAL *f, NW_REAL *g, void *ud);
typedef nw_status (*NW_PASTE2(nw_optim_residual_, NW_SFX))(const NW_REAL *theta, size_t n,
                                                          NW_REAL *r, size_t m, void *ud);
typedef nw_status (*NW_PASTE2(nw_optim_jacobian_, NW_SFX))(const NW_REAL *theta, size_t n,
                                                          NW_REAL *J, size_t m, void *ud);

typedef struct {
    NW_REAL lr;
    NW_REAL tol;
    size_t max_iter;
} NW_PASTE2(nw_optim_gd_cfg_, NW_SFX);

typedef struct {
    NW_REAL lr;
    NW_REAL tol;
    NW_REAL c1;
    size_t max_iter;
    size_t m;
    size_t max_ls;
} NW_PASTE2(nw_optim_lbfgs_cfg_, NW_SFX);

typedef struct {
    NW_REAL tol;
    NW_REAL lambda;
    NW_REAL lambda_up;
    NW_REAL lambda_down;
    size_t max_iter;
} NW_PASTE2(nw_optim_lm_cfg_, NW_SFX);

NW_INLINE void NW_PASTE2(nw_optim_copy_, NW_SFX)(NW_REAL *dst, const NW_REAL *src, size_t n) {
    size_t i;
    for (i = 0; i < n; ++i) {
        dst[i] = src[i];
    }
}

NW_INLINE int NW_PASTE2(nw_optim_all_finite_, NW_SFX)(const NW_REAL *x, size_t n) {
    size_t i;
    for (i = 0; i < n; ++i) {
        if (!isfinite(x[i])) {
            return 0;
        }
    }
    return 1;
}

NW_INLINE nw_status NW_PASTE2(nw_optim_nrm_, NW_SFX)(const NW_REAL *x, size_t n, NW_REAL *out) {
    NW_CVEC v;
    nw_status st = NW_PASTE2(NW_CVEC, _from_span)(&v, x, n);
    if (st != NW_OK) {
        return st;
    }
    return NW_PASTE2(nw_nrm2_, NW_SFX)(v, out);
}

NW_INLINE NW_REAL NW_PASTE2(nw_optim_dot_, NW_SFX)(const NW_REAL *x, const NW_REAL *y, size_t n) {
    size_t i;
    NW_REAL acc = NW_ZERO;
    for (i = 0; i < n; ++i) {
        acc += x[i] * y[i];
    }
    return acc;
}

NW_INLINE nw_status NW_PASTE2(nw_optim_reserve_, NW_SFX)(size_t count, nw_workspace_need *need) {
    size_t bytes;
    nw_status st = nw_mul_size(count, sizeof(NW_REAL), &bytes);
    if (st != NW_OK) {
        return st;
    }
    return nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_REAL));
}

NW_INLINE nw_status NW_PASTE2(nw_optim_gd_work_, NW_SFX)(size_t n, nw_workspace_need *need) {
    size_t two_n;
    nw_status st;
    if (!need) {
        return NW_INVALID_ARGUMENT;
    }
    need->bytes = 0;
    need->align = sizeof(NW_REAL);
    if (n == 0) {
        return NW_OK;
    }
    st = nw_mul_size(n, 2u, &two_n);
    if (st != NW_OK) {
        return st;
    }
    return NW_PASTE2(nw_optim_reserve_, NW_SFX)(two_n, need);
}

NW_INLINE nw_status NW_PASTE2(nw_optim_lbfgs_work_, NW_SFX)(size_t n, size_t m, nw_workspace_need *need) {
    size_t five_n, two_m, mn, two_mn;
    nw_status st;
    if (!need) {
        return NW_INVALID_ARGUMENT;
    }
    need->bytes = 0;
    need->align = sizeof(NW_REAL);
    if (n == 0) {
        return NW_OK;
    }
    st = nw_mul_size(n, 5u, &five_n);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_optim_reserve_, NW_SFX)(five_n, need);
    if (st != NW_OK) {
        return st;
    }
    if (m == 0) {
        return NW_OK;
    }
    st = nw_mul_size(m, n, &mn);
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(mn, 2u, &two_mn);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_optim_reserve_, NW_SFX)(two_mn, need);
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(m, 2u, &two_m);
    if (st != NW_OK) {
        return st;
    }
    return NW_PASTE2(nw_optim_reserve_, NW_SFX)(two_m, need);
}

NW_INLINE nw_status NW_PASTE2(nw_optim_lm_work_, NW_SFX)(size_t n, size_t m, nw_workspace_need *need) {
    size_t n2, mn, three_n, two_m;
    nw_status st;
    if (!need) {
        return NW_INVALID_ARGUMENT;
    }
    need->bytes = 0;
    need->align = sizeof(NW_REAL);
    if (n == 0 || m == 0) {
        return NW_OK;
    }
    st = nw_mul_size(m, 2u, &two_m);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_optim_reserve_, NW_SFX)(two_m, need);
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(m, n, &mn);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_optim_reserve_, NW_SFX)(mn, need);
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(n, n, &n2);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_optim_reserve_, NW_SFX)(n2, need);
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(n, 3u, &three_n);
    if (st != NW_OK) {
        return st;
    }
    return NW_PASTE2(nw_optim_reserve_, NW_SFX)(three_n, need);
}

NW_INLINE nw_status NW_PASTE2(nw_optim_gd_, NW_SFX)(NW_PASTE2(nw_optim_fg_, NW_SFX) fg,
                                                   NW_REAL *theta, size_t n,
                                                   const NW_PASTE2(nw_optim_gd_cfg_, NW_SFX) *cfg,
                                                   void *ud, nw_workspace *ws, nw_optim_stats *stats) {
    nw_workspace_need need;
    nw_status st;
    size_t mark = 0, i, iter;
    void *p = NULL;
    NW_REAL *g, *trial;
    NW_REAL f, nrm;

    nw_optim_stats_clear(stats);
    if (n == 0) {
        return NW_OK;
    }
    if (!fg || !theta || !cfg) {
        return NW_INVALID_ARGUMENT;
    }
    if (!(cfg->lr > NW_ZERO) || cfg->tol < NW_ZERO) {
        return NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(nw_optim_gd_work_, NW_SFX)(n, &need);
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
    g = (NW_REAL *)p;
    trial = g + n;
    st = fg(theta, n, &f, g, ud);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    if (stats) {
        stats->n_eval = 1;
        stats->loss = (double)f;
    }
    if (!isfinite(f) || !NW_PASTE2(nw_optim_all_finite_, NW_SFX)(g, n)) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return NW_NONFINITE;
    }
    st = NW_PASTE2(nw_optim_nrm_, NW_SFX)(g, n, &nrm);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    if (stats) {
        stats->grad_norm = (double)nrm;
    }
    if (nrm <= cfg->tol) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return NW_OK;
    }
    for (iter = 0; iter < cfg->max_iter; ++iter) {
        NW_REAL ftry;
        for (i = 0; i < n; ++i) {
            trial[i] = theta[i] - cfg->lr * g[i];
        }
        if (!NW_PASTE2(nw_optim_all_finite_, NW_SFX)(trial, n)) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return NW_NONFINITE;
        }
        st = fg(trial, n, &ftry, g, ud);
        if (st != NW_OK) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return st;
        }
        if (stats) {
            stats->n_eval += 1;
        }
        if (!isfinite(ftry) || !NW_PASTE2(nw_optim_all_finite_, NW_SFX)(g, n)) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return NW_NONFINITE;
        }
        NW_PASTE2(nw_optim_copy_, NW_SFX)(theta, trial, n);
        f = ftry;
        st = NW_PASTE2(nw_optim_nrm_, NW_SFX)(g, n, &nrm);
        if (st != NW_OK) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return st;
        }
        if (stats) {
            stats->n_iter = iter + 1u;
            stats->loss = (double)f;
            stats->grad_norm = (double)nrm;
        }
        if (nrm <= cfg->tol) {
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

NW_INLINE nw_status NW_PASTE2(nw_optim_lbfgs_, NW_SFX)(NW_PASTE2(nw_optim_fg_, NW_SFX) fg,
                                                      NW_REAL *theta, size_t n,
                                                      const NW_PASTE2(nw_optim_lbfgs_cfg_, NW_SFX) *cfg,
                                                      void *ud, nw_workspace *ws, nw_optim_stats *stats) {
    nw_workspace_need need;
    nw_status st;
    size_t mark = 0, i, iter, m;
    void *p = NULL;
    NW_REAL *g, *q, *r, *gnew, *trial, *s_store, *y_store, *rho, *alpha;
    NW_REAL f, nrm;

    nw_optim_stats_clear(stats);
    if (n == 0) {
        return NW_OK;
    }
    if (!fg || !theta || !cfg) {
        return NW_INVALID_ARGUMENT;
    }
    if (!(cfg->lr > NW_ZERO) || cfg->tol < NW_ZERO || cfg->max_ls == 0) {
        return NW_INVALID_ARGUMENT;
    }
    if (!(cfg->c1 > NW_ZERO) || !(cfg->c1 < NW_ONE)) {
        return NW_INVALID_ARGUMENT;
    }
    m = cfg->m;
    st = NW_PASTE2(nw_optim_lbfgs_work_, NW_SFX)(n, m, &need);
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
    g = (NW_REAL *)p;
    q = g + n;
    r = q + n;
    gnew = r + n;
    trial = gnew + n;
    s_store = trial + n;
    y_store = (m > 0) ? s_store + m * n : NULL;
    rho = (m > 0) ? y_store + m * n : NULL;
    alpha = (m > 0) ? rho + m : NULL;

    st = fg(theta, n, &f, g, ud);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    if (stats) {
        stats->n_eval = 1;
        stats->loss = (double)f;
    }
    if (!isfinite(f) || !NW_PASTE2(nw_optim_all_finite_, NW_SFX)(g, n)) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return NW_NONFINITE;
    }
    st = NW_PASTE2(nw_optim_nrm_, NW_SFX)(g, n, &nrm);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    if (stats) {
        stats->grad_norm = (double)nrm;
    }
    if (nrm <= cfg->tol) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return NW_OK;
    }

    for (iter = 0; iter < cfg->max_iter; ++iter) {
        size_t hist = (m == 0) ? 0 : (iter < m ? iter : m);
        size_t k, ls;
        NW_REAL gdot_r, step, f0;
        int accepted = 0;
        NW_PASTE2(nw_optim_copy_, NW_SFX)(q, g, n);
        if (hist > 0) {
            for (k = hist; k-- > 0;) {
                size_t idx = (iter - hist + k) % m;
                NW_REAL *sk = s_store + idx * n;
                NW_REAL *yk = y_store + idx * n;
                alpha[k] = rho[idx] * NW_PASTE2(nw_optim_dot_, NW_SFX)(sk, q, n);
                for (i = 0; i < n; ++i) {
                    q[i] -= alpha[k] * yk[i];
                }
            }
        }
        NW_PASTE2(nw_optim_copy_, NW_SFX)(r, q, n);
        if (hist > 0) {
            size_t last = (iter - 1u) % m;
            NW_REAL *sk = s_store + last * n;
            NW_REAL *yk = y_store + last * n;
            NW_REAL ys = NW_PASTE2(nw_optim_dot_, NW_SFX)(yk, sk, n);
            NW_REAL yy = NW_PASTE2(nw_optim_dot_, NW_SFX)(yk, yk, n);
            NW_REAL gamma = (ys > NW_ZERO && yy > NW_ZERO) ? (ys / yy) : NW_ONE;
            for (i = 0; i < n; ++i) {
                r[i] *= gamma;
            }
            for (k = 0; k < hist; ++k) {
                size_t idx = (iter - hist + k) % m;
                NW_REAL *sk2 = s_store + idx * n;
                NW_REAL *yk2 = y_store + idx * n;
                NW_REAL beta = rho[idx] * NW_PASTE2(nw_optim_dot_, NW_SFX)(yk2, r, n);
                for (i = 0; i < n; ++i) {
                    r[i] += sk2[i] * (alpha[k] - beta);
                }
            }
        }
        gdot_r = NW_PASTE2(nw_optim_dot_, NW_SFX)(g, r, n);
        if (!isfinite(gdot_r)) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return NW_NONFINITE;
        }
        if (gdot_r <= NW_ZERO) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return NW_NUMERICAL_BREAKDOWN;
        }
        step = cfg->lr;
        f0 = f;
        for (ls = 0; ls < cfg->max_ls; ++ls) {
            NW_REAL ftry;
            for (i = 0; i < n; ++i) {
                trial[i] = theta[i] - step * r[i];
            }
            if (!NW_PASTE2(nw_optim_all_finite_, NW_SFX)(trial, n)) {
                step *= (NW_REAL)0.5;
                continue;
            }
            st = fg(trial, n, &ftry, gnew, ud);
            if (st != NW_OK) {
                if (ws) {
                    (void)nw_workspace_rewind(ws, mark);
                }
                return st;
            }
            if (stats) {
                stats->n_eval += 1;
            }
            if (!isfinite(ftry) || !NW_PASTE2(nw_optim_all_finite_, NW_SFX)(gnew, n)) {
                if (ws) {
                    (void)nw_workspace_rewind(ws, mark);
                }
                return NW_NONFINITE;
            }
            if (ftry <= f0 - cfg->c1 * step * gdot_r) {
                if (m > 0) {
                    size_t idx = iter % m;
                    NW_REAL *sk = s_store + idx * n;
                    NW_REAL *yk = y_store + idx * n;
                    NW_REAL ys;
                    for (i = 0; i < n; ++i) {
                        sk[i] = trial[i] - theta[i];
                        yk[i] = gnew[i] - g[i];
                    }
                    ys = NW_PASTE2(nw_optim_dot_, NW_SFX)(sk, yk, n);
                    rho[idx] = (ys > NW_ZERO) ? (NW_ONE / ys) : NW_ZERO;
                }
                NW_PASTE2(nw_optim_copy_, NW_SFX)(theta, trial, n);
                NW_PASTE2(nw_optim_copy_, NW_SFX)(g, gnew, n);
                f = ftry;
                accepted = 1;
                break;
            }
            step *= (NW_REAL)0.5;
        }
        if (!accepted) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return NW_NO_CONVERGENCE;
        }
        st = NW_PASTE2(nw_optim_nrm_, NW_SFX)(g, n, &nrm);
        if (st != NW_OK) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return st;
        }
        if (stats) {
            stats->n_iter = iter + 1u;
            stats->loss = (double)f;
            stats->grad_norm = (double)nrm;
        }
        if (nrm <= cfg->tol) {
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

NW_INLINE nw_status NW_PASTE2(nw_optim_lm_, NW_SFX)(NW_PASTE2(nw_optim_residual_, NW_SFX) residual,
                                                   NW_PASTE2(nw_optim_jacobian_, NW_SFX) jacobian,
                                                   NW_REAL *theta, size_t n, size_t m,
                                                   const NW_PASTE2(nw_optim_lm_cfg_, NW_SFX) *cfg,
                                                   void *ud, nw_workspace *ws, nw_optim_stats *stats) {
    nw_workspace_need need;
    nw_status st;
    size_t mark = 0, i, j, k, iter, n2, mn;
    void *p = NULL;
    NW_REAL *rv, *rtry, *J, *A, *g, *delta, *trial;
    NW_REAL lambda, nrmg, nrmr;
    NW_MAT Am, dm;

    nw_optim_stats_clear(stats);
    if (n == 0 || m == 0) {
        return NW_OK;
    }
    if (!residual || !jacobian || !theta || !cfg) {
        return NW_INVALID_ARGUMENT;
    }
    if (cfg->tol < NW_ZERO || cfg->lambda < NW_ZERO) {
        return NW_INVALID_ARGUMENT;
    }
    if (!(cfg->lambda_up > NW_ONE) || !(cfg->lambda_down > NW_ONE)) {
        return NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(nw_optim_lm_work_, NW_SFX)(n, m, &need);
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
    st = nw_mul_size(n, n, &n2);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    st = nw_mul_size(m, n, &mn);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    rv = (NW_REAL *)p;
    rtry = rv + m;
    J = rtry + m;
    A = J + mn;
    g = A + n2;
    delta = g + n;
    trial = delta + n;
    lambda = cfg->lambda;

    st = residual(theta, n, rv, m, ud);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    if (stats) {
        stats->n_eval = 1;
    }
    if (!NW_PASTE2(nw_optim_all_finite_, NW_SFX)(rv, m)) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return NW_NONFINITE;
    }
    st = jacobian(theta, n, J, m, ud);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    if (!NW_PASTE2(nw_optim_all_finite_, NW_SFX)(J, mn)) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return NW_NONFINITE;
    }

    for (iter = 0; ; ++iter) {
        int accepted = 0;
        int factored = 0;
        size_t inner;
        for (i = 0; i < n; ++i) {
            NW_REAL acc = NW_ZERO;
            for (k = 0; k < m; ++k) {
                acc += J[k * n + i] * rv[k];
            }
            g[i] = acc;
        }
        st = NW_PASTE2(nw_optim_nrm_, NW_SFX)(g, n, &nrmg);
        if (st == NW_OK) {
            st = NW_PASTE2(nw_optim_nrm_, NW_SFX)(rv, m, &nrmr);
        }
        if (st != NW_OK) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return st;
        }
        if (!isfinite(nrmg) || !isfinite(nrmr)) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return NW_NONFINITE;
        }
        if (stats) {
            stats->n_iter = iter;
            stats->loss = 0.5 * (double)(nrmr * nrmr);
            stats->grad_norm = (double)nrmg;
        }
        if (nrmg <= cfg->tol || nrmr <= cfg->tol) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return NW_OK;
        }
        if (iter >= cfg->max_iter) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return NW_NO_CONVERGENCE;
        }
        for (inner = 0; inner < NW_OPTIM_LM_MAX_INNER; ++inner) {
            for (j = 0; j < n; ++j) {
                for (i = 0; i < n; ++i) {
                    NW_REAL acc = (i == j) ? lambda : NW_ZERO;
                    for (k = 0; k < m; ++k) {
                        acc += J[k * n + i] * J[k * n + j];
                    }
                    A[i + j * n] = acc;
                }
            }
            st = NW_PASTE2(NW_MAT, _from_colmajor)(&Am, A, n, n);
            if (st != NW_OK) {
                if (ws) {
                    (void)nw_workspace_rewind(ws, mark);
                }
                return st;
            }
            st = NW_PASTE2(nw_chol_factor_, NW_SFX)(NW_UPLO_LOWER,
                NW_PASTE2(nw_mat_, NW_PASTE2(NW_SFX, _as_const))(Am), Am);
            if (st == NW_NOT_POSITIVE_DEFINITE) {
                lambda = (lambda == NW_ZERO) ? (NW_REAL)1e-6 : lambda * cfg->lambda_up;
                if (!isfinite(lambda)) {
                    if (ws) {
                        (void)nw_workspace_rewind(ws, mark);
                    }
                    return NW_OVERFLOW;
                }
                continue;
            }
            if (st != NW_OK) {
                if (ws) {
                    (void)nw_workspace_rewind(ws, mark);
                }
                return st;
            }
            factored = 1;
            for (i = 0; i < n; ++i) {
                delta[i] = -g[i];
            }
            st = NW_PASTE2(NW_MAT, _from_colmajor)(&dm, delta, n, 1);
            if (st == NW_OK) {
                st = NW_PASTE2(nw_chol_solve_, NW_SFX)(NW_UPLO_LOWER,
                    NW_PASTE2(nw_mat_, NW_PASTE2(NW_SFX, _as_const))(Am), dm);
            }
            if (st != NW_OK) {
                if (ws) {
                    (void)nw_workspace_rewind(ws, mark);
                }
                return st;
            }
            for (i = 0; i < n; ++i) {
                trial[i] = theta[i] + delta[i];
            }
            if (!NW_PASTE2(nw_optim_all_finite_, NW_SFX)(trial, n)) {
                lambda = (lambda == NW_ZERO) ? (NW_REAL)1e-6 : lambda * cfg->lambda_up;
                if (!isfinite(lambda)) {
                    if (ws) {
                        (void)nw_workspace_rewind(ws, mark);
                    }
                    return NW_OVERFLOW;
                }
                continue;
            }
            st = residual(trial, n, rtry, m, ud);
            if (st != NW_OK) {
                if (ws) {
                    (void)nw_workspace_rewind(ws, mark);
                }
                return st;
            }
            if (stats) {
                stats->n_eval += 1;
            }
            if (!NW_PASTE2(nw_optim_all_finite_, NW_SFX)(rtry, m)) {
                if (ws) {
                    (void)nw_workspace_rewind(ws, mark);
                }
                return NW_NONFINITE;
            }
            {
                NW_REAL nrm_try;
                st = NW_PASTE2(nw_optim_nrm_, NW_SFX)(rtry, m, &nrm_try);
                if (st != NW_OK) {
                    if (ws) {
                        (void)nw_workspace_rewind(ws, mark);
                    }
                    return st;
                }
                if (nrm_try < nrmr) {
                    NW_PASTE2(nw_optim_copy_, NW_SFX)(theta, trial, n);
                    NW_PASTE2(nw_optim_copy_, NW_SFX)(rv, rtry, m);
                    lambda = lambda / cfg->lambda_down;
                    accepted = 1;
                    break;
                }
            }
            lambda = (lambda == NW_ZERO) ? (NW_REAL)1e-6 : lambda * cfg->lambda_up;
            if (!isfinite(lambda)) {
                if (ws) {
                    (void)nw_workspace_rewind(ws, mark);
                }
                return NW_OVERFLOW;
            }
        }
        if (!accepted) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return factored ? NW_NO_CONVERGENCE : NW_NOT_POSITIVE_DEFINITE;
        }
        st = jacobian(theta, n, J, m, ud);
        if (st != NW_OK) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return st;
        }
        if (!NW_PASTE2(nw_optim_all_finite_, NW_SFX)(J, mn)) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return NW_NONFINITE;
        }
    }
    if (ws) {
        (void)nw_workspace_rewind(ws, mark);
    }
    return NW_NO_CONVERGENCE;
}

#undef NW_MAT
#undef NW_CMAT
#undef NW_VEC
#undef NW_CVEC
#undef NW_REAL
#undef NW_SFX
#undef NW_ZERO
#undef NW_ONE
