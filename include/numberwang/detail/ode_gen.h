/*
 * Included repeatedly from ode.h.
 * Requires NW_REAL, NW_SFX. Dual types come from ad.h.
 */

#ifndef NW_REAL
#  error "NW_REAL must be defined before including ode_gen.h"
#endif
#ifndef NW_SFX
#  error "NW_SFX must be defined before including ode_gen.h"
#endif

#define NW_DUAL NW_PASTE2(nw_dual_, NW_SFX)

typedef nw_status (*NW_PASTE2(nw_ode_rhs_, NW_SFX))(NW_REAL t, const NW_REAL *y, size_t n,
                                                   NW_REAL *dydt, void *ud);
typedef nw_status (*NW_PASTE2(nw_ode_acc_, NW_SFX))(NW_REAL t, const NW_REAL *x, const NW_REAL *v,
                                                   size_t n, NW_REAL *a, void *ud);
typedef nw_status (*NW_PASTE2(nw_ode_dual_rhs_, NW_SFX))(NW_REAL t, const NW_DUAL *y, size_t n,
                                                        NW_DUAL *dydt, void *ud);

NW_INLINE int NW_PASTE2(nw_ode_all_finite_, NW_SFX)(const NW_REAL *x, size_t n) {
    size_t i;
    for (i = 0; i < n; ++i) {
        if (!isfinite(x[i])) {
            return 0;
        }
    }
    return 1;
}

NW_INLINE void NW_PASTE2(nw_ode_copy_, NW_SFX)(NW_REAL *dst, const NW_REAL *src, size_t n) {
    size_t i;
    for (i = 0; i < n; ++i) {
        dst[i] = src[i];
    }
}

NW_INLINE nw_status NW_PASTE2(nw_ode_euler_work_, NW_SFX)(size_t n, nw_workspace_need *need) {
    size_t bytes, two_n;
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
    st = nw_mul_size(two_n, sizeof(NW_REAL), &bytes);
    if (st != NW_OK) {
        return st;
    }
    return nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_REAL));
}

NW_INLINE nw_status NW_PASTE2(nw_ode_rk2_work_, NW_SFX)(size_t n, nw_workspace_need *need) {
    return NW_PASTE2(nw_ode_euler_work_, NW_SFX)(n, need);
}

NW_INLINE nw_status NW_PASTE2(nw_ode_rk4_work_, NW_SFX)(size_t n, nw_workspace_need *need) {
    size_t bytes, five_n;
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
    st = nw_mul_size(five_n, sizeof(NW_REAL), &bytes);
    if (st != NW_OK) {
        return st;
    }
    return nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_REAL));
}

NW_INLINE nw_status NW_PASTE2(nw_ode_symplectic_euler_work_, NW_SFX)(size_t n, nw_workspace_need *need) {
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

NW_INLINE nw_status NW_PASTE2(nw_ode_velocity_verlet_work_, NW_SFX)(size_t n, nw_workspace_need *need) {
    return NW_PASTE2(nw_ode_symplectic_euler_work_, NW_SFX)(n, need);
}

NW_INLINE nw_status NW_PASTE2(nw_ode_stm_rk4_work_, NW_SFX)(size_t n, nw_workspace_need *need) {
    size_t bytes, ten_n, two_n;
    nw_status st;
    if (!need) {
        return NW_INVALID_ARGUMENT;
    }
    need->bytes = 0;
    need->align = sizeof(NW_DUAL);
    if (n == 0) {
        return NW_OK;
    }
    st = nw_mul_size(n, 10u, &ten_n);
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(ten_n, sizeof(NW_REAL), &bytes);
    if (st != NW_OK) {
        return st;
    }
    st = nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_REAL));
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(n, 2u, &two_n);
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(two_n, sizeof(NW_DUAL), &bytes);
    if (st != NW_OK) {
        return st;
    }
    return nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_DUAL));
}

NW_INLINE nw_status NW_PASTE2(nw_ode_ws_take_, NW_SFX)(nw_workspace *ws, const nw_workspace_need *need,
                                                      size_t *mark, void **p) {
    nw_status st;
    *p = NULL;
    *mark = 0;
    if (need->bytes == 0) {
        return NW_OK;
    }
    if (!ws) {
        return NW_INSUFFICIENT_WORKSPACE;
    }
    *mark = nw_workspace_mark(ws);
    st = nw_workspace_alloc(ws, need->bytes, need->align, p);
    if (st != NW_OK) {
        *mark = 0;
        *p = NULL;
    }
    return st;
}

NW_INLINE nw_status NW_PASTE2(nw_ode_kick_, NW_SFX)(NW_REAL *v, const NW_REAL *a, size_t n, NW_REAL dt) {
    size_t i;
    if (n == 0 || dt == (NW_REAL)0) {
        return NW_OK;
    }
    if (!v || !a || !isfinite(dt)) {
        return !isfinite(dt) ? NW_NONFINITE : NW_INVALID_ARGUMENT;
    }
    for (i = 0; i < n; ++i) {
        v[i] += a[i] * dt;
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_ode_drift_, NW_SFX)(NW_REAL *x, const NW_REAL *v, size_t n, NW_REAL dt) {
    size_t i;
    if (n == 0 || dt == (NW_REAL)0) {
        return NW_OK;
    }
    if (!x || !v || !isfinite(dt)) {
        return !isfinite(dt) ? NW_NONFINITE : NW_INVALID_ARGUMENT;
    }
    for (i = 0; i < n; ++i) {
        x[i] += v[i] * dt;
    }
    return NW_OK;
}

/* Frozen-acc Verlet: x += v dt + 1/2 a dt², v += a dt. mathbits_integrate_verlet. */
NW_INLINE nw_status NW_PASTE2(nw_ode_verlet_, NW_SFX)(NW_REAL *x, NW_REAL *v, const NW_REAL *a,
                                                     size_t n, NW_REAL dt) {
    size_t i;
    NW_REAL half_dt2;
    if (n == 0 || dt == (NW_REAL)0) {
        return NW_OK;
    }
    if (!x || !v || !a || !isfinite(dt)) {
        return !isfinite(dt) ? NW_NONFINITE : NW_INVALID_ARGUMENT;
    }
    half_dt2 = (NW_REAL)0.5 * dt * dt;
    for (i = 0; i < n; ++i) {
        x[i] += v[i] * dt + a[i] * half_dt2;
        v[i] += a[i] * dt;
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_ode_euler_, NW_SFX)(NW_PASTE2(nw_ode_rhs_, NW_SFX) f,
                                                    NW_REAL t, NW_REAL *y, size_t n, NW_REAL dt,
                                                    void *ud, nw_workspace *ws) {
    nw_workspace_need need;
    nw_status st;
    size_t mark = 0, i;
    void *p = NULL;
    NW_REAL *k, *yn;

    if (n == 0 || dt == (NW_REAL)0) {
        return NW_OK;
    }
    if (!f || !y || !isfinite(dt) || !isfinite(t)) {
        return (!isfinite(dt) || !isfinite(t)) ? NW_NONFINITE : NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(nw_ode_euler_work_, NW_SFX)(n, &need);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_ode_ws_take_, NW_SFX)(ws, &need, &mark, &p);
    if (st != NW_OK) {
        return st;
    }
    k = (NW_REAL *)p;
    yn = k + n;
    st = f(t, y, n, k, ud);
    if (st == NW_OK) {
        for (i = 0; i < n; ++i) {
            yn[i] = y[i] + dt * k[i];
        }
        if (!NW_PASTE2(nw_ode_all_finite_, NW_SFX)(yn, n)) {
            st = NW_NONFINITE;
        } else {
            NW_PASTE2(nw_ode_copy_, NW_SFX)(y, yn, n);
        }
    }
    if (ws) {
        (void)nw_workspace_rewind(ws, mark);
    }
    return st;
}

NW_INLINE nw_status NW_PASTE2(nw_ode_rk2_, NW_SFX)(NW_PASTE2(nw_ode_rhs_, NW_SFX) f,
                                                  NW_REAL t, NW_REAL *y, size_t n, NW_REAL dt,
                                                  void *ud, nw_workspace *ws) {
    nw_workspace_need need;
    nw_status st;
    size_t mark = 0, i;
    void *p = NULL;
    NW_REAL *k, *yt;
    NW_REAL half = (NW_REAL)0.5 * dt;

    if (n == 0 || dt == (NW_REAL)0) {
        return NW_OK;
    }
    if (!f || !y || !isfinite(dt) || !isfinite(t)) {
        return (!isfinite(dt) || !isfinite(t)) ? NW_NONFINITE : NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(nw_ode_rk2_work_, NW_SFX)(n, &need);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_ode_ws_take_, NW_SFX)(ws, &need, &mark, &p);
    if (st != NW_OK) {
        return st;
    }
    k = (NW_REAL *)p;
    yt = k + n;
    st = f(t, y, n, k, ud);
    if (st == NW_OK) {
        for (i = 0; i < n; ++i) {
            yt[i] = y[i] + half * k[i];
        }
        st = f(t + half, yt, n, k, ud);
    }
    if (st == NW_OK) {
        for (i = 0; i < n; ++i) {
            yt[i] = y[i] + dt * k[i];
        }
        if (!NW_PASTE2(nw_ode_all_finite_, NW_SFX)(yt, n)) {
            st = NW_NONFINITE;
        } else {
            NW_PASTE2(nw_ode_copy_, NW_SFX)(y, yt, n);
        }
    }
    if (ws) {
        (void)nw_workspace_rewind(ws, mark);
    }
    return st;
}

NW_INLINE nw_status NW_PASTE2(nw_ode_rk4_, NW_SFX)(NW_PASTE2(nw_ode_rhs_, NW_SFX) f,
                                                  NW_REAL t, NW_REAL *y, size_t n, NW_REAL dt,
                                                  void *ud, nw_workspace *ws) {
    nw_workspace_need need;
    nw_status st;
    size_t mark = 0, i;
    void *p = NULL;
    NW_REAL *k1, *k2, *k3, *k4, *yt;
    NW_REAL half = (NW_REAL)0.5 * dt;
    NW_REAL sixth = dt / (NW_REAL)6;

    if (n == 0 || dt == (NW_REAL)0) {
        return NW_OK;
    }
    if (!f || !y || !isfinite(dt) || !isfinite(t)) {
        return (!isfinite(dt) || !isfinite(t)) ? NW_NONFINITE : NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(nw_ode_rk4_work_, NW_SFX)(n, &need);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_ode_ws_take_, NW_SFX)(ws, &need, &mark, &p);
    if (st != NW_OK) {
        return st;
    }
    k1 = (NW_REAL *)p;
    k2 = k1 + n;
    k3 = k2 + n;
    k4 = k3 + n;
    yt = k4 + n;

    st = f(t, y, n, k1, ud);
    if (st == NW_OK) {
        for (i = 0; i < n; ++i) {
            yt[i] = y[i] + half * k1[i];
        }
        st = f(t + half, yt, n, k2, ud);
    }
    if (st == NW_OK) {
        for (i = 0; i < n; ++i) {
            yt[i] = y[i] + half * k2[i];
        }
        st = f(t + half, yt, n, k3, ud);
    }
    if (st == NW_OK) {
        for (i = 0; i < n; ++i) {
            yt[i] = y[i] + dt * k3[i];
        }
        st = f(t + dt, yt, n, k4, ud);
    }
    if (st == NW_OK) {
        for (i = 0; i < n; ++i) {
            yt[i] = y[i] + sixth * (k1[i] + (NW_REAL)2 * k2[i] + (NW_REAL)2 * k3[i] + k4[i]);
        }
        if (!NW_PASTE2(nw_ode_all_finite_, NW_SFX)(yt, n)) {
            st = NW_NONFINITE;
        } else {
            NW_PASTE2(nw_ode_copy_, NW_SFX)(y, yt, n);
        }
    }
    if (ws) {
        (void)nw_workspace_rewind(ws, mark);
    }
    return st;
}

NW_INLINE nw_status NW_PASTE2(nw_ode_rk4_n_, NW_SFX)(NW_PASTE2(nw_ode_rhs_, NW_SFX) f,
                                                    NW_REAL *t, NW_REAL *y, size_t n, NW_REAL dt,
                                                    size_t n_steps, void *ud, nw_workspace *ws,
                                                    nw_ode_stats *stats) {
    size_t s;
    nw_status st = NW_OK;
    if (stats) {
        nw_ode_stats_clear(stats);
    }
    if (n_steps == 0) {
        return NW_OK;
    }
    if (!t) {
        return NW_INVALID_ARGUMENT;
    }
    for (s = 0; s < n_steps; ++s) {
        st = NW_PASTE2(nw_ode_rk4_, NW_SFX)(f, *t, y, n, dt, ud, ws);
        if (st != NW_OK) {
            return st;
        }
        *t += dt;
        if (stats) {
            stats->n_steps += 1;
            stats->n_rhs += 4;
        }
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_ode_symplectic_euler_, NW_SFX)(NW_PASTE2(nw_ode_acc_, NW_SFX) acc,
                                                              NW_REAL t, NW_REAL *x, NW_REAL *v,
                                                              size_t n, NW_REAL dt, void *ud,
                                                              nw_workspace *ws) {
    nw_workspace_need need;
    nw_status st;
    size_t mark = 0, i;
    void *p = NULL;
    NW_REAL *a, *xn, *vn;

    if (n == 0 || dt == (NW_REAL)0) {
        return NW_OK;
    }
    if (!acc || !x || !v || !isfinite(dt) || !isfinite(t)) {
        return (!isfinite(dt) || !isfinite(t)) ? NW_NONFINITE : NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(nw_ode_symplectic_euler_work_, NW_SFX)(n, &need);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_ode_ws_take_, NW_SFX)(ws, &need, &mark, &p);
    if (st != NW_OK) {
        return st;
    }
    a = (NW_REAL *)p;
    vn = a + n;
    xn = vn + n;
    st = acc(t, x, v, n, a, ud);
    if (st == NW_OK) {
        for (i = 0; i < n; ++i) {
            vn[i] = v[i] + dt * a[i];
            xn[i] = x[i] + dt * vn[i];
        }
        if (!NW_PASTE2(nw_ode_all_finite_, NW_SFX)(xn, n)
            || !NW_PASTE2(nw_ode_all_finite_, NW_SFX)(vn, n)) {
            st = NW_NONFINITE;
        } else {
            NW_PASTE2(nw_ode_copy_, NW_SFX)(x, xn, n);
            NW_PASTE2(nw_ode_copy_, NW_SFX)(v, vn, n);
        }
    }
    if (ws) {
        (void)nw_workspace_rewind(ws, mark);
    }
    return st;
}

NW_INLINE nw_status NW_PASTE2(nw_ode_velocity_verlet_, NW_SFX)(NW_PASTE2(nw_ode_acc_, NW_SFX) acc,
                                                             NW_REAL t, NW_REAL *x, NW_REAL *v,
                                                             NW_REAL *a, size_t n, NW_REAL dt,
                                                             void *ud, nw_workspace *ws) {
    nw_workspace_need need;
    nw_status st;
    size_t mark = 0, i;
    void *p = NULL;
    NW_REAL *xn, *an;
    NW_REAL half = (NW_REAL)0.5 * dt;

    if (n == 0 || dt == (NW_REAL)0) {
        return NW_OK;
    }
    if (!acc || !x || !v || !a || !isfinite(dt) || !isfinite(t)) {
        return (!isfinite(dt) || !isfinite(t)) ? NW_NONFINITE : NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(nw_ode_velocity_verlet_work_, NW_SFX)(n, &need);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_ode_ws_take_, NW_SFX)(ws, &need, &mark, &p);
    if (st != NW_OK) {
        return st;
    }
    xn = (NW_REAL *)p;
    an = xn + n;
    {
        NW_REAL *vn = an + n;
        for (i = 0; i < n; ++i) {
            xn[i] = x[i] + v[i] * dt + a[i] * half * dt;
        }
        st = acc(t + dt, xn, v, n, an, ud);
        if (st == NW_OK) {
            for (i = 0; i < n; ++i) {
                vn[i] = v[i] + half * (a[i] + an[i]);
            }
            if (!NW_PASTE2(nw_ode_all_finite_, NW_SFX)(xn, n)
                || !NW_PASTE2(nw_ode_all_finite_, NW_SFX)(vn, n)
                || !NW_PASTE2(nw_ode_all_finite_, NW_SFX)(an, n)) {
                st = NW_NONFINITE;
            } else {
                NW_PASTE2(nw_ode_copy_, NW_SFX)(x, xn, n);
                NW_PASTE2(nw_ode_copy_, NW_SFX)(v, vn, n);
                NW_PASTE2(nw_ode_copy_, NW_SFX)(a, an, n);
            }
        }
    }
    if (ws) {
        (void)nw_workspace_rewind(ws, mark);
    }
    return st;
}

NW_INLINE nw_status NW_PASTE2(nw_ode_stm_eye_, NW_SFX)(NW_REAL *Phi, size_t n) {
    size_t i, j;
    if (n == 0) {
        return NW_OK;
    }
    if (!Phi) {
        return NW_INVALID_ARGUMENT;
    }
    for (i = 0; i < n; ++i) {
        for (j = 0; j < n; ++j) {
            Phi[i * n + j] = (i == j) ? (NW_REAL)1 : (NW_REAL)0;
        }
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_ode_stm_rk4_, NW_SFX)(NW_PASTE2(nw_ode_rhs_, NW_SFX) f,
                                                      NW_PASTE2(nw_ode_dual_rhs_, NW_SFX) fd,
                                                      NW_REAL t, NW_REAL dt, NW_REAL *y, size_t n,
                                                      NW_REAL *Phi, void *ud, nw_workspace *ws) {
    nw_workspace_need need;
    nw_status st;
    size_t mark = 0, i, col;
    void *p = NULL;
    NW_REAL *k1, *k2, *k3, *k4, *yn, *phi_col, *d0, *d1, *d2, *d3;
    NW_DUAL *xd, *dxdt;
    NW_REAL half = (NW_REAL)0.5 * dt;
    NW_REAL sixth = dt / (NW_REAL)6;
    unsigned char *base;

    if (n == 0 || dt == (NW_REAL)0) {
        return NW_OK;
    }
    if (!f || !fd || !y || !Phi || !isfinite(dt) || !isfinite(t)) {
        return (!isfinite(dt) || !isfinite(t)) ? NW_NONFINITE : NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(nw_ode_stm_rk4_work_, NW_SFX)(n, &need);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_ode_ws_take_, NW_SFX)(ws, &need, &mark, &p);
    if (st != NW_OK) {
        return st;
    }
    base = (unsigned char *)p;
    k1 = (NW_REAL *)base;
    k2 = k1 + n;
    k3 = k2 + n;
    k4 = k3 + n;
    yn = k4 + n;
    phi_col = yn + n;
    d0 = phi_col + n;
    d1 = d0 + n;
    d2 = d1 + n;
    d3 = d2 + n;
    {
        size_t real_bytes = (size_t)((unsigned char *)(d3 + n) - base);
        size_t aligned = 0;
        st = nw_align_up_size(real_bytes, sizeof(NW_DUAL), &aligned);
        if (st != NW_OK) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return st;
        }
        xd = (NW_DUAL *)(base + aligned);
        dxdt = xd + n;
    }

    st = f(t, y, n, k1, ud);
    if (st == NW_OK) {
        for (i = 0; i < n; ++i) {
            yn[i] = y[i] + half * k1[i];
        }
        st = f(t + half, yn, n, k2, ud);
    }
    if (st == NW_OK) {
        for (i = 0; i < n; ++i) {
            yn[i] = y[i] + half * k2[i];
        }
        st = f(t + half, yn, n, k3, ud);
    }
    if (st == NW_OK) {
        for (i = 0; i < n; ++i) {
            yn[i] = y[i] + dt * k3[i];
        }
        st = f(t + dt, yn, n, k4, ud);
    }
    if (st == NW_OK) {
        for (i = 0; i < n; ++i) {
            yn[i] = y[i] + sixth * (k1[i] + (NW_REAL)2 * k2[i] + (NW_REAL)2 * k3[i] + k4[i]);
        }
        if (!NW_PASTE2(nw_ode_all_finite_, NW_SFX)(yn, n)) {
            st = NW_NONFINITE;
        }
    }

    for (col = 0; st == NW_OK && col < n; ++col) {
        for (i = 0; i < n; ++i) {
            phi_col[i] = Phi[i * n + col];
            xd[i] = NW_PASTE2(NW_DUAL, _make)(y[i], phi_col[i]);
        }
        st = fd(t, xd, n, dxdt, ud);
        if (st != NW_OK) {
            break;
        }
        for (i = 0; i < n; ++i) {
            d0[i] = dxdt[i].e;
            xd[i] = NW_PASTE2(NW_DUAL, _make)(y[i] + half * k1[i], phi_col[i] + half * d0[i]);
        }
        st = fd(t + half, xd, n, dxdt, ud);
        if (st != NW_OK) {
            break;
        }
        for (i = 0; i < n; ++i) {
            d1[i] = dxdt[i].e;
            xd[i] = NW_PASTE2(NW_DUAL, _make)(y[i] + half * k2[i], phi_col[i] + half * d1[i]);
        }
        st = fd(t + half, xd, n, dxdt, ud);
        if (st != NW_OK) {
            break;
        }
        for (i = 0; i < n; ++i) {
            d2[i] = dxdt[i].e;
            xd[i] = NW_PASTE2(NW_DUAL, _make)(y[i] + dt * k3[i], phi_col[i] + dt * d2[i]);
        }
        st = fd(t + dt, xd, n, dxdt, ud);
        if (st != NW_OK) {
            break;
        }
        for (i = 0; i < n; ++i) {
            d3[i] = dxdt[i].e;
            Phi[i * n + col] = phi_col[i] + sixth * (d0[i] + (NW_REAL)2 * d1[i]
                                                     + (NW_REAL)2 * d2[i] + d3[i]);
        }
    }

    if (st == NW_OK) {
        NW_PASTE2(nw_ode_copy_, NW_SFX)(y, yn, n);
    }
    if (ws) {
        (void)nw_workspace_rewind(ws, mark);
    }
    return st;
}

#undef NW_DUAL
#undef NW_REAL
#undef NW_SFX
