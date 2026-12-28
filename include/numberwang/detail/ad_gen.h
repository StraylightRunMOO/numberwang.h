/*
 * Included repeatedly from ad.h.
 * Requires NW_REAL, NW_SFX, NW_SQRT, NW_SIN, NW_COS, NW_TAN, NW_EXP,
 * NW_LOG, NW_POW, NW_HYPOT, NW_FABS.
 */

#ifndef NW_REAL
#  error "NW_REAL must be defined before including ad_gen.h"
#endif
#ifndef NW_SFX
#  error "NW_SFX must be defined before including ad_gen.h"
#endif

#define NW_DUAL  NW_PASTE2(nw_dual_, NW_SFX)
#define NW_HDUAL NW_PASTE2(nw_hdual_, NW_SFX)
#define NW_DUAL3 NW_PASTE2(nw_dual3_, NW_SFX)

typedef struct {
    NW_REAL r;
    NW_REAL e;
} NW_DUAL;

typedef struct {
    NW_REAL r;
    NW_REAL e1;
    NW_REAL e2;
    NW_REAL e12;
} NW_HDUAL;

typedef struct {
    NW_DUAL x, y, z;
} NW_DUAL3;

typedef nw_status (*NW_PASTE2(nw_dual_map_, NW_SFX))(const NW_DUAL *x, size_t n,
                                                    NW_DUAL *y, size_t m, void *ud);
typedef nw_status (*NW_PASTE2(nw_real_map_, NW_SFX))(const NW_REAL *x, size_t n,
                                                    NW_REAL *y, size_t m, void *ud);
typedef nw_status (*NW_PASTE2(nw_hdual_fn_, NW_SFX))(const NW_HDUAL *x, size_t n,
                                                    NW_HDUAL *y, void *ud);

NW_INLINE NW_DUAL NW_PASTE2(NW_DUAL, _make)(NW_REAL r, NW_REAL e) {
    NW_DUAL d;
    d.r = r;
    d.e = e;
    return d;
}

NW_INLINE NW_DUAL NW_PASTE2(NW_DUAL, _var)(NW_REAL x) {
    return NW_PASTE2(NW_DUAL, _make)(x, (NW_REAL)1);
}

NW_INLINE NW_DUAL NW_PASTE2(NW_DUAL, _const)(NW_REAL c) {
    return NW_PASTE2(NW_DUAL, _make)(c, (NW_REAL)0);
}

NW_INLINE NW_DUAL NW_PASTE2(NW_DUAL, _zero)(void) {
    return NW_PASTE2(NW_DUAL, _make)((NW_REAL)0, (NW_REAL)0);
}

NW_INLINE int NW_PASTE2(NW_DUAL, _isfinite)(NW_DUAL a) {
    return isfinite(a.r) && isfinite(a.e);
}

NW_INLINE NW_DUAL NW_PASTE2(NW_DUAL, _add)(NW_DUAL a, NW_DUAL b) {
    return NW_PASTE2(NW_DUAL, _make)(a.r + b.r, a.e + b.e);
}

NW_INLINE NW_DUAL NW_PASTE2(NW_DUAL, _sub)(NW_DUAL a, NW_DUAL b) {
    return NW_PASTE2(NW_DUAL, _make)(a.r - b.r, a.e - b.e);
}

NW_INLINE NW_DUAL NW_PASTE2(NW_DUAL, _mul)(NW_DUAL a, NW_DUAL b) {
    return NW_PASTE2(NW_DUAL, _make)(a.r * b.r, a.r * b.e + a.e * b.r);
}

NW_INLINE NW_DUAL NW_PASTE2(NW_DUAL, _neg)(NW_DUAL a) {
    return NW_PASTE2(NW_DUAL, _make)(-a.r, -a.e);
}

NW_INLINE NW_DUAL NW_PASTE2(NW_DUAL, _scale)(NW_DUAL a, NW_REAL s) {
    return NW_PASTE2(NW_DUAL, _make)(a.r * s, a.e * s);
}

NW_INLINE NW_DUAL NW_PASTE2(NW_DUAL, _sq)(NW_DUAL a) {
    return NW_PASTE2(NW_DUAL, _make)(a.r * a.r, (NW_REAL)2 * a.r * a.e);
}

NW_INLINE NW_DUAL NW_PASTE2(NW_DUAL, _abs)(NW_DUAL a) {
    if (a.r > (NW_REAL)0) {
        return a;
    }
    if (a.r < (NW_REAL)0) {
        return NW_PASTE2(NW_DUAL, _neg)(a);
    }
    return NW_PASTE2(NW_DUAL, _make)((NW_REAL)0, (NW_REAL)0);
}

NW_INLINE NW_DUAL NW_PASTE2(NW_DUAL, _sin)(NW_DUAL a) {
    return NW_PASTE2(NW_DUAL, _make)(NW_SIN(a.r), a.e * NW_COS(a.r));
}

NW_INLINE NW_DUAL NW_PASTE2(NW_DUAL, _cos)(NW_DUAL a) {
    return NW_PASTE2(NW_DUAL, _make)(NW_COS(a.r), -a.e * NW_SIN(a.r));
}

NW_INLINE NW_DUAL NW_PASTE2(NW_DUAL, _exp)(NW_DUAL a) {
    NW_REAL ea = NW_EXP(a.r);
    return NW_PASTE2(NW_DUAL, _make)(ea, a.e * ea);
}

NW_INLINE nw_status NW_PASTE2(NW_DUAL, _inv)(NW_DUAL a, NW_DUAL *out) {
    NW_REAL r2;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (!NW_PASTE2(NW_DUAL, _isfinite)(a)) {
        return NW_NONFINITE;
    }
    if (a.r == (NW_REAL)0) {
        return NW_NONFINITE;
    }
    r2 = a.r * a.r;
    *out = NW_PASTE2(NW_DUAL, _make)((NW_REAL)1 / a.r, -a.e / r2);
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_DUAL, _div)(NW_DUAL a, NW_DUAL b, NW_DUAL *out) {
    NW_DUAL inv;
    nw_status st;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(NW_DUAL, _inv)(b, &inv);
    if (st != NW_OK) {
        return st;
    }
    if (!NW_PASTE2(NW_DUAL, _isfinite)(a)) {
        return NW_NONFINITE;
    }
    *out = NW_PASTE2(NW_DUAL, _mul)(a, inv);
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_DUAL, _sqrt)(NW_DUAL a, NW_DUAL *out) {
    NW_REAL sr;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (!NW_PASTE2(NW_DUAL, _isfinite)(a)) {
        return NW_NONFINITE;
    }
    if (a.r < (NW_REAL)0) {
        return NW_INVALID_ARGUMENT;
    }
    if (a.r == (NW_REAL)0) {
        if (a.e == (NW_REAL)0) {
            *out = NW_PASTE2(NW_DUAL, _zero)();
            return NW_OK;
        }
        return NW_NONFINITE;
    }
    sr = NW_SQRT(a.r);
    *out = NW_PASTE2(NW_DUAL, _make)(sr, a.e / ((NW_REAL)2 * sr));
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_DUAL, _log)(NW_DUAL a, NW_DUAL *out) {
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (!NW_PASTE2(NW_DUAL, _isfinite)(a)) {
        return NW_NONFINITE;
    }
    if (a.r <= (NW_REAL)0) {
        return NW_INVALID_ARGUMENT;
    }
    *out = NW_PASTE2(NW_DUAL, _make)(NW_LOG(a.r), a.e / a.r);
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_DUAL, _pow)(NW_DUAL a, NW_REAL p, NW_DUAL *out) {
    NW_REAL rp, rp1;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (!NW_PASTE2(NW_DUAL, _isfinite)(a) || !isfinite(p)) {
        return NW_NONFINITE;
    }
    if (a.r < (NW_REAL)0) {
        return NW_INVALID_ARGUMENT;
    }
    if (a.r == (NW_REAL)0) {
        if (p == (NW_REAL)0) {
            return NW_INVALID_ARGUMENT;
        }
        if (p < (NW_REAL)0) {
            return NW_NONFINITE;
        }
        if (p == (NW_REAL)1) {
            *out = a;
            return NW_OK;
        }
        if (p > (NW_REAL)1) {
            *out = NW_PASTE2(NW_DUAL, _zero)();
            return NW_OK;
        }
        return NW_NONFINITE;
    }
    rp = NW_POW(a.r, p);
    rp1 = NW_POW(a.r, p - (NW_REAL)1);
    *out = NW_PASTE2(NW_DUAL, _make)(rp, a.e * p * rp1);
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_DUAL, _tan)(NW_DUAL a, NW_DUAL *out) {
    NW_REAL c, t;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (!NW_PASTE2(NW_DUAL, _isfinite)(a)) {
        return NW_NONFINITE;
    }
    c = NW_COS(a.r);
    if (c == (NW_REAL)0) {
        return NW_NONFINITE;
    }
    t = NW_TAN(a.r);
    *out = NW_PASTE2(NW_DUAL, _make)(t, a.e * ((NW_REAL)1 + t * t));
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_DUAL, _hypot)(NW_DUAL a, NW_DUAL b, NW_DUAL *out) {
    NW_REAL r;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (!NW_PASTE2(NW_DUAL, _isfinite)(a) || !NW_PASTE2(NW_DUAL, _isfinite)(b)) {
        return NW_NONFINITE;
    }
    r = NW_HYPOT(a.r, b.r);
    if (r == (NW_REAL)0) {
        if (a.e == (NW_REAL)0 && b.e == (NW_REAL)0) {
            *out = NW_PASTE2(NW_DUAL, _zero)();
            return NW_OK;
        }
        return NW_NONFINITE;
    }
    *out = NW_PASTE2(NW_DUAL, _make)(r, (a.r * a.e + b.r * b.e) / r);
    return NW_OK;
}

NW_INLINE NW_HDUAL NW_PASTE2(NW_HDUAL, _make)(NW_REAL r, NW_REAL e1, NW_REAL e2, NW_REAL e12) {
    NW_HDUAL d;
    d.r = r;
    d.e1 = e1;
    d.e2 = e2;
    d.e12 = e12;
    return d;
}

NW_INLINE NW_HDUAL NW_PASTE2(NW_HDUAL, _const)(NW_REAL c) {
    return NW_PASTE2(NW_HDUAL, _make)(c, (NW_REAL)0, (NW_REAL)0, (NW_REAL)0);
}

NW_INLINE NW_HDUAL NW_PASTE2(NW_HDUAL, _var_e1)(NW_REAL x) {
    return NW_PASTE2(NW_HDUAL, _make)(x, (NW_REAL)1, (NW_REAL)0, (NW_REAL)0);
}

NW_INLINE NW_HDUAL NW_PASTE2(NW_HDUAL, _var_e2)(NW_REAL x) {
    return NW_PASTE2(NW_HDUAL, _make)(x, (NW_REAL)0, (NW_REAL)1, (NW_REAL)0);
}

NW_INLINE NW_HDUAL NW_PASTE2(NW_HDUAL, _var_diag)(NW_REAL x) {
    return NW_PASTE2(NW_HDUAL, _make)(x, (NW_REAL)1, (NW_REAL)1, (NW_REAL)0);
}

NW_INLINE NW_HDUAL NW_PASTE2(NW_HDUAL, _zero)(void) {
    return NW_PASTE2(NW_HDUAL, _const)((NW_REAL)0);
}

NW_INLINE int NW_PASTE2(NW_HDUAL, _isfinite)(NW_HDUAL a) {
    return isfinite(a.r) && isfinite(a.e1) && isfinite(a.e2) && isfinite(a.e12);
}

NW_INLINE NW_HDUAL NW_PASTE2(NW_HDUAL, _add)(NW_HDUAL a, NW_HDUAL b) {
    return NW_PASTE2(NW_HDUAL, _make)(a.r + b.r, a.e1 + b.e1, a.e2 + b.e2, a.e12 + b.e12);
}

NW_INLINE NW_HDUAL NW_PASTE2(NW_HDUAL, _sub)(NW_HDUAL a, NW_HDUAL b) {
    return NW_PASTE2(NW_HDUAL, _make)(a.r - b.r, a.e1 - b.e1, a.e2 - b.e2, a.e12 - b.e12);
}

NW_INLINE NW_HDUAL NW_PASTE2(NW_HDUAL, _mul)(NW_HDUAL a, NW_HDUAL b) {
    return NW_PASTE2(NW_HDUAL, _make)(
        a.r * b.r,
        a.r * b.e1 + a.e1 * b.r,
        a.r * b.e2 + a.e2 * b.r,
        a.r * b.e12 + a.e1 * b.e2 + a.e2 * b.e1 + a.e12 * b.r);
}

NW_INLINE NW_HDUAL NW_PASTE2(NW_HDUAL, _neg)(NW_HDUAL a) {
    return NW_PASTE2(NW_HDUAL, _make)(-a.r, -a.e1, -a.e2, -a.e12);
}

NW_INLINE NW_HDUAL NW_PASTE2(NW_HDUAL, _scale)(NW_HDUAL a, NW_REAL s) {
    return NW_PASTE2(NW_HDUAL, _make)(a.r * s, a.e1 * s, a.e2 * s, a.e12 * s);
}

NW_INLINE NW_HDUAL NW_PASTE2(NW_HDUAL, _sq)(NW_HDUAL a) {
    return NW_PASTE2(NW_HDUAL, _make)(
        a.r * a.r,
        (NW_REAL)2 * a.r * a.e1,
        (NW_REAL)2 * a.r * a.e2,
        (NW_REAL)2 * (a.r * a.e12 + a.e1 * a.e2));
}

NW_INLINE NW_HDUAL NW_PASTE2(NW_HDUAL, _abs)(NW_HDUAL a) {
    if (a.r > (NW_REAL)0) {
        return a;
    }
    if (a.r < (NW_REAL)0) {
        return NW_PASTE2(NW_HDUAL, _neg)(a);
    }
    return NW_PASTE2(NW_HDUAL, _zero)();
}

NW_INLINE NW_HDUAL NW_PASTE2(NW_HDUAL, _sin)(NW_HDUAL a) {
    NW_REAL s = NW_SIN(a.r);
    NW_REAL c = NW_COS(a.r);
    return NW_PASTE2(NW_HDUAL, _make)(
        s,
        c * a.e1,
        c * a.e2,
        c * a.e12 - s * a.e1 * a.e2);
}

NW_INLINE NW_HDUAL NW_PASTE2(NW_HDUAL, _cos)(NW_HDUAL a) {
    NW_REAL s = NW_SIN(a.r);
    NW_REAL c = NW_COS(a.r);
    return NW_PASTE2(NW_HDUAL, _make)(
        c,
        -s * a.e1,
        -s * a.e2,
        -s * a.e12 - c * a.e1 * a.e2);
}

NW_INLINE NW_HDUAL NW_PASTE2(NW_HDUAL, _exp)(NW_HDUAL a) {
    NW_REAL ea = NW_EXP(a.r);
    return NW_PASTE2(NW_HDUAL, _make)(
        ea,
        ea * a.e1,
        ea * a.e2,
        ea * (a.e12 + a.e1 * a.e2));
}

NW_INLINE nw_status NW_PASTE2(NW_HDUAL, _inv)(NW_HDUAL a, NW_HDUAL *out) {
    NW_REAL r2, r3;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (!NW_PASTE2(NW_HDUAL, _isfinite)(a)) {
        return NW_NONFINITE;
    }
    if (a.r == (NW_REAL)0) {
        return NW_NONFINITE;
    }
    r2 = a.r * a.r;
    r3 = r2 * a.r;
    *out = NW_PASTE2(NW_HDUAL, _make)(
        (NW_REAL)1 / a.r,
        -a.e1 / r2,
        -a.e2 / r2,
        -a.e12 / r2 + (NW_REAL)2 * a.e1 * a.e2 / r3);
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_HDUAL, _div)(NW_HDUAL a, NW_HDUAL b, NW_HDUAL *out) {
    NW_HDUAL inv;
    nw_status st;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(NW_HDUAL, _inv)(b, &inv);
    if (st != NW_OK) {
        return st;
    }
    if (!NW_PASTE2(NW_HDUAL, _isfinite)(a)) {
        return NW_NONFINITE;
    }
    *out = NW_PASTE2(NW_HDUAL, _mul)(a, inv);
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_HDUAL, _sqrt)(NW_HDUAL a, NW_HDUAL *out) {
    NW_REAL s, s3;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (!NW_PASTE2(NW_HDUAL, _isfinite)(a)) {
        return NW_NONFINITE;
    }
    if (a.r < (NW_REAL)0) {
        return NW_INVALID_ARGUMENT;
    }
    if (a.r == (NW_REAL)0) {
        if (a.e1 == (NW_REAL)0 && a.e2 == (NW_REAL)0 && a.e12 == (NW_REAL)0) {
            *out = NW_PASTE2(NW_HDUAL, _zero)();
            return NW_OK;
        }
        return NW_NONFINITE;
    }
    s = NW_SQRT(a.r);
    s3 = s * s * s;
    *out = NW_PASTE2(NW_HDUAL, _make)(
        s,
        a.e1 / ((NW_REAL)2 * s),
        a.e2 / ((NW_REAL)2 * s),
        a.e12 / ((NW_REAL)2 * s) - a.e1 * a.e2 / ((NW_REAL)4 * s3));
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_HDUAL, _log)(NW_HDUAL a, NW_HDUAL *out) {
    NW_REAL r2;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (!NW_PASTE2(NW_HDUAL, _isfinite)(a)) {
        return NW_NONFINITE;
    }
    if (a.r <= (NW_REAL)0) {
        return NW_INVALID_ARGUMENT;
    }
    r2 = a.r * a.r;
    *out = NW_PASTE2(NW_HDUAL, _make)(
        NW_LOG(a.r),
        a.e1 / a.r,
        a.e2 / a.r,
        a.e12 / a.r - a.e1 * a.e2 / r2);
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_HDUAL, _pow)(NW_HDUAL a, NW_REAL p, NW_HDUAL *out) {
    NW_REAL rp, fp, fpp;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (!NW_PASTE2(NW_HDUAL, _isfinite)(a) || !isfinite(p)) {
        return NW_NONFINITE;
    }
    if (a.r < (NW_REAL)0) {
        return NW_INVALID_ARGUMENT;
    }
    if (a.r == (NW_REAL)0) {
        if (p == (NW_REAL)0) {
            return NW_INVALID_ARGUMENT;
        }
        if (p < (NW_REAL)0) {
            return NW_NONFINITE;
        }
        if (p == (NW_REAL)1) {
            *out = a;
            return NW_OK;
        }
        if (p > (NW_REAL)1) {
            *out = NW_PASTE2(NW_HDUAL, _zero)();
            return NW_OK;
        }
        return NW_NONFINITE;
    }
    rp = NW_POW(a.r, p);
    fp = p * NW_POW(a.r, p - (NW_REAL)1);
    fpp = p * (p - (NW_REAL)1) * NW_POW(a.r, p - (NW_REAL)2);
    *out = NW_PASTE2(NW_HDUAL, _make)(
        rp,
        fp * a.e1,
        fp * a.e2,
        fp * a.e12 + fpp * a.e1 * a.e2);
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_HDUAL, _tan)(NW_HDUAL a, NW_HDUAL *out) {
    NW_REAL c, t, s2, fpp;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (!NW_PASTE2(NW_HDUAL, _isfinite)(a)) {
        return NW_NONFINITE;
    }
    c = NW_COS(a.r);
    if (c == (NW_REAL)0) {
        return NW_NONFINITE;
    }
    t = NW_TAN(a.r);
    s2 = (NW_REAL)1 + t * t;
    fpp = (NW_REAL)2 * t * s2;
    *out = NW_PASTE2(NW_HDUAL, _make)(
        t,
        s2 * a.e1,
        s2 * a.e2,
        s2 * a.e12 + fpp * a.e1 * a.e2);
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_HDUAL, _hypot)(NW_HDUAL a, NW_HDUAL b, NW_HDUAL *out) {
    NW_REAL r, n, ne2;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (!NW_PASTE2(NW_HDUAL, _isfinite)(a) || !NW_PASTE2(NW_HDUAL, _isfinite)(b)) {
        return NW_NONFINITE;
    }
    r = NW_HYPOT(a.r, b.r);
    if (r == (NW_REAL)0) {
        if (a.e1 == (NW_REAL)0 && a.e2 == (NW_REAL)0 && a.e12 == (NW_REAL)0
            && b.e1 == (NW_REAL)0 && b.e2 == (NW_REAL)0 && b.e12 == (NW_REAL)0) {
            *out = NW_PASTE2(NW_HDUAL, _zero)();
            return NW_OK;
        }
        return NW_NONFINITE;
    }
    n = a.r * a.e1 + b.r * b.e1;
    ne2 = a.e2 * a.e1 + a.r * a.e12 + b.e2 * b.e1 + b.r * b.e12;
    *out = NW_PASTE2(NW_HDUAL, _make)(
        r,
        n / r,
        (a.r * a.e2 + b.r * b.e2) / r,
        (ne2 * r - n * ((a.r * a.e2 + b.r * b.e2) / r)) / (r * r));
    return NW_OK;
}

NW_INLINE NW_DUAL3 NW_PASTE2(NW_DUAL3, _make)(NW_DUAL x, NW_DUAL y, NW_DUAL z) {
    NW_DUAL3 v;
    v.x = x;
    v.y = y;
    v.z = z;
    return v;
}

NW_INLINE NW_DUAL3 NW_PASTE2(NW_DUAL3, _add)(NW_DUAL3 a, NW_DUAL3 b) {
    return NW_PASTE2(NW_DUAL3, _make)(
        NW_PASTE2(NW_DUAL, _add)(a.x, b.x),
        NW_PASTE2(NW_DUAL, _add)(a.y, b.y),
        NW_PASTE2(NW_DUAL, _add)(a.z, b.z));
}

NW_INLINE NW_DUAL3 NW_PASTE2(NW_DUAL3, _sub)(NW_DUAL3 a, NW_DUAL3 b) {
    return NW_PASTE2(NW_DUAL3, _make)(
        NW_PASTE2(NW_DUAL, _sub)(a.x, b.x),
        NW_PASTE2(NW_DUAL, _sub)(a.y, b.y),
        NW_PASTE2(NW_DUAL, _sub)(a.z, b.z));
}

NW_INLINE NW_DUAL3 NW_PASTE2(NW_DUAL3, _neg)(NW_DUAL3 a) {
    return NW_PASTE2(NW_DUAL3, _make)(
        NW_PASTE2(NW_DUAL, _neg)(a.x),
        NW_PASTE2(NW_DUAL, _neg)(a.y),
        NW_PASTE2(NW_DUAL, _neg)(a.z));
}

NW_INLINE NW_DUAL3 NW_PASTE2(NW_DUAL3, _scale)(NW_DUAL3 a, NW_DUAL s) {
    return NW_PASTE2(NW_DUAL3, _make)(
        NW_PASTE2(NW_DUAL, _mul)(a.x, s),
        NW_PASTE2(NW_DUAL, _mul)(a.y, s),
        NW_PASTE2(NW_DUAL, _mul)(a.z, s));
}

NW_INLINE NW_DUAL3 NW_PASTE2(NW_DUAL3, _scale_real)(NW_DUAL3 a, NW_REAL s) {
    return NW_PASTE2(NW_DUAL3, _make)(
        NW_PASTE2(NW_DUAL, _scale)(a.x, s),
        NW_PASTE2(NW_DUAL, _scale)(a.y, s),
        NW_PASTE2(NW_DUAL, _scale)(a.z, s));
}

NW_INLINE NW_DUAL NW_PASTE2(NW_DUAL3, _dot)(NW_DUAL3 a, NW_DUAL3 b) {
    return NW_PASTE2(NW_DUAL, _add)(
        NW_PASTE2(NW_DUAL, _add)(
            NW_PASTE2(NW_DUAL, _mul)(a.x, b.x),
            NW_PASTE2(NW_DUAL, _mul)(a.y, b.y)),
        NW_PASTE2(NW_DUAL, _mul)(a.z, b.z));
}

NW_INLINE NW_DUAL3 NW_PASTE2(NW_DUAL3, _cross)(NW_DUAL3 a, NW_DUAL3 b) {
    return NW_PASTE2(NW_DUAL3, _make)(
        NW_PASTE2(NW_DUAL, _sub)(NW_PASTE2(NW_DUAL, _mul)(a.y, b.z),
                                NW_PASTE2(NW_DUAL, _mul)(a.z, b.y)),
        NW_PASTE2(NW_DUAL, _sub)(NW_PASTE2(NW_DUAL, _mul)(a.z, b.x),
                                NW_PASTE2(NW_DUAL, _mul)(a.x, b.z)),
        NW_PASTE2(NW_DUAL, _sub)(NW_PASTE2(NW_DUAL, _mul)(a.x, b.y),
                                NW_PASTE2(NW_DUAL, _mul)(a.y, b.x)));
}

NW_INLINE nw_status NW_PASTE2(NW_DUAL3, _norm)(NW_DUAL3 a, NW_DUAL *out) {
    return NW_PASTE2(NW_DUAL, _sqrt)(NW_PASTE2(NW_DUAL3, _dot)(a, a), out);
}

NW_INLINE nw_status NW_PASTE2(nw_jacobian_work_, NW_SFX)(size_t n, size_t m,
                                                         nw_workspace_need *need) {
    size_t nm, bytes;
    nw_status st;
    if (!need) {
        return NW_INVALID_ARGUMENT;
    }
    need->bytes = 0;
    need->align = sizeof(NW_DUAL);
    st = nw_add_size(n, m, &nm);
    if (st != NW_OK) {
        return st;
    }
    if (nm == 0) {
        return NW_OK;
    }
    st = nw_mul_size(nm, sizeof(NW_DUAL), &bytes);
    if (st != NW_OK) {
        return st;
    }
    return nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_DUAL));
}

NW_INLINE nw_status NW_PASTE2(nw_directional_work_, NW_SFX)(size_t n, size_t m,
                                                           nw_workspace_need *need) {
    return NW_PASTE2(nw_jacobian_work_, NW_SFX)(n, m, need);
}

NW_INLINE nw_status NW_PASTE2(nw_hessian_work_, NW_SFX)(size_t n, nw_workspace_need *need) {
    size_t bytes;
    nw_status st;
    if (!need) {
        return NW_INVALID_ARGUMENT;
    }
    need->bytes = 0;
    need->align = sizeof(NW_HDUAL);
    if (n == 0) {
        return NW_OK;
    }
    st = nw_mul_size(n, sizeof(NW_HDUAL), &bytes);
    if (st != NW_OK) {
        return st;
    }
    return nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_HDUAL));
}

NW_INLINE nw_status NW_PASTE2(nw_fd_jacobian_work_, NW_SFX)(size_t n, size_t m,
                                                           nw_workspace_need *need) {
    size_t two_m, nreals, bytes;
    nw_status st;
    if (!need) {
        return NW_INVALID_ARGUMENT;
    }
    need->bytes = 0;
    need->align = sizeof(NW_REAL);
    st = nw_mul_size(m, 2u, &two_m);
    if (st != NW_OK) {
        return st;
    }
    st = nw_add_size(n, two_m, &nreals);
    if (st != NW_OK) {
        return st;
    }
    if (nreals == 0) {
        return NW_OK;
    }
    st = nw_mul_size(nreals, sizeof(NW_REAL), &bytes);
    if (st != NW_OK) {
        return st;
    }
    return nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_REAL));
}

NW_INLINE nw_status NW_PASTE2(nw_jacobian_, NW_SFX)(NW_PASTE2(nw_dual_map_, NW_SFX) f,
                                                   const NW_REAL *x, size_t n,
                                                   NW_REAL *y, size_t m, NW_REAL *J,
                                                   void *ud, nw_workspace *ws) {
    nw_workspace_need need;
    nw_status st;
    size_t mark = 0;
    size_t i, j;
    void *p = NULL;
    NW_DUAL *xd;
    NW_DUAL *yd;

    if (n == 0 && m == 0) {
        return NW_OK;
    }
    if (m == 0) {
        return NW_OK;
    }
    if (!f || (n > 0 && !x) || (!y && !J)) {
        return NW_INVALID_ARGUMENT;
    }

    st = NW_PASTE2(nw_jacobian_work_, NW_SFX)(n, m, &need);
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
    xd = (NW_DUAL *)p;
    yd = (n == 0) ? (NW_DUAL *)p : xd + n;

    if (n == 0) {
        st = f(NULL, 0, yd, m, ud);
        if (st == NW_OK && y) {
            for (i = 0; i < m; ++i) {
                y[i] = yd[i].r;
            }
        }
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }

    for (j = 0; j < n; ++j) {
        for (i = 0; i < n; ++i) {
            xd[i].r = x[i];
            xd[i].e = (i == j) ? (NW_REAL)1 : (NW_REAL)0;
        }
        st = f(xd, n, yd, m, ud);
        if (st != NW_OK) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return st;
        }
        if (j == 0 && y) {
            for (i = 0; i < m; ++i) {
                y[i] = yd[i].r;
            }
        }
        if (J) {
            for (i = 0; i < m; ++i) {
                J[i * n + j] = yd[i].e;
            }
        }
    }
    if (ws) {
        (void)nw_workspace_rewind(ws, mark);
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_gradient_, NW_SFX)(NW_PASTE2(nw_dual_map_, NW_SFX) f,
                                                   const NW_REAL *x, size_t n,
                                                   NW_REAL *y, NW_REAL *g,
                                                   void *ud, nw_workspace *ws) {
    return NW_PASTE2(nw_jacobian_, NW_SFX)(f, x, n, y, 1, g, ud, ws);
}

NW_INLINE nw_status NW_PASTE2(nw_directional_, NW_SFX)(NW_PASTE2(nw_dual_map_, NW_SFX) f,
                                                      const NW_REAL *x, const NW_REAL *v,
                                                      size_t n, NW_REAL *y, NW_REAL *dy,
                                                      size_t m, void *ud, nw_workspace *ws) {
    nw_workspace_need need;
    nw_status st;
    size_t mark = 0;
    size_t i;
    void *p = NULL;
    NW_DUAL *xd;
    NW_DUAL *yd;

    if (n == 0 && m == 0) {
        return NW_OK;
    }
    if (m == 0) {
        return NW_OK;
    }
    if (!f || (n > 0 && (!x || !v)) || (!y && !dy)) {
        return NW_INVALID_ARGUMENT;
    }

    st = NW_PASTE2(nw_directional_work_, NW_SFX)(n, m, &need);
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
    xd = (NW_DUAL *)p;
    yd = (n == 0) ? (NW_DUAL *)p : xd + n;

    for (i = 0; i < n; ++i) {
        xd[i].r = x[i];
        xd[i].e = v[i];
    }
    st = f((n == 0) ? NULL : xd, n, yd, m, ud);
    if (st == NW_OK) {
        if (y) {
            for (i = 0; i < m; ++i) {
                y[i] = yd[i].r;
            }
        }
        if (dy) {
            for (i = 0; i < m; ++i) {
                dy[i] = yd[i].e;
            }
        }
    }
    if (ws) {
        (void)nw_workspace_rewind(ws, mark);
    }
    return st;
}

NW_INLINE nw_status NW_PASTE2(nw_hessian_, NW_SFX)(NW_PASTE2(nw_hdual_fn_, NW_SFX) f,
                                                  const NW_REAL *x, size_t n,
                                                  NW_REAL *y, NW_REAL *H,
                                                  void *ud, nw_workspace *ws) {
    nw_workspace_need need;
    nw_status st;
    size_t mark = 0;
    size_t i, j, k;
    void *p = NULL;
    NW_HDUAL *xd;
    NW_HDUAL yd;

    if (n == 0) {
        if (!f || (!y && !H)) {
            return (y || H) ? NW_INVALID_ARGUMENT : NW_OK;
        }
        st = f(NULL, 0, &yd, ud);
        if (st == NW_OK && y) {
            *y = yd.r;
        }
        return st;
    }
    if (!f || !x || (!y && !H)) {
        return NW_INVALID_ARGUMENT;
    }

    st = NW_PASTE2(nw_hessian_work_, NW_SFX)(n, &need);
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
    xd = (NW_HDUAL *)p;

    for (i = 0; i < n; ++i) {
        for (j = i; j < n; ++j) {
            for (k = 0; k < n; ++k) {
                xd[k] = NW_PASTE2(NW_HDUAL, _const)(x[k]);
            }
            if (i == j) {
                xd[i] = NW_PASTE2(NW_HDUAL, _var_diag)(x[i]);
            } else {
                xd[i] = NW_PASTE2(NW_HDUAL, _var_e1)(x[i]);
                xd[j] = NW_PASTE2(NW_HDUAL, _var_e2)(x[j]);
            }
            st = f(xd, n, &yd, ud);
            if (st != NW_OK) {
                if (ws) {
                    (void)nw_workspace_rewind(ws, mark);
                }
                return st;
            }
            if (i == 0 && j == 0 && y) {
                *y = yd.r;
            }
            if (H) {
                H[i * n + j] = yd.e12;
                H[j * n + i] = yd.e12;
            }
        }
    }
    if (ws) {
        (void)nw_workspace_rewind(ws, mark);
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_fd_jacobian_, NW_SFX)(NW_PASTE2(nw_real_map_, NW_SFX) f,
                                                      const NW_REAL *x, size_t n,
                                                      NW_REAL *y, size_t m, NW_REAL *J,
                                                      NW_REAL h, void *ud, nw_workspace *ws) {
    nw_workspace_need need;
    nw_status st;
    size_t mark = 0;
    size_t i, j, k;
    void *p = NULL;
    NW_REAL *xp;
    NW_REAL *yp;
    NW_REAL *ym;

    if (n == 0 && m == 0) {
        return NW_OK;
    }
    if (m == 0) {
        return NW_OK;
    }
    if (!f || h == (NW_REAL)0 || (n > 0 && !x) || (!y && !J)) {
        return NW_INVALID_ARGUMENT;
    }

    st = NW_PASTE2(nw_fd_jacobian_work_, NW_SFX)(n, m, &need);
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
    xp = (NW_REAL *)p;
    yp = (n == 0) ? (NW_REAL *)p : xp + n;
    ym = yp + m;

    if (y) {
        st = f(x, n, y, m, ud);
        if (st != NW_OK) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return st;
        }
    }
    if (!J) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return NW_OK;
    }

    if (n == 0) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return NW_OK;
    }

    for (j = 0; j < n; ++j) {
        for (k = 0; k < n; ++k) {
            xp[k] = x[k];
        }
        xp[j] = x[j] + h;
        st = f(xp, n, yp, m, ud);
        if (st != NW_OK) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return st;
        }
        xp[j] = x[j] - h;
        st = f(xp, n, ym, m, ud);
        if (st != NW_OK) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return st;
        }
        for (i = 0; i < m; ++i) {
            J[i * n + j] = (yp[i] - ym[i]) / ((NW_REAL)2 * h);
        }
    }
    if (ws) {
        (void)nw_workspace_rewind(ws, mark);
    }
    return NW_OK;
}

#undef NW_DUAL
#undef NW_HDUAL
#undef NW_DUAL3
#undef NW_REAL
#undef NW_SFX
#undef NW_SQRT
#undef NW_SIN
#undef NW_COS
#undef NW_TAN
#undef NW_EXP
#undef NW_LOG
#undef NW_POW
#undef NW_HYPOT
#undef NW_FABS
