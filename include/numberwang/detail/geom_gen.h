/*
 * Included repeatedly from geom.h.
 * Requires NW_REAL, NW_SFX, NW_SQRT, NW_SIN, NW_COS, NW_ATAN2, NW_ACOS,
 * NW_FABS, NW_EPS, NW_SMALL.
 */

#ifndef NW_REAL
#  error "NW_REAL must be defined before including geom_gen.h"
#endif
#ifndef NW_SFX
#  error "NW_SFX must be defined before including geom_gen.h"
#endif

#define NW_V3   NW_PASTE2(nw_vec3_, NW_SFX)
#define NW_QUAT NW_PASTE2(nw_quat_, NW_SFX)
#define NW_RIGID NW_PASTE2(nw_rigid_, NW_SFX)
#define NW_AABB NW_PASTE2(nw_aabb_, NW_SFX)
#define NW_SPHERE NW_PASTE2(nw_sphere_, NW_SFX)

typedef struct {
    NW_REAL x, y, z;
} NW_V3;

typedef struct {
    NW_REAL x, y, z, w;
} NW_QUAT;

typedef struct {
    NW_V3 t;
    NW_QUAT q;
} NW_RIGID;

typedef struct {
    NW_V3 min, max;
} NW_AABB;

typedef struct {
    NW_V3 c;
    NW_REAL r;
} NW_SPHERE;

#include "geom_isa_gen.h"

NW_INLINE NW_V3 NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _new))(NW_REAL x, NW_REAL y, NW_REAL z) {
    NW_V3 v;
    v.x = x;
    v.y = y;
    v.z = z;
    return v;
}

NW_INLINE NW_V3 NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _zero))(void) {
    return NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _new))((NW_REAL)0, (NW_REAL)0, (NW_REAL)0);
}

NW_INLINE NW_V3 NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _one))(void) {
    return NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _new))((NW_REAL)1, (NW_REAL)1, (NW_REAL)1);
}

NW_INLINE NW_V3 NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _add))(NW_V3 a, NW_V3 b) {
#ifdef NW_GEOM_ISA
    return NW_PASTE2(nw_geom_isa_vec3_add_, NW_SFX)(a, b);
#else
    return NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _new))(a.x + b.x, a.y + b.y, a.z + b.z);
#endif
}

NW_INLINE NW_V3 NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _sub))(NW_V3 a, NW_V3 b) {
#ifdef NW_GEOM_ISA
    return NW_PASTE2(nw_geom_isa_vec3_sub_, NW_SFX)(a, b);
#else
    return NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _new))(a.x - b.x, a.y - b.y, a.z - b.z);
#endif
}

NW_INLINE NW_V3 NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _neg))(NW_V3 a) {
#ifdef NW_GEOM_ISA
    return NW_PASTE2(nw_geom_isa_vec3_neg_, NW_SFX)(a);
#else
    return NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _new))(-a.x, -a.y, -a.z);
#endif
}

NW_INLINE NW_V3 NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _scale))(NW_V3 a, NW_REAL s) {
#ifdef NW_GEOM_ISA
    return NW_PASTE2(nw_geom_isa_vec3_scale_, NW_SFX)(a, s);
#else
    return NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _new))(a.x * s, a.y * s, a.z * s);
#endif
}

NW_INLINE NW_V3 NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _mul))(NW_V3 a, NW_V3 b) {
#ifdef NW_GEOM_ISA
    return NW_PASTE2(nw_geom_isa_vec3_mul_, NW_SFX)(a, b);
#else
    return NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _new))(a.x * b.x, a.y * b.y, a.z * b.z);
#endif
}

NW_INLINE NW_REAL NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _dot))(NW_V3 a, NW_V3 b) {
#ifdef NW_GEOM_ISA
    return NW_PASTE2(nw_geom_isa_vec3_dot_, NW_SFX)(a, b);
#else
    return a.x * b.x + a.y * b.y + a.z * b.z;
#endif
}

NW_INLINE NW_V3 NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _cross))(NW_V3 a, NW_V3 b) {
#ifdef NW_GEOM_ISA
    return NW_PASTE2(nw_geom_isa_vec3_cross_, NW_SFX)(a, b);
#else
    return NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _new))(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x);
#endif
}

NW_INLINE NW_REAL NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _norm_sq))(NW_V3 a) {
    return NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _dot))(a, a);
}

NW_INLINE NW_REAL NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _norm))(NW_V3 a) {
    return NW_SQRT(NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _norm_sq))(a));
}

NW_INLINE int NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _isfinite))(NW_V3 a) {
    return isfinite(a.x) && isfinite(a.y) && isfinite(a.z);
}

NW_INLINE nw_status NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _normalize))(NW_V3 a, NW_V3 *out) {
    NW_REAL n;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (!NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _isfinite))(a)) {
        return NW_NONFINITE;
    }
    n = NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _norm))(a);
    if (n == (NW_REAL)0) {
        return NW_INVALID_ARGUMENT;
    }
    *out = NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _scale))(a, (NW_REAL)1 / n);
    return NW_OK;
}

NW_INLINE NW_V3 NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _lerp))(NW_V3 a, NW_V3 b, NW_REAL t) {
    return NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _add))(
        a, NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _scale))(
            NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _sub))(b, a), t));
}

NW_INLINE NW_V3 NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _min))(NW_V3 a, NW_V3 b) {
#ifdef NW_GEOM_ISA
    return NW_PASTE2(nw_geom_isa_vec3_min_, NW_SFX)(a, b);
#else
    return NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _new))(
        a.x < b.x ? a.x : b.x,
        a.y < b.y ? a.y : b.y,
        a.z < b.z ? a.z : b.z);
#endif
}

NW_INLINE NW_V3 NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _max))(NW_V3 a, NW_V3 b) {
#ifdef NW_GEOM_ISA
    return NW_PASTE2(nw_geom_isa_vec3_max_, NW_SFX)(a, b);
#else
    return NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _new))(
        a.x > b.x ? a.x : b.x,
        a.y > b.y ? a.y : b.y,
        a.z > b.z ? a.z : b.z);
#endif
}

NW_INLINE NW_QUAT NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _new))(NW_REAL x, NW_REAL y, NW_REAL z, NW_REAL w) {
    NW_QUAT q;
    q.x = x;
    q.y = y;
    q.z = z;
    q.w = w;
    return q;
}

NW_INLINE NW_QUAT NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _identity))(void) {
    return NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _new))((NW_REAL)0, (NW_REAL)0, (NW_REAL)0, (NW_REAL)1);
}

NW_INLINE int NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _isfinite))(NW_QUAT q) {
    return isfinite(q.x) && isfinite(q.y) && isfinite(q.z) && isfinite(q.w);
}

NW_INLINE NW_QUAT NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _mul))(NW_QUAT a, NW_QUAT b) {
#ifdef NW_GEOM_ISA
    return NW_PASTE2(nw_geom_isa_quat_mul_, NW_SFX)(a, b);
#else
    return NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _new))(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
#endif
}

NW_INLINE NW_QUAT NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _conj))(NW_QUAT q) {
#ifdef NW_GEOM_ISA
    return NW_PASTE2(nw_geom_isa_quat_conj_, NW_SFX)(q);
#else
    return NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _new))(-q.x, -q.y, -q.z, q.w);
#endif
}

NW_INLINE NW_QUAT NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _neg))(NW_QUAT q) {
#ifdef NW_GEOM_ISA
    return NW_PASTE2(nw_geom_isa_quat_neg_, NW_SFX)(q);
#else
    return NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _new))(-q.x, -q.y, -q.z, -q.w);
#endif
}

NW_INLINE NW_REAL NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _dot))(NW_QUAT a, NW_QUAT b) {
#ifdef NW_GEOM_ISA
    return NW_PASTE2(nw_geom_isa_quat_dot_, NW_SFX)(a, b);
#else
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
#endif
}

NW_INLINE NW_REAL NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _norm_sq))(NW_QUAT q) {
    return NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _dot))(q, q);
}

NW_INLINE NW_QUAT NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _canonical))(NW_QUAT q) {
    return (q.w < (NW_REAL)0) ? NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _neg))(q) : q;
}

NW_INLINE int NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _same_rotation))(NW_QUAT a, NW_QUAT b, NW_REAL tol) {
    NW_REAL d = NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _dot))(a, b);
    NW_REAL e = (NW_REAL)1 - NW_FABS(d);
    return e <= tol;
}

NW_INLINE nw_status NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _normalize))(NW_QUAT q, NW_QUAT *out) {
    NW_REAL n;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (!NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _isfinite))(q)) {
        return NW_NONFINITE;
    }
    n = NW_SQRT(NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _norm_sq))(q));
    if (n == (NW_REAL)0) {
        return NW_INVALID_ARGUMENT;
    }
    n = (NW_REAL)1 / n;
    *out = NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _new))(q.x * n, q.y * n, q.z * n, q.w * n);
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _inv))(NW_QUAT q, NW_QUAT *out) {
    NW_REAL n2;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (!NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _isfinite))(q)) {
        return NW_NONFINITE;
    }
    n2 = NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _norm_sq))(q);
    if (n2 == (NW_REAL)0) {
        return NW_INVALID_ARGUMENT;
    }
    n2 = (NW_REAL)1 / n2;
    *out = NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _new))(-q.x * n2, -q.y * n2, -q.z * n2, q.w * n2);
    return NW_OK;
}

NW_INLINE NW_V3 NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _rotate))(NW_QUAT q, NW_V3 v) {
#ifdef NW_GEOM_ISA
    return NW_PASTE2(nw_geom_isa_quat_rotate_, NW_SFX)(q, v);
#else
    NW_QUAT p = NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _new))(v.x, v.y, v.z, (NW_REAL)0);
    NW_QUAT r = NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _mul))(
        NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _mul))(q, p),
        NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _conj))(q));
    return NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _new))(r.x, r.y, r.z);
#endif
}

NW_INLINE nw_status NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _from_axis_angle))(NW_V3 axis, NW_REAL angle,
                                                                            NW_QUAT *out) {
    NW_V3 n;
    NW_REAL h, s;
    nw_status st;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (!NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _isfinite))(axis) || !isfinite(angle)) {
        return NW_NONFINITE;
    }
    if (NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _norm_sq))(axis) == (NW_REAL)0) {
        if (angle == (NW_REAL)0) {
            *out = NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _identity))();
            return NW_OK;
        }
        return NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _normalize))(axis, &n);
    if (st != NW_OK) {
        return st;
    }
    h = angle * (NW_REAL)0.5;
    s = NW_SIN(h);
    *out = NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _new))(n.x * s, n.y * s, n.z * s, NW_COS(h));
    return NW_OK;
}

/* SO(3) exponential: unit quaternion from a rotation vector, ||ω|| = θ. */
NW_INLINE nw_status NW_PASTE2(nw_so3_exp_, NW_SFX)(NW_V3 omega, NW_QUAT *out) {
    NW_REAL theta, half, s, sinc;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (!NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _isfinite))(omega)) {
        return NW_NONFINITE;
    }
    theta = NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _norm))(omega);
    half = theta * (NW_REAL)0.5;
    if (theta < NW_SMALL) {
        sinc = (NW_REAL)0.5 - theta * theta / (NW_REAL)48;
        *out = NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _new))(
            omega.x * sinc, omega.y * sinc, omega.z * sinc, (NW_REAL)1 - theta * theta / (NW_REAL)8);
        return NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _normalize))(*out, out);
    }
    s = NW_SIN(half) / theta;
    *out = NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _new))(
        omega.x * s, omega.y * s, omega.z * s, NW_COS(half));
    return NW_OK;
}

/*
 * Principal logarithm: rotation vector with ||ω|| ≤ π.
 * q and -q map to the same ω. Near π the axis sign is the canonical
 * (w ≥ 0) representative.
 */
NW_INLINE nw_status NW_PASTE2(nw_so3_log_, NW_SFX)(NW_QUAT q, NW_V3 *out) {
    NW_QUAT u;
    NW_REAL n, theta, scale;
    nw_status st;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _normalize))(q, &u);
    if (st != NW_OK) {
        return st;
    }
    u = NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _canonical))(u);
    n = NW_SQRT(u.x * u.x + u.y * u.y + u.z * u.z);
    if (n < NW_SMALL) {
        *out = NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _new))((NW_REAL)2 * u.x, (NW_REAL)2 * u.y, (NW_REAL)2 * u.z);
        return NW_OK;
    }
    theta = (NW_REAL)2 * NW_ATAN2(n, u.w);
    scale = theta / n;
    *out = NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _new))(u.x * scale, u.y * scale, u.z * scale);
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _from_two_vectors))(NW_V3 from, NW_V3 to,
                                                                              NW_QUAT *out) {
    NW_V3 a, b, c, axis;
    NW_REAL d;
    nw_status st;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _normalize))(from, &a);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _normalize))(to, &b);
    if (st != NW_OK) {
        return st;
    }
    d = NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _dot))(a, b);
    if (d > (NW_REAL)1 - (NW_REAL)100 * NW_EPS) {
        *out = NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _identity))();
        return NW_OK;
    }
    if (d < (NW_REAL)-1 + (NW_REAL)100 * NW_EPS) {
        axis = NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _cross))(
            a, NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _new))((NW_REAL)1, (NW_REAL)0, (NW_REAL)0));
        if (NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _norm_sq))(axis) < (NW_REAL)1e-8) {
            axis = NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _cross))(
                a, NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _new))((NW_REAL)0, (NW_REAL)1, (NW_REAL)0));
        }
        return NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _from_axis_angle))(axis, (NW_REAL)NW_PI, out);
    }
    c = NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _cross))(a, b);
    return NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _normalize))(
        NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _new))(c.x, c.y, c.z, (NW_REAL)1 + d), out);
}

NW_INLINE nw_status NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _slerp))(NW_QUAT a, NW_QUAT b, NW_REAL t,
                                                                   NW_QUAT *out) {
    NW_QUAT aa, bb;
    NW_REAL d, th, s, w1, w2;
    nw_status st;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _normalize))(a, &aa);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _normalize))(b, &bb);
    if (st != NW_OK) {
        return st;
    }
    d = NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _dot))(aa, bb);
    if (d < (NW_REAL)0) {
        bb = NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _neg))(bb);
        d = -d;
    }
    if (d > (NW_REAL)0.9995) {
        return NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _normalize))(
            NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _new))(
                aa.x + t * (bb.x - aa.x),
                aa.y + t * (bb.y - aa.y),
                aa.z + t * (bb.z - aa.z),
                aa.w + t * (bb.w - aa.w)),
            out);
    }
    if (d > (NW_REAL)1) {
        d = (NW_REAL)1;
    }
    th = NW_ACOS(d);
    s = NW_SIN(th);
    w1 = NW_SIN(((NW_REAL)1 - t) * th) / s;
    w2 = NW_SIN(t * th) / s;
    *out = NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _new))(
        w1 * aa.x + w2 * bb.x, w1 * aa.y + w2 * bb.y,
        w1 * aa.z + w2 * bb.z, w1 * aa.w + w2 * bb.w);
    return NW_OK;
}

/* Right perturbation: q ⊕ δ = q ⊗ Exp(δ). Body-frame. */
NW_INLINE nw_status NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _plus))(NW_QUAT q, NW_V3 delta, NW_QUAT *out) {
    NW_QUAT dq;
    nw_status st;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(nw_so3_exp_, NW_SFX)(delta, &dq);
    if (st != NW_OK) {
        return st;
    }
    *out = NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _mul))(q, dq);
    return NW_OK;
}

NW_INLINE NW_V3 NW_PASTE2(nw_so3_ljac_apply_, NW_SFX)(NW_V3 omega, NW_V3 v) {
    NW_REAL theta, theta2, a, b;
    NW_V3 w_cross_v, w_cross_w_cross_v;
    theta2 = NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _norm_sq))(omega);
    w_cross_v = NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _cross))(omega, v);
    w_cross_w_cross_v = NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _cross))(omega, w_cross_v);
    if (theta2 < NW_SMALL * NW_SMALL) {
        return NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _add))(
            v, NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _add))(
                NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _scale))(w_cross_v, (NW_REAL)0.5),
                NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _scale))(w_cross_w_cross_v, (NW_REAL)1 / (NW_REAL)6)));
    }
    theta = NW_SQRT(theta2);
    a = ((NW_REAL)1 - NW_COS(theta)) / theta2;
    b = (theta - NW_SIN(theta)) / (theta2 * theta);
    return NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _add))(
        v, NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _add))(
            NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _scale))(w_cross_v, a),
            NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _scale))(w_cross_w_cross_v, b)));
}

NW_INLINE NW_V3 NW_PASTE2(nw_so3_ljac_inv_apply_, NW_SFX)(NW_V3 omega, NW_V3 v) {
    NW_REAL theta, theta2, half, cot, c;
    NW_V3 w_cross_v, w_cross_w_cross_v;
    theta2 = NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _norm_sq))(omega);
    w_cross_v = NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _cross))(omega, v);
    w_cross_w_cross_v = NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _cross))(omega, w_cross_v);
    if (theta2 < NW_SMALL * NW_SMALL) {
        return NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _add))(
            v, NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _add))(
                NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _scale))(w_cross_v, (NW_REAL)-0.5),
                NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _scale))(w_cross_w_cross_v, (NW_REAL)1 / (NW_REAL)12)));
    }
    theta = NW_SQRT(theta2);
    half = theta * (NW_REAL)0.5;
    cot = NW_COS(half) / NW_SIN(half);
    c = ((NW_REAL)1 - half * cot) / theta2;
    return NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _add))(
        v, NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _add))(
            NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _scale))(w_cross_v, (NW_REAL)-0.5),
            NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _scale))(w_cross_w_cross_v, c)));
}

NW_INLINE NW_RIGID NW_PASTE2(nw_rigid_, NW_PASTE2(NW_SFX, _make))(NW_V3 t, NW_QUAT q) {
    NW_RIGID r;
    r.t = t;
    r.q = q;
    return r;
}

NW_INLINE NW_RIGID NW_PASTE2(nw_rigid_, NW_PASTE2(NW_SFX, _identity))(void) {
    return NW_PASTE2(nw_rigid_, NW_PASTE2(NW_SFX, _make))(
        NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _zero))(),
        NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _identity))());
}

NW_INLINE NW_V3 NW_PASTE2(nw_rigid_, NW_PASTE2(NW_SFX, _transform_point))(NW_RIGID a, NW_V3 p) {
    return NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _add))(
        NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _rotate))(a.q, p), a.t);
}

NW_INLINE NW_V3 NW_PASTE2(nw_rigid_, NW_PASTE2(NW_SFX, _transform_vector))(NW_RIGID a, NW_V3 v) {
    return NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _rotate))(a.q, v);
}

NW_INLINE NW_RIGID NW_PASTE2(nw_rigid_, NW_PASTE2(NW_SFX, _mul))(NW_RIGID a, NW_RIGID b) {
    NW_RIGID r;
    r.q = NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _mul))(a.q, b.q);
    r.t = NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _add))(
        NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _rotate))(a.q, b.t), a.t);
    return r;
}

NW_INLINE NW_RIGID NW_PASTE2(nw_rigid_, NW_PASTE2(NW_SFX, _inverse))(NW_RIGID a) {
    NW_RIGID r;
    r.q = NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _conj))(a.q);
    r.t = NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _neg))(
        NW_PASTE2(nw_quat_, NW_PASTE2(NW_SFX, _rotate))(r.q, a.t));
    return r;
}

/* SE(3) exp: T = (Exp(ω), J_l(ω) v). Twist is (omega, v). */
NW_INLINE nw_status NW_PASTE2(nw_se3_exp_, NW_SFX)(NW_V3 omega, NW_V3 v, NW_RIGID *out) {
    nw_status st;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (!NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _isfinite))(v)) {
        return NW_NONFINITE;
    }
    st = NW_PASTE2(nw_so3_exp_, NW_SFX)(omega, &out->q);
    if (st != NW_OK) {
        return st;
    }
    out->t = NW_PASTE2(nw_so3_ljac_apply_, NW_SFX)(omega, v);
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_se3_log_, NW_SFX)(NW_RIGID a, NW_V3 *omega, NW_V3 *v) {
    nw_status st;
    NW_V3 w;
    if (!omega || !v) {
        return NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(nw_so3_log_, NW_SFX)(a.q, &w);
    if (st != NW_OK) {
        return st;
    }
    *omega = w;
    *v = NW_PASTE2(nw_so3_ljac_inv_apply_, NW_SFX)(w, a.t);
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_rigid_, NW_PASTE2(NW_SFX, _plus))(NW_RIGID a, NW_V3 omega, NW_V3 vel,
                                                                   NW_RIGID *out) {
    NW_RIGID d;
    nw_status st;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(nw_se3_exp_, NW_SFX)(omega, vel, &d);
    if (st != NW_OK) {
        return st;
    }
    *out = NW_PASTE2(nw_rigid_, NW_PASTE2(NW_SFX, _mul))(a, d);
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_aabb_, NW_PASTE2(NW_SFX, _from_points))(const NW_V3 *pts, size_t n,
                                                                         NW_AABB *out) {
    size_t i;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (n == 0 || !pts) {
        return NW_INVALID_ARGUMENT;
    }
    out->min = pts[0];
    out->max = pts[0];
    for (i = 1; i < n; ++i) {
        if (!NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _isfinite))(pts[i])) {
            return NW_NONFINITE;
        }
        out->min = NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _min))(out->min, pts[i]);
        out->max = NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _max))(out->max, pts[i]);
    }
    return NW_OK;
}

NW_INLINE int NW_PASTE2(nw_aabb_, NW_PASTE2(NW_SFX, _intersects))(NW_AABB a, NW_AABB b) {
    return a.min.x <= b.max.x && a.max.x >= b.min.x
        && a.min.y <= b.max.y && a.max.y >= b.min.y
        && a.min.z <= b.max.z && a.max.z >= b.min.z;
}

NW_INLINE int NW_PASTE2(nw_aabb_, NW_PASTE2(NW_SFX, _contains))(NW_AABB a, NW_V3 p) {
    return p.x >= a.min.x && p.x <= a.max.x
        && p.y >= a.min.y && p.y <= a.max.y
        && p.z >= a.min.z && p.z <= a.max.z;
}

NW_INLINE NW_SPHERE NW_PASTE2(nw_sphere_, NW_PASTE2(NW_SFX, _make))(NW_V3 c, NW_REAL r) {
    NW_SPHERE s;
    s.c = c;
    s.r = r;
    return s;
}

NW_INLINE int NW_PASTE2(nw_sphere_, NW_PASTE2(NW_SFX, _contains))(NW_SPHERE s, NW_V3 p) {
    return NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _norm_sq))(
        NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _sub))(p, s.c)) <= s.r * s.r;
}

NW_INLINE int NW_PASTE2(nw_sphere_, NW_PASTE2(NW_SFX, _intersects))(NW_SPHERE a, NW_SPHERE b) {
    NW_REAL rr = a.r + b.r;
    return NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _norm_sq))(
        NW_PASTE2(nw_vec3_, NW_PASTE2(NW_SFX, _sub))(a.c, b.c)) <= rr * rr;
}

#undef NW_V3
#undef NW_QUAT
#undef NW_RIGID
#undef NW_AABB
#undef NW_SPHERE
#undef NW_REAL
#undef NW_SFX
#undef NW_SQRT
#undef NW_SIN
#undef NW_COS
#undef NW_ATAN2
#undef NW_ACOS
#undef NW_FABS
#undef NW_EPS
#undef NW_SMALL
#ifdef NW_GEOM_ISA
#  undef NW_GEOM_ISA
#endif
#ifdef NW_GEOM_ISA_F64_NEON
#  undef NW_GEOM_ISA_F64_NEON
#endif
#ifdef NW_GEOM_ISA_F64_AVX
#  undef NW_GEOM_ISA_F64_AVX
#endif
#ifdef NW_GEOM_FMA_F32
#  undef NW_GEOM_FMA_F32
#endif
#ifdef NW_GEOM_FMA_F64
#  undef NW_GEOM_FMA_F64
#endif
#ifdef NW_GEOM_PREC
#  undef NW_GEOM_PREC
#endif
