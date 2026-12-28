/*
 * numberwang - ad.h
 * Forward-mode dual numbers, hyper-duals, Jacobians, Hessians,
 * central finite differences, and univariate complex-step (f64).
 * https://github.com/StraylightRunMOO/numberwang.h
 *
 * License: MIT
 *
 * Conventions (D012):
 *   Dual: d = r + e ε with ε² = 0. Hyper-dual (Fike & Alonso):
 *   r + e1 ε1 + e2 ε2 + e12 ε1ε2, ε1² = ε2² = 0, ε1ε2 ≠ 0.
 *   Closed algebra (add, mul, sin, …) returns values. Domain-failing
 *   ops (div, inv, sqrt, log, pow, tan, hypot, dual3_norm) take an
 *   out-pointer and return nw_status.
 *   sqrt r<0 → NW_INVALID_ARGUMENT; log r<=0 → NW_INVALID_ARGUMENT;
 *   div/inv r==0 → NW_NONFINITE; tan at a cosine zero → NW_NONFINITE;
 *   abs at 0 sets dual/hyper-dual perturbation parts to 0.
 *   Maps are explicit scalar-generic callbacks. Arbitrary C is not
 *   automatically differentiable. Reverse mode is later.
 *   Jacobian/Hessian/FD allocate only through caller nw_workspace.
 *   No max-dimension cap. Complex-step is univariate f64, analytic.
 *   STM RK4 lives in ode.h. Taylor / CR3BP stay in Lagrange.
 */

#ifndef NUMBERWANG_AD_H
#define NUMBERWANG_AD_H

#include "scalar.h"
#include "workspace.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NW_REAL float
#define NW_SFX f32
#define NW_SQRT sqrtf
#define NW_SIN sinf
#define NW_COS cosf
#define NW_TAN tanf
#define NW_EXP expf
#define NW_LOG logf
#define NW_POW powf
#define NW_HYPOT hypotf
#define NW_FABS fabsf
#include "detail/ad_gen.h"

#define NW_REAL double
#define NW_SFX f64
#define NW_SQRT sqrt
#define NW_SIN sin
#define NW_COS cos
#define NW_TAN tan
#define NW_EXP exp
#define NW_LOG log
#define NW_POW pow
#define NW_HYPOT hypot
#define NW_FABS fabs
#include "detail/ad_gen.h"

typedef nw_status (*nw_c64_univariate_fn)(nw_c64 z, nw_c64 *y, void *ud);

/*
 * Univariate complex-step derivative of a real-analytic f: R → R
 * lifted to C. Evaluates f(x + i h); y = Re(f), dy = Im(f)/h.
 * h == 0 is NW_INVALID_ARGUMENT. Not valid for functions of z and
 * conjugate(z).
 */
NW_INLINE nw_status nw_cstep_deriv_f64(nw_c64_univariate_fn f, double x, double h,
                                       double *y, double *dy, void *ud) {
    nw_c64 z, w;
    nw_status st;
    if (!f || h == 0.0 || (!y && !dy)) {
        return NW_INVALID_ARGUMENT;
    }
    z = nw_c64_make(x, h);
    st = f(z, &w, ud);
    if (st != NW_OK) {
        return st;
    }
    if (!nw_c64_isfinite(w)) {
        return NW_NONFINITE;
    }
    if (y) {
        *y = w.re;
    }
    if (dy) {
        *dy = w.im / h;
    }
    return NW_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_AD_H */
