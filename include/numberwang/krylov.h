/*
 * numberwang - krylov.h
 * Matrix-free CG, restarted GMRES, and Krylov expmv. f32 and f64.
 * https://github.com/StraylightRunMOO/numberwang.h
 *
 * License: MIT
 *
 * Conventions (D014):
 *   matvec(x, y, n, ud) computes y = A x. x and y are distinct.
 *   Caller workspace. No dimension cap. n == 0 is a successful no-op.
 *   Iteration cap is NW_NO_CONVERGENCE. CG pᵀAp <= 0 is
 *   NW_NOT_POSITIVE_DEFINITE. GMRES happy breakdown succeeds if the
 *   residual is small, otherwise NW_NUMERICAL_BREAKDOWN.
 *   Dense wrappers apply A via gemv.
 */

#ifndef NUMBERWANG_KRYLOV_H
#define NUMBERWANG_KRYLOV_H

#include "funm.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    size_t n_iter;
    size_t n_matvec;
    double residual;
} nw_krylov_stats;

NW_INLINE void nw_krylov_stats_clear(nw_krylov_stats *s) {
    if (s) {
        s->n_iter = 0;
        s->n_matvec = 0;
        s->residual = 0.0;
    }
}

#define NW_SCALAR float
#define NW_REAL float
#define NW_SFX f32
#define NW_ZERO ((float)0)
#define NW_ONE ((float)1)
#define NW_HYPOT hypotf
#include "detail/krylov_gen.h"

#define NW_SCALAR double
#define NW_REAL double
#define NW_SFX f64
#define NW_ZERO ((double)0)
#define NW_ONE ((double)1)
#define NW_HYPOT hypot
#include "detail/krylov_gen.h"

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_KRYLOV_H */
