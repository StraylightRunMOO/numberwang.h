/*
 * numberwang - optim.h
 * Gradient descent, L-BFGS, and Levenberg–Marquardt. f32 and f64.
 * https://github.com/StraylightRunMOO/numberwang.h
 *
 * License: MIT
 *
 * Conventions (D015):
 *   Callbacks return nw_status. Caller workspace. No dimension cap.
 *   n == 0 is a successful no-op (callbacks may be NULL).
 *   Each accepted step commits a finite theta. Rejected trials do not.
 *   Iteration cap or failed line search is NW_NO_CONVERGENCE and leaves
 *   the last accepted iterate. Nonfinite values are NW_NONFINITE.
 *   L-BFGS uses Armijo backtracking; a non-descent direction is
 *   NW_NUMERICAL_BREAKDOWN. LM solves (JᵀJ + λI) δ = −Jᵀr by Cholesky.
 *   Jacobian is row-major m × n, J[i*n + j] = ∂r_i/∂θ_j.
 */

#ifndef NUMBERWANG_OPTIM_H
#define NUMBERWANG_OPTIM_H

#include "linalg.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NW_OPTIM_LM_MAX_INNER 16u

typedef struct {
    size_t n_iter;
    size_t n_eval;
    double loss;
    double grad_norm;
} nw_optim_stats;

NW_INLINE void nw_optim_stats_clear(nw_optim_stats *s) {
    if (s) {
        s->n_iter = 0;
        s->n_eval = 0;
        s->loss = 0.0;
        s->grad_norm = 0.0;
    }
}

#define NW_REAL float
#define NW_SFX f32
#define NW_ZERO ((float)0)
#define NW_ONE ((float)1)
#include "detail/optim_gen.h"

#define NW_REAL double
#define NW_SFX f64
#define NW_ZERO ((double)0)
#define NW_ONE ((double)1)
#include "detail/optim_gen.h"

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_OPTIM_H */
