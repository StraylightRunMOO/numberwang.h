/*
 * numberwang - ode.h
 * Generic first-order ODE steps, second-order mechanics steps,
 * and dual-lifted STM RK4. No hidden allocation, no dimension cap.
 * https://github.com/StraylightRunMOO/numberwang.h
 *
 * License: MIT
 *
 * Conventions (D013):
 *   dy/dt = f(t, y). RHS and acc callbacks return nw_status.
 *   Single steps commit y only after every stage succeeds and the
 *   candidate is finite. dt == 0 or n == 0 is a successful no-op
 *   (f may be NULL). Negative dt integrates backward.
 *   Kick / drift / frozen-acc Verlet are in-place on (x, v, a).
 *   Velocity Verlet evaluates acc at the new position.
 *   STM RK4 advances y and Phi (row-major n×n, Φ_ij = ∂y_i/∂y0_j)
 *   together. No LG_STM_MAX_DIM cap. Kepler, splitting, DOP853,
 *   CR3BP, and Taylor jets stay in Lagrange.
 */

#ifndef NUMBERWANG_ODE_H
#define NUMBERWANG_ODE_H

#include "ad.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    size_t n_steps;
    size_t n_rhs;
} nw_ode_stats;

NW_INLINE void nw_ode_stats_clear(nw_ode_stats *s) {
    if (s) {
        s->n_steps = 0;
        s->n_rhs = 0;
    }
}

#define NW_REAL float
#define NW_SFX f32
#include "detail/ode_gen.h"

#define NW_REAL double
#define NW_SFX f64
#include "detail/ode_gen.h"

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_ODE_H */
