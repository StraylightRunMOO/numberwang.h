/*
 * numberwang - funm.h
 * Dense matrix exponential: Higham scaling-and-squaring Padé.
 * binary32/c32 use degree 5; binary64/c64 use degree 13.
 * https://github.com/StraylightRunMOO/numberwang.h
 *
 * License: MIT
 *
 * Conventions (D014):
 *   Square views only. Caller workspace. A is not modified. F may alias A
 *   exactly (same data and strides); partial overlap is rejected.
 *   ||A||_1 chooses the scaling s. Nonfinite 1-norm is NW_NONFINITE.
 *   Padé denominator singularity is NW_SINGULAR. n == 0 is a no-op.
 *   logm / sqrtm / Schur-Parlett stay later (need eigen).
 */

#ifndef NUMBERWANG_FUNM_H
#define NUMBERWANG_FUNM_H

#include "linalg.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Higham 2005 Table 2.1. Degree 5 for binary32, 13 for binary64.
 * Coefficients are the true Padé c_j (c_0 = 1), not the integer form. */
static const double NW_EXPM_THETA5 = 2.539398330063230e-1;
static const double NW_EXPM_THETA13 = 5.371920351148152;
static const double NW_EXPM_PADE5_C[6] = {
    1.0,
    0.5,
    1.0 / 9.0,
    1.0 / 72.0,
    1.0 / 1008.0,
    1.0 / 30240.0
};
static const double NW_EXPM_PADE13_C[14] = {
    1.0,
    0.5,
    0.12,
    0.018333333333333333,
    0.0019927536231884058,
    1.6304347826086956e-4,
    1.0351966873706004e-5,
    5.175983436853002e-7,
    2.0431513566525007e-8,
    6.306022705717595e-10,
    1.48377004840414e-11,
    2.529153491597966e-13,
    2.810170546219962e-15,
    1.5440497506703087e-17
};

#define NW_SCALAR float
#define NW_REAL float
#define NW_SFX f32
#define NW_EXPM_M 5
#define NW_ADD(a, b) ((a) + (b))
#define NW_SUB(a, b) ((a) - (b))
#define NW_MUL(a, b) ((a) * (b))
#define NW_ZERO ((float)0)
#define NW_ONE ((float)1)
#define NW_FROM_REAL(r) (r)
#define NW_ABS(a) nw_abs_f32(a)
#define NW_LOG2 log2f
#define NW_CEIL ceilf
#include "detail/funm_gen.h"

#define NW_SCALAR double
#define NW_REAL double
#define NW_SFX f64
#define NW_EXPM_M 13
#define NW_ADD(a, b) ((a) + (b))
#define NW_SUB(a, b) ((a) - (b))
#define NW_MUL(a, b) ((a) * (b))
#define NW_ZERO ((double)0)
#define NW_ONE ((double)1)
#define NW_FROM_REAL(r) (r)
#define NW_ABS(a) nw_abs_f64(a)
#define NW_LOG2 log2
#define NW_CEIL ceil
#include "detail/funm_gen.h"

#define NW_SCALAR nw_c32
#define NW_REAL float
#define NW_SFX c32
#define NW_EXPM_M 5
#define NW_ADD(a, b) nw_c32_add((a), (b))
#define NW_SUB(a, b) nw_c32_sub((a), (b))
#define NW_MUL(a, b) nw_c32_mul((a), (b))
#define NW_ZERO nw_c32_zero()
#define NW_ONE nw_c32_one()
#define NW_FROM_REAL(r) nw_c32_from_real(r)
#define NW_ABS(a) nw_c32_abs(a)
#define NW_LOG2 log2f
#define NW_CEIL ceilf
#include "detail/funm_gen.h"

#define NW_SCALAR nw_c64
#define NW_REAL double
#define NW_SFX c64
#define NW_EXPM_M 13
#define NW_ADD(a, b) nw_c64_add((a), (b))
#define NW_SUB(a, b) nw_c64_sub((a), (b))
#define NW_MUL(a, b) nw_c64_mul((a), (b))
#define NW_ZERO nw_c64_zero()
#define NW_ONE nw_c64_one()
#define NW_FROM_REAL(r) nw_c64_from_real(r)
#define NW_ABS(a) nw_c64_abs(a)
#define NW_LOG2 log2
#define NW_CEIL ceil
#include "detail/funm_gen.h"

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_FUNM_H */
