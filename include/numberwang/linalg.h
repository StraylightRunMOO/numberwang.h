/*
 * numberwang - linalg.h
 * Dense factorizations on strided views. No hidden allocation.
 * https://github.com/StraylightRunMOO/numberwang.h
 *
 * License: MIT
 *
 * Cholesky reads the specified triangle of A before each write to L, so
 * in-place L==A is valid (R01). QR stores compact Householder reflectors
 * below the diagonal plus tau; it does not replace them with Q (R05).
 * Least squares uses QR, not normal equations (R14). SVD is one-sided
 * Jacobi on the columns of A, not an A^T A eigensolve (R13). Singular
 * values are stored as real (imaginary part 0 on c32/c64).
 *
 * Numerical failure may leave the factored matrix partially overwritten.
 * Validation failure leaves outputs unchanged where practical.
 *
 * Optional official LAPACKE (NUMBERWANG_LAPACK, D018) may dispatch
 * Cholesky. LU / QR / SVD / lstsq stay on the scalar path.
 */

#ifndef NUMBERWANG_LINALG_H
#define NUMBERWANG_LINALG_H

#include "blas.h"
#include "workspace.h"

#if NW_LAPACK_BACKEND == NW_LAPACK_LAPACK && !defined(NW_HAVE_LAPACK)
#  error "NW_LAPACK_BACKEND=NW_LAPACK_LAPACK requires NUMBERWANG_LAPACK (NW_HAVE_LAPACK)"
#endif

#ifdef __cplusplus
extern "C" {
#endif

#ifdef NW_HAVE_LAPACK
#  include "detail/linalg_lapack.h"
#endif

typedef struct {
    size_t rank;
    size_t n_iter;
} nw_factor_stats;

NW_INLINE void nw_factor_stats_clear(nw_factor_stats *s) {
    if (s) {
        s->rank = 0;
        s->n_iter = 0;
    }
}

#define NW_SCALAR float
#define NW_REAL float
#define NW_SFX f32
#define NW_IS_COMPLEX 0
#define NW_ADD(a, b) ((a) + (b))
#define NW_SUB(a, b) ((a) - (b))
#define NW_MUL(a, b) ((a) * (b))
#define NW_DIV(a, b) ((a) / (b))
#define NW_CONJ(a) (a)
#define NW_NEG(a) (-(a))
#define NW_ZERO ((float)0)
#define NW_ONE ((float)1)
#define NW_IS_ZERO(a) ((a) == (float)0)
#define NW_IS_FINITE(a) (isfinite(a))
#define NW_ABS_REAL(a) nw_abs_f32(a)
#define NW_ABS(a) nw_abs_f32(a)
#define NW_SQRT_REAL sqrtf
#define NW_HYPOT nw_hypot_f32
#define NW_FROM_REAL(r) (r)
#define NW_REAL_OF(a) (a)
#define NW_EPS FLT_EPSILON
#define NW_NREALS 1
#ifdef NW_HAVE_LAPACK
#  define NW_LAPACKE_POTRF spotrf
#  define NW_LAPACKE_POTRS spotrs
#  define NW_LAPACK_CAST(p) (p)
#  define NW_LAPACK_CCAST(p) (p)
#endif
#include "detail/linalg_gen.h"

#define NW_SCALAR double
#define NW_REAL double
#define NW_SFX f64
#define NW_IS_COMPLEX 0
#define NW_ADD(a, b) ((a) + (b))
#define NW_SUB(a, b) ((a) - (b))
#define NW_MUL(a, b) ((a) * (b))
#define NW_DIV(a, b) ((a) / (b))
#define NW_CONJ(a) (a)
#define NW_NEG(a) (-(a))
#define NW_ZERO ((double)0)
#define NW_ONE ((double)1)
#define NW_IS_ZERO(a) ((a) == (double)0)
#define NW_IS_FINITE(a) (isfinite(a))
#define NW_ABS_REAL(a) nw_abs_f64(a)
#define NW_ABS(a) nw_abs_f64(a)
#define NW_SQRT_REAL sqrt
#define NW_HYPOT nw_hypot_f64
#define NW_FROM_REAL(r) (r)
#define NW_REAL_OF(a) (a)
#define NW_EPS DBL_EPSILON
#define NW_NREALS 1
#ifdef NW_HAVE_LAPACK
#  define NW_LAPACKE_POTRF dpotrf
#  define NW_LAPACKE_POTRS dpotrs
#  define NW_LAPACK_CAST(p) (p)
#  define NW_LAPACK_CCAST(p) (p)
#endif
#include "detail/linalg_gen.h"

#define NW_SCALAR nw_c32
#define NW_REAL float
#define NW_SFX c32
#define NW_IS_COMPLEX 1
#define NW_ADD(a, b) nw_c32_add((a), (b))
#define NW_SUB(a, b) nw_c32_sub((a), (b))
#define NW_MUL(a, b) nw_c32_mul((a), (b))
#define NW_DIV(a, b) nw_c32_div((a), (b))
#define NW_CONJ(a) nw_c32_conj(a)
#define NW_NEG(a) nw_c32_neg(a)
#define NW_ZERO nw_c32_zero()
#define NW_ONE nw_c32_one()
#define NW_IS_ZERO(a) nw_c32_is_zero(a)
#define NW_IS_FINITE(a) nw_c32_isfinite(a)
#define NW_ABS_REAL(a) nw_abs_f32(a)
#define NW_ABS(a) nw_c32_abs(a)
#define NW_SQRT_REAL sqrtf
#define NW_HYPOT nw_hypot_f32
#define NW_FROM_REAL(r) nw_c32_from_real(r)
#define NW_REAL_OF(a) ((a).re)
#define NW_EPS FLT_EPSILON
#define NW_NREALS 2
#ifdef NW_HAVE_LAPACK
#  define NW_LAPACKE_POTRF cpotrf
#  define NW_LAPACKE_POTRS cpotrs
#  define NW_LAPACK_CTYPE lapack_complex_float
#  define NW_LAPACK_CAST(p) ((lapack_complex_float *)(void *)(p))
#  define NW_LAPACK_CCAST(p) ((const lapack_complex_float *)(const void *)(p))
#endif
#include "detail/linalg_gen.h"

#define NW_SCALAR nw_c64
#define NW_REAL double
#define NW_SFX c64
#define NW_IS_COMPLEX 1
#define NW_ADD(a, b) nw_c64_add((a), (b))
#define NW_SUB(a, b) nw_c64_sub((a), (b))
#define NW_MUL(a, b) nw_c64_mul((a), (b))
#define NW_DIV(a, b) nw_c64_div((a), (b))
#define NW_CONJ(a) nw_c64_conj(a)
#define NW_NEG(a) nw_c64_neg(a)
#define NW_ZERO nw_c64_zero()
#define NW_ONE nw_c64_one()
#define NW_IS_ZERO(a) nw_c64_is_zero(a)
#define NW_IS_FINITE(a) nw_c64_isfinite(a)
#define NW_ABS_REAL(a) nw_abs_f64(a)
#define NW_ABS(a) nw_c64_abs(a)
#define NW_SQRT_REAL sqrt
#define NW_HYPOT nw_hypot_f64
#define NW_FROM_REAL(r) nw_c64_from_real(r)
#define NW_REAL_OF(a) ((a).re)
#define NW_EPS DBL_EPSILON
#define NW_NREALS 2
#ifdef NW_HAVE_LAPACK
#  define NW_LAPACKE_POTRF zpotrf
#  define NW_LAPACKE_POTRS zpotrs
#  define NW_LAPACK_CTYPE lapack_complex_double
#  define NW_LAPACK_CAST(p) ((lapack_complex_double *)(void *)(p))
#  define NW_LAPACK_CCAST(p) ((const lapack_complex_double *)(const void *)(p))
#endif
#include "detail/linalg_gen.h"

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_LINALG_H */
