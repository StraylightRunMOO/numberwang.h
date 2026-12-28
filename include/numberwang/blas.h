/*
 * numberwang - blas.h
 * BLAS 1/2/3 on strided views. Scalar C11 is the semantic reference.
 * AUTO dispatch (D016): optional CBLAS, then ISA, then scalar.
 * No hidden allocation in the scalar/ISA paths. CBLAS may allocate.
 * https://github.com/StraylightRunMOO/numberwang.h
 *
 * License: MIT
 *
 * Aliasing: a writable output may not share logical elements with an input
 * unless the operation documents exact in-place (axpy/scal/copy of the same
 * vector; trsm overwrites B). Partial overlap is NW_INVALID_ARGUMENT.
 * Matrix vs vector/matrix overlap uses a bounding storage span, which may
 * reject padded but logically disjoint views.
 *
 * beta==0 and alpha==0 are exact (both parts zero for complex) and do not
 * read the output. NaN in a beta==0 output is overwritten, not propagated.
 *
 * Real symmetric and complex Hermitian kernels are distinct. Unspecified
 * triangles are never read. Packed triangular storage is not in this header.
 */

#ifndef NUMBERWANG_BLAS_H
#define NUMBERWANG_BLAS_H

#include "view.h"
#include "scalar.h"
#include "backend.h"
#include "detail/isa.h"

#if NW_BLAS_BACKEND == NW_BLAS_CBLAS && !defined(NW_HAVE_CBLAS)
#  error "NW_BLAS_BACKEND=NW_BLAS_CBLAS requires NUMBERWANG_CBLAS (NW_HAVE_CBLAS)"
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    NW_NO_TRANS = 0,
    NW_TRANS = 1,
    NW_CONJ_TRANS = 2
} nw_trans;

typedef enum {
    NW_UPLO_UPPER = 0,
    NW_UPLO_LOWER = 1
} nw_uplo;

typedef enum {
    NW_DIAG_NON_UNIT = 0,
    NW_DIAG_UNIT = 1
} nw_diag;

typedef enum {
    NW_SIDE_LEFT = 0,
    NW_SIDE_RIGHT = 1
} nw_side;

NW_INLINE int nw_trans_valid(nw_trans t) {
    return t == NW_NO_TRANS || t == NW_TRANS || t == NW_CONJ_TRANS;
}

NW_INLINE int nw_uplo_valid(nw_uplo u) {
    return u == NW_UPLO_UPPER || u == NW_UPLO_LOWER;
}

NW_INLINE int nw_diag_valid(nw_diag d) {
    return d == NW_DIAG_NON_UNIT || d == NW_DIAG_UNIT;
}

NW_INLINE int nw_side_valid(nw_side s) {
    return s == NW_SIDE_LEFT || s == NW_SIDE_RIGHT;
}

#ifdef NW_HAVE_CBLAS
#  include "detail/blas_cblas.h"
#endif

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
#define NW_SQRT_REAL sqrtf
#define NW_FROM_REAL(r) (r)
#define NW_REAL_OF(a) (a)
#define NW_NREALS 1
#define NW_ISA_PREC 32
#define NW_CBLAS_AXPY saxpy
#define NW_CBLAS_SCAL sscal
#define NW_CBLAS_COPY scopy
#define NW_CBLAS_DOT sdot
#define NW_CBLAS_DOTU_SUB sdot
#define NW_CBLAS_DOTC_SUB sdot
#define NW_CBLAS_GEMV sgemv
#define NW_CBLAS_GEMM sgemm
#include "detail/blas_gen.h"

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
#define NW_SQRT_REAL sqrt
#define NW_FROM_REAL(r) (r)
#define NW_REAL_OF(a) (a)
#define NW_NREALS 1
#define NW_ISA_PREC 64
#define NW_CBLAS_AXPY daxpy
#define NW_CBLAS_SCAL dscal
#define NW_CBLAS_COPY dcopy
#define NW_CBLAS_DOT ddot
#define NW_CBLAS_DOTU_SUB ddot
#define NW_CBLAS_DOTC_SUB ddot
#define NW_CBLAS_GEMV dgemv
#define NW_CBLAS_GEMM dgemm
#include "detail/blas_gen.h"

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
#define NW_SQRT_REAL sqrtf
#define NW_FROM_REAL(r) nw_c32_from_real(r)
#define NW_REAL_OF(a) ((a).re)
#define NW_NREALS 2
#define NW_ISA_PREC 0
#define NW_CBLAS_AXPY caxpy
#define NW_CBLAS_SCAL cscal
#define NW_CBLAS_COPY ccopy
#define NW_CBLAS_DOTU_SUB cdotu_sub
#define NW_CBLAS_DOTC_SUB cdotc_sub
#define NW_CBLAS_GEMV cgemv
#define NW_CBLAS_GEMM cgemm
#include "detail/blas_gen.h"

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
#define NW_SQRT_REAL sqrt
#define NW_FROM_REAL(r) nw_c64_from_real(r)
#define NW_REAL_OF(a) ((a).re)
#define NW_NREALS 2
#define NW_ISA_PREC 0
#define NW_CBLAS_AXPY zaxpy
#define NW_CBLAS_SCAL zscal
#define NW_CBLAS_COPY zcopy
#define NW_CBLAS_DOTU_SUB zdotu_sub
#define NW_CBLAS_DOTC_SUB zdotc_sub
#define NW_CBLAS_GEMV zgemv
#define NW_CBLAS_GEMM zgemm
#include "detail/blas_gen.h"

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_BLAS_H */
