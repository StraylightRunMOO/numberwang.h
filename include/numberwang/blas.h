/*
 * numberwang - blas.h
 * BLAS 1/2/3 on strided views. Scalar C11 is the semantic reference.
 * AUTO dispatch (D016/D025/D027/D028): optional CBLAS (size cutoffs;
 * GEMM also skips min(m,n) < NW_CBLAS_GEMM_SKINNY when ISA can take
 * the call), then ISA, then scalar. NW_BLAS_ISA never calls CBLAS.
 * Strict CBLAS skips size cutoffs.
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
 *
 * Packing scratch (D020/D027/D028): nw_pack_mat_* / nw_pack_vec_* /
 * nw_gemm_packed_* / nw_gemv_packed_* copy strided views into
 * caller-owned workspace so CBLAS/ISA can run. Const sources yield
 * const views (nw_cmat_borrow_packed_* / nw_pack_cmat_copy_* /
 * nw_pack_mat_into_*). Packed GEMV/GEMM honor alpha==0 / beta==0
 * before packing. Existing nw_gemm_* / nw_gemv_* do not pack.
 */

#ifndef NUMBERWANG_BLAS_H
#define NUMBERWANG_BLAS_H

#include "view.h"
#include "workspace.h"
#include "scalar.h"
#include "backend.h"
#include "op.h"
#include "detail/isa.h"

#if NW_BLAS_BACKEND == NW_BLAS_CBLAS && !defined(NW_HAVE_CBLAS)
#  error "NW_BLAS_BACKEND=NW_BLAS_CBLAS requires NUMBERWANG_CBLAS (NW_HAVE_CBLAS)"
#endif

#ifdef __cplusplus
extern "C" {
#endif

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
