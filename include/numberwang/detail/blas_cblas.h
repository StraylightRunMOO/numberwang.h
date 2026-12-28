/*
 * Official CBLAS adapter helpers (R09). Included from blas.h only when
 * NW_HAVE_CBLAS is defined by CMake (NUMBERWANG_CBLAS). Never hand-declare
 * prototypes. Never mutate OpenBLAS/MKL thread counts.
 */

#ifndef NUMBERWANG_DETAIL_BLAS_CBLAS_H
#define NUMBERWANG_DETAIL_BLAS_CBLAS_H

#ifdef NW_HAVE_CBLAS

#include <cblas.h>

#ifndef NW_CBLAS_VEC_MIN
#  define NW_CBLAS_VEC_MIN 64u
#endif
#ifndef NW_CBLAS_AXPY_MIN
/* AUTO only. 64k CBLAS AXPY lost to NEON on Orin (D024). */
#  define NW_CBLAS_AXPY_MIN 262144u
#endif
#ifndef NW_CBLAS_SCAL_MIN
#  define NW_CBLAS_SCAL_MIN NW_CBLAS_VEC_MIN
#endif
#ifndef NW_CBLAS_COPY_MIN
#  define NW_CBLAS_COPY_MIN NW_CBLAS_VEC_MIN
#endif
#ifndef NW_CBLAS_DOT_MIN
#  define NW_CBLAS_DOT_MIN NW_CBLAS_VEC_MIN
#endif
#ifndef NW_CBLAS_GEMV_MIN
/* AUTO only: min rows*cols. 256×256 NEON GEMV beat OpenBLAS on Orin (D024). */
#  define NW_CBLAS_GEMV_MIN 262144u
#endif
#ifndef NW_CBLAS_GEMM_MIN
/* AUTO only: min dimension whose cube is the flop cutoff. 64×64
 * register-blocked NEON matches OpenBLAS on Orin; 256×256 does not. */
#  define NW_CBLAS_GEMM_MIN 96u
#endif
#ifndef NW_CBLAS_GEMM_SKINNY
/* AUTO only: skip CBLAS when min(m,n) is below the 4-row ISA tile
 * AND an ISA kernel would accept the call (D028). Strict CBLAS still
 * takes these shapes. Complex / no-ISA / non-ISA layouts keep CBLAS. */
#  define NW_CBLAS_GEMM_SKINNY 4u
#endif

NW_INLINE int nw_size_to_blasint(size_t n, blasint *out) {
    blasint v;
    if (!out) {
        return 0;
    }
    v = (blasint)n;
    if (v < 0 || (size_t)v != n) {
        return 0;
    }
    *out = v;
    return 1;
}

NW_INLINE int nw_ptrdiff_to_blasint(ptrdiff_t s, blasint *out) {
    if (s <= 0) {
        return 0;
    }
    return nw_size_to_blasint((size_t)s, out);
}

NW_INLINE CBLAS_TRANSPOSE nw_trans_to_cblas(nw_trans t, int is_complex) {
    if (t == NW_NO_TRANS) {
        return CblasNoTrans;
    }
    if (t == NW_CONJ_TRANS && is_complex) {
        return CblasConjTrans;
    }
    return CblasTrans;
}

#endif /* NW_HAVE_CBLAS */

#endif /* NUMBERWANG_DETAIL_BLAS_CBLAS_H */
