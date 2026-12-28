/*
 * Official LAPACKE adapter helpers. Included from linalg.h only when
 * NW_HAVE_LAPACK is defined by CMake (NUMBERWANG_LAPACK). Never
 * hand-declare prototypes. Never mutate provider thread counts.
 */

#ifndef NUMBERWANG_DETAIL_LINALG_LAPACK_H
#define NUMBERWANG_DETAIL_LINALG_LAPACK_H

#ifdef NW_HAVE_LAPACK

#include <lapacke.h>
#ifdef I
#  undef I
#endif

#ifndef NW_LAPACK_MIN
#  define NW_LAPACK_MIN 32u
#endif

NW_INLINE int nw_size_to_lapack_int(size_t n, lapack_int *out) {
    lapack_int v;
    if (!out) {
        return 0;
    }
    v = (lapack_int)n;
    if (v < 0 || (size_t)v != n) {
        return 0;
    }
    *out = v;
    return 1;
}

/* 0 = not LAPACK-contiguous. Else LAPACK_COL_MAJOR or LAPACK_ROW_MAJOR. */
NW_INLINE int nw_mat_lapack_layout(size_t rows, size_t cols,
                                   ptrdiff_t rs, ptrdiff_t cs, lapack_int *ld) {
    size_t need;
    if (!ld) {
        return 0;
    }
    if (rs == (ptrdiff_t)1) {
        need = rows < (size_t)1 ? (size_t)1 : rows;
        if (cs >= (ptrdiff_t)need) {
            size_t v = (cs < (ptrdiff_t)1) ? (size_t)1 : (size_t)cs;
            if (!nw_size_to_lapack_int(v, ld)) {
                return 0;
            }
            return LAPACK_COL_MAJOR;
        }
    }
    if (cs == (ptrdiff_t)1) {
        need = cols < (size_t)1 ? (size_t)1 : cols;
        if (rs >= (ptrdiff_t)need) {
            size_t v = (rs < (ptrdiff_t)1) ? (size_t)1 : (size_t)rs;
            if (!nw_size_to_lapack_int(v, ld)) {
                return 0;
            }
            return LAPACK_ROW_MAJOR;
        }
    }
    return 0;
}

NW_INLINE char nw_uplo_to_lapack(nw_uplo uplo) {
    return (uplo == NW_UPLO_UPPER) ? 'U' : 'L';
}

NW_INLINE nw_status nw_lapack_info_status(lapack_int info) {
    if (info == 0) {
        return NW_OK;
    }
    if (info > 0) {
        return NW_NOT_POSITIVE_DEFINITE;
    }
    if (info == LAPACK_WORK_MEMORY_ERROR || info == LAPACK_TRANSPOSE_MEMORY_ERROR) {
        return NW_BACKEND_FAILED;
    }
    return NW_INVALID_ARGUMENT;
}

#endif /* NW_HAVE_LAPACK */

#endif /* NUMBERWANG_DETAIL_LINALG_LAPACK_H */
