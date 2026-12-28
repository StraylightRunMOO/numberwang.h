/*
 * numberwang - op.h
 * Transpose, triangle, diagonal, and side enumerations.
 * Shared by BLAS, factorizations, and the CUDA adapter.
 * https://github.com/StraylightRunMOO/numberwang.h
 *
 * License: MIT
 */

#ifndef NUMBERWANG_OP_H
#define NUMBERWANG_OP_H

#include "config.h"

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

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_OP_H */
