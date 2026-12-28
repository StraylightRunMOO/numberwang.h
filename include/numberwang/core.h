/*
 * numberwang - core.h
 * Precision aliases and checked size/offset arithmetic.
 * https://github.com/StraylightRunMOO/numberwang.h
 *
 * License: MIT
 */

#ifndef NUMBERWANG_CORE_H
#define NUMBERWANG_CORE_H

#include "config.h"
#include "status.h"
#include "number_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* c32 / c64: two binary32 / binary64 components, not total bit width. */
typedef mb_complex32 nw_c32;
typedef mb_complex64 nw_c64;
typedef mb_f32 nw_f32;
typedef mb_f64 nw_f64;

NW_INLINE nw_status nw_mul_size(size_t a, size_t b, size_t *out) {
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (a != 0 && b > SIZE_MAX / a) {
        return NW_OVERFLOW;
    }
    *out = a * b;
    return NW_OK;
}

NW_INLINE nw_status nw_add_size(size_t a, size_t b, size_t *out) {
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (b > SIZE_MAX - a) {
        return NW_OVERFLOW;
    }
    *out = a + b;
    return NW_OK;
}

NW_INLINE nw_status nw_size_to_ptrdiff(size_t n, ptrdiff_t *out) {
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (n > (size_t)PTRDIFF_MAX) {
        return NW_OVERFLOW;
    }
    *out = (ptrdiff_t)n;
    return NW_OK;
}

NW_INLINE int nw_is_pow2_size(size_t n) {
    return n != 0 && (n & (n - 1)) == 0;
}

NW_INLINE nw_status nw_align_up_size(size_t n, size_t align, size_t *out) {
    size_t mask;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (!nw_is_pow2_size(align)) {
        return NW_INVALID_ARGUMENT;
    }
    mask = align - 1u;
    if (n > SIZE_MAX - mask) {
        return NW_OVERFLOW;
    }
    *out = (n + mask) & ~mask;
    return NW_OK;
}

NW_INLINE size_t nw_gcd_size(size_t a, size_t b) {
    while (b != 0) {
        size_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

/*
 * Last logical offset origin + (count-1)*stride, compared against n_elem.
 * Nonnegative stride only. count==0 is always in range.
 */
NW_INLINE nw_status nw_span_contains(size_t n_elem, size_t origin, size_t count, ptrdiff_t stride) {
    size_t span;
    size_t last;
    if (stride < 0) {
        return NW_UNSUPPORTED;
    }
    if (count == 0) {
        if (origin > n_elem) {
            return NW_INVALID_ARGUMENT;
        }
        return NW_OK;
    }
    if (origin >= n_elem) {
        return NW_INVALID_ARGUMENT;
    }
    if (count == 1) {
        return NW_OK;
    }
    if ((size_t)stride > SIZE_MAX / (count - 1u)) {
        return NW_OVERFLOW;
    }
    span = (count - 1u) * (size_t)stride;
    if (origin > SIZE_MAX - span) {
        return NW_OVERFLOW;
    }
    last = origin + span;
    if (last >= n_elem) {
        return NW_INVALID_ARGUMENT;
    }
    return NW_OK;
}

NW_INLINE nw_status nw_span_mat(size_t n_elem, size_t origin,
                                size_t rows, size_t cols,
                                ptrdiff_t rs, ptrdiff_t cs) {
    size_t row_span;
    size_t col_span;
    size_t last;
    nw_status st;
    if (rs < 0 || cs < 0) {
        return NW_UNSUPPORTED;
    }
    if (rows == 0 || cols == 0) {
        if (origin > n_elem) {
            return NW_INVALID_ARGUMENT;
        }
        return NW_OK;
    }
    st = nw_span_contains(n_elem, origin, rows, rs);
    if (st != NW_OK) {
        return st;
    }
    st = nw_span_contains(n_elem, origin, cols, cs);
    if (st != NW_OK) {
        return st;
    }
    /* last = origin + (rows-1)*rs + (cols-1)*cs */
    row_span = (rows - 1u) * (size_t)rs;
    col_span = (cols - 1u) * (size_t)cs;
    if (row_span > SIZE_MAX - col_span) {
        return NW_OVERFLOW;
    }
    if (origin > SIZE_MAX - (row_span + col_span)) {
        return NW_OVERFLOW;
    }
    last = origin + row_span + col_span;
    if (last >= n_elem) {
        return NW_INVALID_ARGUMENT;
    }
    return NW_OK;
}

/* Distinct logical indices of a mutable vector must not alias. */
NW_INLINE nw_status nw_writable_vec_ok(size_t n, ptrdiff_t stride) {
    if (stride < 0) {
        return NW_UNSUPPORTED;
    }
    if (n > 1 && stride == 0) {
        return NW_INVALID_ARGUMENT;
    }
    return NW_OK;
}

/*
 * Distinct logical (i,j) of a mutable matrix must not alias.
 * For nonnegative rs, cs: collision iff a nonzero (di,dj) in range
 * satisfies di*rs + dj*cs == 0, i.e. cs/gcd < rows and rs/gcd < cols
 * when both strides are positive.
 */
NW_INLINE nw_status nw_writable_mat_ok(size_t rows, size_t cols, ptrdiff_t rs, ptrdiff_t cs) {
    size_t urs;
    size_t ucs;
    size_t g;
    if (rs < 0 || cs < 0) {
        return NW_UNSUPPORTED;
    }
    if (rows <= 1 || cols <= 1) {
        if (rows > 1 && rs == 0) {
            return NW_INVALID_ARGUMENT;
        }
        if (cols > 1 && cs == 0) {
            return NW_INVALID_ARGUMENT;
        }
        return NW_OK;
    }
    if (rs == 0 || cs == 0) {
        return NW_INVALID_ARGUMENT;
    }
    urs = (size_t)rs;
    ucs = (size_t)cs;
    g = nw_gcd_size(urs, ucs);
    if (ucs / g < rows && urs / g < cols) {
        return NW_INVALID_ARGUMENT;
    }
    return NW_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_CORE_H */
