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

/* c32 / c64: two binary32 / binary64 components, not total bit width.
 * f16 / bf16 are raw IEEE encodings (uint16), not C arithmetic types. */
typedef sl_complex32 nw_c32;
typedef sl_complex64 nw_c64;
typedef sl_f32 nw_f32;
typedef sl_f64 nw_f64;
typedef sl_f16_bits nw_f16;
typedef sl_bf16_bits nw_bf16;
typedef sl_i8 nw_i8;
typedef sl_u8 nw_u8;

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
    if (rows == 0 || cols == 0) {
        return NW_OK;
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

NW_INLINE int nw_modinv_size(size_t a, size_t m, size_t *inv) {
    int64_t t = 0;
    int64_t nt = 1;
    int64_t r;
    int64_t nr;
    if (!inv) {
        return 0;
    }
    if (m <= 1u) {
        *inv = 0;
        return 1;
    }
    r = (int64_t)m;
    nr = (int64_t)(a % m);
    while (nr != 0) {
        int64_t q = r / nr;
        int64_t tmp = nt;
        nt = t - q * nt;
        t = tmp;
        tmp = nr;
        nr = r - q * nr;
        r = tmp;
    }
    if (r != 1 && r != -1) {
        return 0;
    }
    if (t < 0) {
        t += (int64_t)m;
    }
    *inv = (size_t)t;
    return 1;
}

/*
 * True if some logical element of strided array a aliases some logical
 * element of b. Nonnegative strides. Different alignments relative to
 * elem_size cannot alias. Empty or NULL arrays do not overlap.
 */
NW_INLINE int nw_strided_overlap(const void *a, size_t na, ptrdiff_t sa,
                                 const void *b, size_t nb, ptrdiff_t sb,
                                 size_t elem_size) {
    uintptr_t pa;
    uintptr_t pb;
    intptr_t byte_diff;
    intptr_t d;
    size_t g;
    size_t sa_r;
    size_t sb_r;
    size_t inv;
    size_t i0;
    int64_t d_r;
    int64_t j0;
    int64_t t_lo;
    int64_t t_hi;
    int64_t t_jlo;
    int64_t t_jhi;
    int64_t sa64;
    int64_t prod;

    if (a == NULL || b == NULL || na == 0 || nb == 0 || elem_size == 0) {
        return 0;
    }
    if (sa < 0 || sb < 0) {
        return 1;
    }

    pa = (uintptr_t)a;
    pb = (uintptr_t)b;
    byte_diff = (intptr_t)pa - (intptr_t)pb;
    if ((byte_diff % (intptr_t)elem_size) != 0) {
        return 0;
    }
    d = byte_diff / (intptr_t)elem_size;

    if (sa == 0 && sb == 0) {
        return d == 0;
    }
    if (sa == 0) {
        if ((d % (intptr_t)sb) != 0) {
            return 0;
        }
        {
            intptr_t j = d / (intptr_t)sb;
            return j >= 0 && (size_t)j < nb;
        }
    }
    if (sb == 0) {
        if ((d % (intptr_t)sa) != 0) {
            return 0;
        }
        {
            intptr_t i = (-d) / (intptr_t)sa;
            return i >= 0 && (size_t)i < na;
        }
    }

    g = nw_gcd_size((size_t)sa, (size_t)sb);
    if ((d % (intptr_t)g) != 0) {
        return 0;
    }
    sa_r = (size_t)sa / g;
    sb_r = (size_t)sb / g;
    d_r = d / (intptr_t)g;
    sa64 = (int64_t)sa_r;

    if (sb_r == 1u) {
        /* i in [0, na): j = d_r + i*sa_r in [0, nb) */
        if (sa64 == 0) {
            return d_r >= 0 && (size_t)d_r < nb;
        }
        if (d_r >= 0) {
            t_jlo = 0;
        } else {
            t_jlo = (-d_r + sa64 - 1) / sa64;
        }
        t_jhi = ((int64_t)nb - 1 - d_r) / sa64;
        if (t_jlo < 0) {
            t_jlo = 0;
        }
        if (t_jhi >= (int64_t)na) {
            t_jhi = (int64_t)na - 1;
        }
        return t_jlo <= t_jhi;
    }

    if (!nw_modinv_size(sa_r % sb_r, sb_r, &inv)) {
        return 1;
    }
    {
        int64_t mod = (int64_t)sb_r;
        int64_t nd = -d_r;
        int64_t ndm = nd % mod;
        if (ndm < 0) {
            ndm += mod;
        }
        i0 = ((size_t)ndm * inv) % sb_r;
    }
    if (i0 >= na) {
        return 0;
    }
    if (sa_r != 0 && i0 > (size_t)INT64_MAX / sa_r) {
        return 1;
    }
    prod = (int64_t)i0 * sa64;
    j0 = (d_r + prod) / (int64_t)sb_r;

    t_lo = 0;
    t_hi = ((int64_t)na - 1 - (int64_t)i0) / (int64_t)sb_r;
    if (t_hi < 0) {
        return 0;
    }
    if (sa64 == 0) {
        return j0 >= 0 && j0 < (int64_t)nb;
    }
    if (j0 >= 0) {
        t_jlo = 0;
    } else {
        t_jlo = (-j0 + sa64 - 1) / sa64;
    }
    t_jhi = ((int64_t)nb - 1 - j0) / sa64;
    if (t_lo < t_jlo) {
        t_lo = t_jlo;
    }
    if (t_hi > t_jhi) {
        t_hi = t_jhi;
    }
    return t_lo <= t_hi;
}

/* Bounding storage span of a nonnegative-stride matrix, including padding. */
NW_INLINE int nw_rect_span_overlap(const void *a, size_t a_rows, size_t a_cols,
                                   ptrdiff_t a_rs, ptrdiff_t a_cs,
                                   const void *b, size_t b_rows, size_t b_cols,
                                   ptrdiff_t b_rs, ptrdiff_t b_cs,
                                   size_t elem_size) {
    size_t a_last = 0;
    size_t b_last = 0;
    size_t tmp;
    uintptr_t a0;
    uintptr_t b0;
    uintptr_t a_bytes;
    uintptr_t b_bytes;

    if (a == NULL || b == NULL || elem_size == 0) {
        return 0;
    }
    if (a_rows == 0 || a_cols == 0 || b_rows == 0 || b_cols == 0) {
        return 0;
    }
    if (a_rs < 0 || a_cs < 0 || b_rs < 0 || b_cs < 0) {
        return 1;
    }
    if (nw_mul_size(a_rows - 1u, (size_t)a_rs, &tmp) != NW_OK) {
        return 1;
    }
    a_last = tmp;
    if (nw_mul_size(a_cols - 1u, (size_t)a_cs, &tmp) != NW_OK) {
        return 1;
    }
    if (nw_add_size(a_last, tmp, &a_last) != NW_OK) {
        return 1;
    }
    if (nw_mul_size(b_rows - 1u, (size_t)b_rs, &tmp) != NW_OK) {
        return 1;
    }
    b_last = tmp;
    if (nw_mul_size(b_cols - 1u, (size_t)b_cs, &tmp) != NW_OK) {
        return 1;
    }
    if (nw_add_size(b_last, tmp, &b_last) != NW_OK) {
        return 1;
    }
    if (nw_add_size(a_last, 1u, &tmp) != NW_OK || nw_mul_size(tmp, elem_size, &tmp) != NW_OK) {
        return 1;
    }
    a_bytes = (uintptr_t)tmp;
    if (nw_add_size(b_last, 1u, &tmp) != NW_OK || nw_mul_size(tmp, elem_size, &tmp) != NW_OK) {
        return 1;
    }
    b_bytes = (uintptr_t)tmp;
    a0 = (uintptr_t)a;
    b0 = (uintptr_t)b;
    if (a_bytes > UINTPTR_MAX - a0 || b_bytes > UINTPTR_MAX - b0) {
        return 1;
    }
    return a0 < b0 + b_bytes && b0 < a0 + a_bytes;
}

/*
 * Bounding byte-span overlap with independent element sizes.
 * Used by mixed-precision convert (f16/bf16 vs f32). Negative strides
 * and overflow are treated as overlapping. Empty or NULL do not overlap.
 */
NW_INLINE int nw_rect_byte_span_overlap(const void *a, size_t a_rows, size_t a_cols,
                                        ptrdiff_t a_rs, ptrdiff_t a_cs, size_t a_elem,
                                        const void *b, size_t b_rows, size_t b_cols,
                                        ptrdiff_t b_rs, ptrdiff_t b_cs, size_t b_elem) {
    size_t a_last = 0;
    size_t b_last = 0;
    size_t tmp;
    uintptr_t a0;
    uintptr_t b0;
    uintptr_t a_bytes;
    uintptr_t b_bytes;

    if (a == NULL || b == NULL || a_elem == 0 || b_elem == 0) {
        return 0;
    }
    if (a_rows == 0 || a_cols == 0 || b_rows == 0 || b_cols == 0) {
        return 0;
    }
    if (a_rs < 0 || a_cs < 0 || b_rs < 0 || b_cs < 0) {
        return 1;
    }
    if (nw_mul_size(a_rows - 1u, (size_t)a_rs, &tmp) != NW_OK) {
        return 1;
    }
    a_last = tmp;
    if (nw_mul_size(a_cols - 1u, (size_t)a_cs, &tmp) != NW_OK) {
        return 1;
    }
    if (nw_add_size(a_last, tmp, &a_last) != NW_OK) {
        return 1;
    }
    if (nw_add_size(a_last, 1u, &tmp) != NW_OK || nw_mul_size(tmp, a_elem, &tmp) != NW_OK) {
        return 1;
    }
    a_bytes = (uintptr_t)tmp;
    if (nw_mul_size(b_rows - 1u, (size_t)b_rs, &tmp) != NW_OK) {
        return 1;
    }
    b_last = tmp;
    if (nw_mul_size(b_cols - 1u, (size_t)b_cs, &tmp) != NW_OK) {
        return 1;
    }
    if (nw_add_size(b_last, tmp, &b_last) != NW_OK) {
        return 1;
    }
    if (nw_add_size(b_last, 1u, &tmp) != NW_OK || nw_mul_size(tmp, b_elem, &tmp) != NW_OK) {
        return 1;
    }
    b_bytes = (uintptr_t)tmp;
    a0 = (uintptr_t)a;
    b0 = (uintptr_t)b;
    if (a_bytes > UINTPTR_MAX - a0 || b_bytes > UINTPTR_MAX - b0) {
        return 1;
    }
    return a0 < b0 + b_bytes && b0 < a0 + a_bytes;
}

NW_INLINE int nw_strided_byte_span_overlap(const void *a, size_t na, ptrdiff_t sa, size_t a_elem,
                                           const void *b, size_t nb, ptrdiff_t sb, size_t b_elem) {
    return nw_rect_byte_span_overlap(a, na, na == 0 ? 0 : 1, sa, 0, a_elem,
                                     b, nb, nb == 0 ? 0 : 1, sb, 0, b_elem);
}

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_CORE_H */

