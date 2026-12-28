/*
 * Included repeatedly from blas.h.
 * Requires NW_SCALAR, NW_REAL, NW_SFX, NW_IS_COMPLEX, and the NW_ADD/... macros.
 */

#ifndef NW_SCALAR
#  error "NW_SCALAR must be defined before including blas_gen.h"
#endif
#ifndef NW_SFX
#  error "NW_SFX must be defined before including blas_gen.h"
#endif

#define NW_VEC  NW_PASTE2(nw_vec_, NW_SFX)
#define NW_CVEC NW_PASTE2(nw_cvec_, NW_SFX)
#define NW_MAT  NW_PASTE2(nw_mat_, NW_SFX)
#define NW_CMAT NW_PASTE2(nw_cmat_, NW_SFX)

#define NW_VGET(v, i) ((v).data[(size_t)(i) * (size_t)(v).stride])
#define NW_MGET(a, i, j) ((a).data[(size_t)(i) * (size_t)(a).rs + (size_t)(j) * (size_t)(a).cs])

NW_INLINE nw_status NW_PASTE2(nw_cvec_check_, NW_SFX)(NW_CVEC v) {
    if (v.stride < 0) {
        return NW_UNSUPPORTED;
    }
    if (v.n > 0 && v.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_vec_check_, NW_SFX)(NW_VEC v) {
    nw_status st = nw_writable_vec_ok(v.n, v.stride);
    if (st != NW_OK) {
        return st;
    }
    if (v.n > 0 && v.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_cmat_check_, NW_SFX)(NW_CMAT a) {
    if (a.rs < 0 || a.cs < 0) {
        return NW_UNSUPPORTED;
    }
    if ((a.rows > 0 && a.cols > 0) && a.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_mat_check_, NW_SFX)(NW_MAT a) {
    nw_status st = nw_writable_mat_ok(a.rows, a.cols, a.rs, a.cs);
    if (st != NW_OK) {
        return st;
    }
    if ((a.rows > 0 && a.cols > 0) && a.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    return NW_OK;
}

NW_INLINE int NW_PASTE2(nw_cvec_same_, NW_SFX)(NW_CVEC a, NW_CVEC b) {
    return a.data == b.data && a.n == b.n && a.stride == b.stride;
}

NW_INLINE int NW_PASTE2(nw_cvec_overlap_, NW_SFX)(NW_CVEC a, NW_CVEC b) {
    return nw_strided_overlap(a.data, a.n, a.stride, b.data, b.n, b.stride, sizeof(NW_SCALAR));
}

NW_INLINE int NW_PASTE2(nw_cmat_span_overlap_, NW_SFX)(NW_CMAT a, NW_CMAT b) {
    return nw_rect_span_overlap(a.data, a.rows, a.cols, a.rs, a.cs,
                                b.data, b.rows, b.cols, b.rs, b.cs,
                                sizeof(NW_SCALAR));
}

NW_INLINE int NW_PASTE2(nw_cmat_cvec_span_overlap_, NW_SFX)(NW_CMAT a, NW_CVEC v) {
    return nw_rect_span_overlap(a.data, a.rows, a.cols, a.rs, a.cs,
                                v.data, v.n, (size_t)1, v.stride, (ptrdiff_t)0,
                                sizeof(NW_SCALAR));
}

NW_INLINE nw_status NW_PASTE2(nw_cmat_effective_, NW_SFX)(NW_CMAT a, nw_trans t,
                                                          NW_CMAT *out, int *conj) {
    if (!out || !conj) {
        return NW_INVALID_ARGUMENT;
    }
    if (!nw_trans_valid(t)) {
        return NW_INVALID_ARGUMENT;
    }
    *conj = 0;
    if (t == NW_NO_TRANS) {
        *out = a;
        return NW_OK;
    }
    out->data = a.data;
    out->rows = a.cols;
    out->cols = a.rows;
    out->rs = a.cs;
    out->cs = a.rs;
#if NW_IS_COMPLEX
    if (t == NW_CONJ_TRANS) {
        *conj = 1;
    }
#else
    (void)t;
#endif
    return NW_OK;
}

NW_INLINE NW_SCALAR NW_PASTE2(nw_load_conj_, NW_SFX)(NW_SCALAR v, int conj) {
    return conj ? NW_CONJ(v) : v;
}

#include "blas_isa_gen.h"
#include "blas_cblas_gen.h"

NW_INLINE nw_status NW_PASTE2(nw_copy_, NW_SFX)(NW_CVEC x, NW_VEC y) {
    nw_status st;
    NW_CVEC yc;
    size_t i;
    st = NW_PASTE2(nw_cvec_check_, NW_SFX)(x);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_vec_check_, NW_SFX)(y);
    if (st != NW_OK) {
        return st;
    }
    if (x.n != y.n) {
        return NW_INVALID_SHAPE;
    }
    if (x.n == 0) {
        return NW_OK;
    }
    yc.data = y.data;
    yc.n = y.n;
    yc.stride = y.stride;
    if (NW_PASTE2(nw_cvec_same_, NW_SFX)(x, yc)) {
        return NW_OK;
    }
    if (NW_PASTE2(nw_cvec_overlap_, NW_SFX)(x, yc)) {
        return NW_INVALID_ARGUMENT;
    }
    if (x.stride == 1 && y.stride == 1) {
        memcpy(y.data, x.data, x.n * sizeof(NW_SCALAR));
        nw_note_dispatch(NW_BACKEND_SCALAR);
        return NW_OK;
    }
#if defined(NW_HAVE_CBLAS) && (NW_BLAS_BACKEND == NW_BLAS_AUTO || NW_BLAS_BACKEND == NW_BLAS_CBLAS)
    if (NW_PASTE2(nw_copy_try_cblas_, NW_SFX)(x, y)) {
        nw_note_dispatch(NW_BACKEND_CBLAS);
        return NW_OK;
    }
#  if NW_BLAS_BACKEND == NW_BLAS_CBLAS
    return NW_UNSUPPORTED;
#  endif
#endif
    nw_note_dispatch(NW_BACKEND_SCALAR);
    for (i = 0; i < x.n; ++i) {
        NW_VGET(y, i) = NW_VGET(x, i);
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_fill_, NW_SFX)(NW_VEC y, NW_SCALAR alpha) {
    nw_status st;
    size_t i;
    st = NW_PASTE2(nw_vec_check_, NW_SFX)(y);
    if (st != NW_OK) {
        return st;
    }
#if NW_BLAS_BACKEND == NW_BLAS_AUTO || NW_BLAS_BACKEND == NW_BLAS_ISA
    if (NW_PASTE2(nw_fill_try_isa_, NW_SFX)(y, alpha)) {
        nw_note_dispatch(NW_BACKEND_ISA);
        return NW_OK;
    }
#endif
    nw_note_dispatch(NW_BACKEND_SCALAR);
    for (i = 0; i < y.n; ++i) {
        NW_VGET(y, i) = alpha;
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_mat_fill_, NW_SFX)(NW_MAT a, NW_SCALAR alpha) {
    nw_status st;
    size_t i;
    size_t j;
    st = NW_PASTE2(nw_mat_check_, NW_SFX)(a);
    if (st != NW_OK) {
        return st;
    }
    for (i = 0; i < a.rows; ++i) {
        for (j = 0; j < a.cols; ++j) {
            NW_MGET(a, i, j) = alpha;
        }
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_mat_copy_, NW_SFX)(NW_CMAT src, NW_MAT dst) {
    nw_status st;
    NW_CMAT dc;
    size_t i;
    size_t j;
    st = NW_PASTE2(nw_cmat_check_, NW_SFX)(src);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_mat_check_, NW_SFX)(dst);
    if (st != NW_OK) {
        return st;
    }
    if (src.rows != dst.rows || src.cols != dst.cols) {
        return NW_INVALID_SHAPE;
    }
    if (src.rows == 0 || src.cols == 0) {
        return NW_OK;
    }
    dc.data = dst.data;
    dc.rows = dst.rows;
    dc.cols = dst.cols;
    dc.rs = dst.rs;
    dc.cs = dst.cs;
    if (src.data == dst.data && src.rs == dst.rs && src.cs == dst.cs) {
        return NW_OK;
    }
    if (NW_PASTE2(nw_cmat_span_overlap_, NW_SFX)(src, dc)) {
        return NW_INVALID_ARGUMENT;
    }
    for (i = 0; i < src.rows; ++i) {
        for (j = 0; j < src.cols; ++j) {
            NW_MGET(dst, i, j) = NW_MGET(src, i, j);
        }
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_scal_, NW_SFX)(NW_SCALAR alpha, NW_VEC x) {
    nw_status st;
    size_t i;
    st = NW_PASTE2(nw_vec_check_, NW_SFX)(x);
    if (st != NW_OK) {
        return st;
    }
    if (NW_IS_ZERO(alpha)) {
        return NW_PASTE2(nw_fill_, NW_SFX)(x, NW_ZERO);
    }
#if defined(NW_HAVE_CBLAS) && (NW_BLAS_BACKEND == NW_BLAS_AUTO || NW_BLAS_BACKEND == NW_BLAS_CBLAS)
    if (NW_PASTE2(nw_scal_try_cblas_, NW_SFX)(alpha, x)) {
        nw_note_dispatch(NW_BACKEND_CBLAS);
        return NW_OK;
    }
#  if NW_BLAS_BACKEND == NW_BLAS_CBLAS
    return NW_UNSUPPORTED;
#  endif
#endif
#if NW_BLAS_BACKEND == NW_BLAS_AUTO || NW_BLAS_BACKEND == NW_BLAS_ISA
    if (NW_PASTE2(nw_scal_try_isa_, NW_SFX)(alpha, x)) {
        nw_note_dispatch(NW_BACKEND_ISA);
        return NW_OK;
    }
#endif
    nw_note_dispatch(NW_BACKEND_SCALAR);
    for (i = 0; i < x.n; ++i) {
        NW_VGET(x, i) = NW_MUL(alpha, NW_VGET(x, i));
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_axpy_, NW_SFX)(NW_SCALAR alpha, NW_CVEC x, NW_VEC y) {
    nw_status st;
    NW_CVEC yc;
    size_t i;
    st = NW_PASTE2(nw_cvec_check_, NW_SFX)(x);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_vec_check_, NW_SFX)(y);
    if (st != NW_OK) {
        return st;
    }
    if (x.n != y.n) {
        return NW_INVALID_SHAPE;
    }
    if (x.n == 0 || NW_IS_ZERO(alpha)) {
        return NW_OK;
    }
    yc.data = y.data;
    yc.n = y.n;
    yc.stride = y.stride;
    if (!NW_PASTE2(nw_cvec_same_, NW_SFX)(x, yc) &&
        NW_PASTE2(nw_cvec_overlap_, NW_SFX)(x, yc)) {
        return NW_INVALID_ARGUMENT;
    }
#if defined(NW_HAVE_CBLAS) && (NW_BLAS_BACKEND == NW_BLAS_AUTO || NW_BLAS_BACKEND == NW_BLAS_CBLAS)
    if (NW_PASTE2(nw_axpy_try_cblas_, NW_SFX)(alpha, x, y)) {
        nw_note_dispatch(NW_BACKEND_CBLAS);
        return NW_OK;
    }
#  if NW_BLAS_BACKEND == NW_BLAS_CBLAS
    return NW_UNSUPPORTED;
#  endif
#endif
#if NW_BLAS_BACKEND == NW_BLAS_AUTO || NW_BLAS_BACKEND == NW_BLAS_ISA
    if (NW_PASTE2(nw_axpy_try_isa_, NW_SFX)(alpha, x, y)) {
        nw_note_dispatch(NW_BACKEND_ISA);
        return NW_OK;
    }
#endif
    nw_note_dispatch(NW_BACKEND_SCALAR);
    for (i = 0; i < x.n; ++i) {
        NW_VGET(y, i) = NW_ADD(NW_VGET(y, i), NW_MUL(alpha, NW_VGET(x, i)));
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_dotu_, NW_SFX)(NW_CVEC x, NW_CVEC y, NW_SCALAR *out) {
    nw_status st;
    NW_SCALAR acc;
    size_t i;
    st = NW_PASTE2(nw_cvec_check_, NW_SFX)(x);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_cvec_check_, NW_SFX)(y);
    if (st != NW_OK) {
        return st;
    }
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (x.n != y.n) {
        return NW_INVALID_SHAPE;
    }
#if defined(NW_HAVE_CBLAS) && (NW_BLAS_BACKEND == NW_BLAS_AUTO || NW_BLAS_BACKEND == NW_BLAS_CBLAS)
    if (NW_PASTE2(nw_dotu_try_cblas_, NW_SFX)(x, y, out)) {
        nw_note_dispatch(NW_BACKEND_CBLAS);
        return NW_OK;
    }
#  if NW_BLAS_BACKEND == NW_BLAS_CBLAS
    return NW_UNSUPPORTED;
#  endif
#endif
#if NW_BLAS_BACKEND == NW_BLAS_AUTO || NW_BLAS_BACKEND == NW_BLAS_ISA
    if (NW_PASTE2(nw_dotu_try_isa_, NW_SFX)(x, y, out)) {
        nw_note_dispatch(NW_BACKEND_ISA);
        return NW_OK;
    }
#endif
    nw_note_dispatch(NW_BACKEND_SCALAR);
    acc = NW_ZERO;
    for (i = 0; i < x.n; ++i) {
        acc = NW_ADD(acc, NW_MUL(NW_VGET(x, i), NW_VGET(y, i)));
    }
    *out = acc;
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_dotc_, NW_SFX)(NW_CVEC x, NW_CVEC y, NW_SCALAR *out) {
    nw_status st;
    NW_SCALAR acc;
    size_t i;
    st = NW_PASTE2(nw_cvec_check_, NW_SFX)(x);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_cvec_check_, NW_SFX)(y);
    if (st != NW_OK) {
        return st;
    }
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (x.n != y.n) {
        return NW_INVALID_SHAPE;
    }
#if defined(NW_HAVE_CBLAS) && (NW_BLAS_BACKEND == NW_BLAS_AUTO || NW_BLAS_BACKEND == NW_BLAS_CBLAS)
    if (NW_PASTE2(nw_dotc_try_cblas_, NW_SFX)(x, y, out)) {
        nw_note_dispatch(NW_BACKEND_CBLAS);
        return NW_OK;
    }
#  if NW_BLAS_BACKEND == NW_BLAS_CBLAS
    return NW_UNSUPPORTED;
#  endif
#endif
#if !NW_IS_COMPLEX && (NW_BLAS_BACKEND == NW_BLAS_AUTO || NW_BLAS_BACKEND == NW_BLAS_ISA)
    if (NW_PASTE2(nw_dotu_try_isa_, NW_SFX)(x, y, out)) {
        nw_note_dispatch(NW_BACKEND_ISA);
        return NW_OK;
    }
#endif
    nw_note_dispatch(NW_BACKEND_SCALAR);
    acc = NW_ZERO;
    for (i = 0; i < x.n; ++i) {
        acc = NW_ADD(acc, NW_MUL(NW_CONJ(NW_VGET(x, i)), NW_VGET(y, i)));
    }
    *out = acc;
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_dot_, NW_SFX)(NW_CVEC x, NW_CVEC y, NW_SCALAR *out) {
    return NW_PASTE2(nw_dotc_, NW_SFX)(x, y, out);
}

NW_INLINE nw_status NW_PASTE2(nw_nrm2_, NW_SFX)(NW_CVEC x, NW_REAL *out) {
    nw_status st;
    NW_REAL scale;
    NW_REAL ssq;
    size_t i;
    st = NW_PASTE2(nw_cvec_check_, NW_SFX)(x);
    if (st != NW_OK) {
        return st;
    }
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    scale = (NW_REAL)0;
    ssq = (NW_REAL)1;
    for (i = 0; i < x.n; ++i) {
        NW_SCALAR v = NW_VGET(x, i);
        NW_REAL parts[2];
        int p;
        int nparts;
        parts[0] = NW_ABS_REAL(NW_REAL_OF(v));
#if NW_IS_COMPLEX
        parts[1] = NW_ABS_REAL(v.im);
        nparts = 2;
#else
        parts[1] = (NW_REAL)0;
        nparts = 1;
#endif
        for (p = 0; p < nparts; ++p) {
            NW_REAL absxi = parts[p];
            if (absxi == (NW_REAL)0) {
                continue;
            }
            if (scale < absxi) {
                NW_REAL r = scale / absxi;
                ssq = (NW_REAL)1 + ssq * r * r;
                scale = absxi;
            } else {
                NW_REAL r = absxi / scale;
                ssq += r * r;
            }
        }
    }
    *out = scale * NW_SQRT_REAL(ssq);
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_gemv_, NW_SFX)(nw_trans trans, NW_SCALAR alpha, NW_CMAT a,
                                                NW_CVEC x, NW_SCALAR beta, NW_VEC y) {
    nw_status st;
    NW_CMAT aop;
    NW_CVEC yc;
    int conj;
    size_t i;
    size_t k;
    st = NW_PASTE2(nw_cmat_check_, NW_SFX)(a);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_cvec_check_, NW_SFX)(x);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_vec_check_, NW_SFX)(y);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_cmat_effective_, NW_SFX)(a, trans, &aop, &conj);
    if (st != NW_OK) {
        return st;
    }
    if (aop.cols != x.n || aop.rows != y.n) {
        return NW_INVALID_SHAPE;
    }
    yc.data = y.data;
    yc.n = y.n;
    yc.stride = y.stride;
    if (NW_PASTE2(nw_cvec_overlap_, NW_SFX)(x, yc)) {
        return NW_INVALID_ARGUMENT;
    }
    if (NW_PASTE2(nw_cmat_cvec_span_overlap_, NW_SFX)(a, yc)) {
        return NW_INVALID_ARGUMENT;
    }
    if (y.n == 0) {
        return NW_OK;
    }
    if (NW_IS_ZERO(alpha)) {
        if (NW_IS_ZERO(beta)) {
            return NW_PASTE2(nw_fill_, NW_SFX)(y, NW_ZERO);
        }
        return NW_PASTE2(nw_scal_, NW_SFX)(beta, y);
    }
#if defined(NW_HAVE_CBLAS) && (NW_BLAS_BACKEND == NW_BLAS_AUTO || NW_BLAS_BACKEND == NW_BLAS_CBLAS)
    if (NW_PASTE2(nw_gemv_try_cblas_, NW_SFX)(trans, alpha, a, x, beta, y)) {
        nw_note_dispatch(NW_BACKEND_CBLAS);
        return NW_OK;
    }
#  if NW_BLAS_BACKEND == NW_BLAS_CBLAS
    return NW_UNSUPPORTED;
#  endif
#endif
#if NW_BLAS_BACKEND == NW_BLAS_AUTO || NW_BLAS_BACKEND == NW_BLAS_ISA
    if (NW_PASTE2(nw_gemv_try_isa_, NW_SFX)(trans, alpha, a, x, beta, y)) {
        nw_note_dispatch(NW_BACKEND_ISA);
        return NW_OK;
    }
#endif
    nw_note_dispatch(NW_BACKEND_SCALAR);
    for (i = 0; i < aop.rows; ++i) {
        NW_SCALAR acc = NW_ZERO;
        for (k = 0; k < aop.cols; ++k) {
            NW_SCALAR aik = NW_PASTE2(nw_load_conj_, NW_SFX)(NW_MGET(aop, i, k), conj);
            acc = NW_ADD(acc, NW_MUL(aik, NW_VGET(x, k)));
        }
        acc = NW_MUL(alpha, acc);
        if (NW_IS_ZERO(beta)) {
            NW_VGET(y, i) = acc;
        } else {
            NW_VGET(y, i) = NW_ADD(acc, NW_MUL(beta, NW_VGET(y, i)));
        }
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_ger_, NW_SFX)(NW_SCALAR alpha, NW_CVEC x, NW_CVEC y, NW_MAT a) {
    nw_status st;
    NW_CMAT ac;
    size_t i;
    size_t j;
    st = NW_PASTE2(nw_cvec_check_, NW_SFX)(x);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_cvec_check_, NW_SFX)(y);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_mat_check_, NW_SFX)(a);
    if (st != NW_OK) {
        return st;
    }
    if (a.rows != x.n || a.cols != y.n) {
        return NW_INVALID_SHAPE;
    }
    ac.data = a.data;
    ac.rows = a.rows;
    ac.cols = a.cols;
    ac.rs = a.rs;
    ac.cs = a.cs;
    if (NW_PASTE2(nw_cmat_cvec_span_overlap_, NW_SFX)(ac, x) ||
        NW_PASTE2(nw_cmat_cvec_span_overlap_, NW_SFX)(ac, y)) {
        return NW_INVALID_ARGUMENT;
    }
    if (a.rows == 0 || a.cols == 0 || NW_IS_ZERO(alpha)) {
        return NW_OK;
    }
    for (i = 0; i < a.rows; ++i) {
        for (j = 0; j < a.cols; ++j) {
            NW_SCALAR inc = NW_MUL(alpha, NW_MUL(NW_VGET(x, i), NW_VGET(y, j)));
            NW_MGET(a, i, j) = NW_ADD(NW_MGET(a, i, j), inc);
        }
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_gerc_, NW_SFX)(NW_SCALAR alpha, NW_CVEC x, NW_CVEC y, NW_MAT a) {
    nw_status st;
    NW_CMAT ac;
    size_t i;
    size_t j;
    st = NW_PASTE2(nw_cvec_check_, NW_SFX)(x);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_cvec_check_, NW_SFX)(y);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_mat_check_, NW_SFX)(a);
    if (st != NW_OK) {
        return st;
    }
    if (a.rows != x.n || a.cols != y.n) {
        return NW_INVALID_SHAPE;
    }
    ac.data = a.data;
    ac.rows = a.rows;
    ac.cols = a.cols;
    ac.rs = a.rs;
    ac.cs = a.cs;
    if (NW_PASTE2(nw_cmat_cvec_span_overlap_, NW_SFX)(ac, x) ||
        NW_PASTE2(nw_cmat_cvec_span_overlap_, NW_SFX)(ac, y)) {
        return NW_INVALID_ARGUMENT;
    }
    if (a.rows == 0 || a.cols == 0 || NW_IS_ZERO(alpha)) {
        return NW_OK;
    }
    for (i = 0; i < a.rows; ++i) {
        for (j = 0; j < a.cols; ++j) {
            NW_SCALAR inc = NW_MUL(alpha, NW_MUL(NW_VGET(x, i), NW_CONJ(NW_VGET(y, j))));
            NW_MGET(a, i, j) = NW_ADD(NW_MGET(a, i, j), inc);
        }
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_gemm_, NW_SFX)(nw_trans ta, nw_trans tb,
                                                NW_SCALAR alpha, NW_CMAT a, NW_CMAT b,
                                                NW_SCALAR beta, NW_MAT c) {
    nw_status st;
    NW_CMAT aop;
    NW_CMAT bop;
    NW_CMAT cc;
    int ca;
    int cb;
    size_t i;
    size_t j;
    size_t k;
    st = NW_PASTE2(nw_cmat_check_, NW_SFX)(a);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_cmat_check_, NW_SFX)(b);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_mat_check_, NW_SFX)(c);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_cmat_effective_, NW_SFX)(a, ta, &aop, &ca);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_cmat_effective_, NW_SFX)(b, tb, &bop, &cb);
    if (st != NW_OK) {
        return st;
    }
    if (aop.cols != bop.rows || c.rows != aop.rows || c.cols != bop.cols) {
        return NW_INVALID_SHAPE;
    }
    cc.data = c.data;
    cc.rows = c.rows;
    cc.cols = c.cols;
    cc.rs = c.rs;
    cc.cs = c.cs;
    if (NW_PASTE2(nw_cmat_span_overlap_, NW_SFX)(cc, a) ||
        NW_PASTE2(nw_cmat_span_overlap_, NW_SFX)(cc, b)) {
        return NW_INVALID_ARGUMENT;
    }
    if (c.rows == 0 || c.cols == 0) {
        return NW_OK;
    }
    if (NW_IS_ZERO(alpha)) {
        if (NW_IS_ZERO(beta)) {
            return NW_PASTE2(nw_mat_fill_, NW_SFX)(c, NW_ZERO);
        }
        for (i = 0; i < c.rows; ++i) {
            for (j = 0; j < c.cols; ++j) {
                NW_MGET(c, i, j) = NW_MUL(beta, NW_MGET(c, i, j));
            }
        }
        return NW_OK;
    }
#if defined(NW_HAVE_CBLAS) && (NW_BLAS_BACKEND == NW_BLAS_AUTO || NW_BLAS_BACKEND == NW_BLAS_CBLAS)
    if (NW_PASTE2(nw_gemm_try_cblas_, NW_SFX)(ta, tb, alpha, a, b, beta, c)) {
        nw_note_dispatch(NW_BACKEND_CBLAS);
        return NW_OK;
    }
#  if NW_BLAS_BACKEND == NW_BLAS_CBLAS
    return NW_UNSUPPORTED;
#  endif
#endif
#if NW_BLAS_BACKEND == NW_BLAS_AUTO || NW_BLAS_BACKEND == NW_BLAS_ISA
    /* n==1 is GEMV of A. Call ISA GEMV here, not public AUTO gemv
     * (that would CBLAS-take large k) and not from inside the giant
     * GEMM ISA function (register pressure). */
    if (c.cols == 1) {
        NW_CVEC x;
        NW_VEC y;
        if (NW_PASTE2(NW_CMAT, _col)(&bop, 0, &x) == NW_OK &&
            NW_PASTE2(NW_MAT, _col)(&c, 0, &y) == NW_OK &&
            NW_PASTE2(nw_gemv_try_isa_, NW_SFX)(ta, alpha, a, x, beta, y)) {
            nw_note_dispatch(NW_BACKEND_ISA);
            return NW_OK;
        }
    }
    if (NW_PASTE2(nw_gemm_try_isa_, NW_SFX)(ta, tb, alpha, a, b, beta, c)) {
        nw_note_dispatch(NW_BACKEND_ISA);
        return NW_OK;
    }
#endif
    nw_note_dispatch(NW_BACKEND_SCALAR);
    for (i = 0; i < c.rows; ++i) {
        for (j = 0; j < c.cols; ++j) {
            NW_SCALAR acc = NW_ZERO;
            for (k = 0; k < aop.cols; ++k) {
                NW_SCALAR aik = NW_PASTE2(nw_load_conj_, NW_SFX)(NW_MGET(aop, i, k), ca);
                NW_SCALAR bkj = NW_PASTE2(nw_load_conj_, NW_SFX)(NW_MGET(bop, k, j), cb);
                acc = NW_ADD(acc, NW_MUL(aik, bkj));
            }
            acc = NW_MUL(alpha, acc);
            if (NW_IS_ZERO(beta)) {
                NW_MGET(c, i, j) = acc;
            } else {
                NW_MGET(c, i, j) = NW_ADD(acc, NW_MUL(beta, NW_MGET(c, i, j)));
            }
        }
    }
    return NW_OK;
}

#if !NW_IS_COMPLEX
NW_INLINE nw_status NW_PASTE2(nw_symv_, NW_SFX)(nw_uplo uplo, NW_SCALAR alpha, NW_CMAT a,
                                                NW_CVEC x, NW_SCALAR beta, NW_VEC y) {
    nw_status st;
    NW_CVEC yc;
    size_t n;
    size_t i;
    size_t j;
    st = NW_PASTE2(nw_cmat_check_, NW_SFX)(a);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_cvec_check_, NW_SFX)(x);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_vec_check_, NW_SFX)(y);
    if (st != NW_OK) {
        return st;
    }
    if (!nw_uplo_valid(uplo)) {
        return NW_INVALID_ARGUMENT;
    }
    if (a.rows != a.cols) {
        return NW_INVALID_SHAPE;
    }
    n = a.rows;
    if (x.n != n || y.n != n) {
        return NW_INVALID_SHAPE;
    }
    yc.data = y.data;
    yc.n = y.n;
    yc.stride = y.stride;
    if (NW_PASTE2(nw_cvec_overlap_, NW_SFX)(x, yc) ||
        NW_PASTE2(nw_cmat_cvec_span_overlap_, NW_SFX)(a, yc)) {
        return NW_INVALID_ARGUMENT;
    }
    if (n == 0) {
        return NW_OK;
    }
    if (NW_IS_ZERO(alpha)) {
        if (NW_IS_ZERO(beta)) {
            return NW_PASTE2(nw_fill_, NW_SFX)(y, NW_ZERO);
        }
        return NW_PASTE2(nw_scal_, NW_SFX)(beta, y);
    }
    for (i = 0; i < n; ++i) {
        NW_SCALAR acc = NW_MUL(NW_MGET(a, i, i), NW_VGET(x, i));
        if (uplo == NW_UPLO_LOWER) {
            for (j = 0; j < i; ++j) {
                acc = NW_ADD(acc, NW_MUL(NW_MGET(a, i, j), NW_VGET(x, j)));
            }
            for (j = i + 1; j < n; ++j) {
                acc = NW_ADD(acc, NW_MUL(NW_MGET(a, j, i), NW_VGET(x, j)));
            }
        } else {
            for (j = 0; j < i; ++j) {
                acc = NW_ADD(acc, NW_MUL(NW_MGET(a, j, i), NW_VGET(x, j)));
            }
            for (j = i + 1; j < n; ++j) {
                acc = NW_ADD(acc, NW_MUL(NW_MGET(a, i, j), NW_VGET(x, j)));
            }
        }
        acc = NW_MUL(alpha, acc);
        if (NW_IS_ZERO(beta)) {
            NW_VGET(y, i) = acc;
        } else {
            NW_VGET(y, i) = NW_ADD(acc, NW_MUL(beta, NW_VGET(y, i)));
        }
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_syrk_, NW_SFX)(nw_uplo uplo, nw_trans trans, NW_SCALAR alpha,
                                                NW_CMAT a, NW_SCALAR beta, NW_MAT c) {
    nw_status st;
    NW_CMAT cc;
    size_t n;
    size_t kk;
    size_t i;
    size_t j;
    size_t p;
    int no_trans;
    st = NW_PASTE2(nw_cmat_check_, NW_SFX)(a);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_mat_check_, NW_SFX)(c);
    if (st != NW_OK) {
        return st;
    }
    if (!nw_uplo_valid(uplo) || !nw_trans_valid(trans)) {
        return NW_INVALID_ARGUMENT;
    }
    no_trans = (trans == NW_NO_TRANS);
    n = no_trans ? a.rows : a.cols;
    kk = no_trans ? a.cols : a.rows;
    if (c.rows != n || c.cols != n) {
        return NW_INVALID_SHAPE;
    }
    cc.data = c.data;
    cc.rows = c.rows;
    cc.cols = c.cols;
    cc.rs = c.rs;
    cc.cs = c.cs;
    if (NW_PASTE2(nw_cmat_span_overlap_, NW_SFX)(cc, a)) {
        return NW_INVALID_ARGUMENT;
    }
    if (n == 0) {
        return NW_OK;
    }
    for (i = 0; i < n; ++i) {
        size_t j0 = (uplo == NW_UPLO_LOWER) ? 0u : i;
        size_t j1 = (uplo == NW_UPLO_LOWER) ? (i + 1u) : n;
        for (j = j0; j < j1; ++j) {
            NW_SCALAR acc = NW_ZERO;
            if (!NW_IS_ZERO(alpha)) {
                for (p = 0; p < kk; ++p) {
                    NW_SCALAR ai = no_trans ? NW_MGET(a, i, p) : NW_MGET(a, p, i);
                    NW_SCALAR aj = no_trans ? NW_MGET(a, j, p) : NW_MGET(a, p, j);
                    acc = NW_ADD(acc, NW_MUL(ai, aj));
                }
                acc = NW_MUL(alpha, acc);
            }
            if (NW_IS_ZERO(beta)) {
                NW_MGET(c, i, j) = acc;
            } else {
                NW_MGET(c, i, j) = NW_ADD(acc, NW_MUL(beta, NW_MGET(c, i, j)));
            }
        }
    }
    return NW_OK;
}
#endif /* !NW_IS_COMPLEX */

#if NW_IS_COMPLEX
NW_INLINE nw_status NW_PASTE2(nw_hemv_, NW_SFX)(nw_uplo uplo, NW_SCALAR alpha, NW_CMAT a,
                                                NW_CVEC x, NW_SCALAR beta, NW_VEC y) {
    nw_status st;
    NW_CVEC yc;
    size_t n;
    size_t i;
    size_t j;
    st = NW_PASTE2(nw_cmat_check_, NW_SFX)(a);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_cvec_check_, NW_SFX)(x);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_vec_check_, NW_SFX)(y);
    if (st != NW_OK) {
        return st;
    }
    if (!nw_uplo_valid(uplo)) {
        return NW_INVALID_ARGUMENT;
    }
    if (a.rows != a.cols) {
        return NW_INVALID_SHAPE;
    }
    n = a.rows;
    if (x.n != n || y.n != n) {
        return NW_INVALID_SHAPE;
    }
    yc.data = y.data;
    yc.n = y.n;
    yc.stride = y.stride;
    if (NW_PASTE2(nw_cvec_overlap_, NW_SFX)(x, yc) ||
        NW_PASTE2(nw_cmat_cvec_span_overlap_, NW_SFX)(a, yc)) {
        return NW_INVALID_ARGUMENT;
    }
    if (n == 0) {
        return NW_OK;
    }
    if (NW_IS_ZERO(alpha)) {
        if (NW_IS_ZERO(beta)) {
            return NW_PASTE2(nw_fill_, NW_SFX)(y, NW_ZERO);
        }
        return NW_PASTE2(nw_scal_, NW_SFX)(beta, y);
    }
    for (i = 0; i < n; ++i) {
        NW_SCALAR diag = NW_FROM_REAL(NW_REAL_OF(NW_MGET(a, i, i)));
        NW_SCALAR acc = NW_MUL(diag, NW_VGET(x, i));
        if (uplo == NW_UPLO_LOWER) {
            for (j = 0; j < i; ++j) {
                acc = NW_ADD(acc, NW_MUL(NW_MGET(a, i, j), NW_VGET(x, j)));
            }
            for (j = i + 1; j < n; ++j) {
                acc = NW_ADD(acc, NW_MUL(NW_CONJ(NW_MGET(a, j, i)), NW_VGET(x, j)));
            }
        } else {
            for (j = 0; j < i; ++j) {
                acc = NW_ADD(acc, NW_MUL(NW_CONJ(NW_MGET(a, j, i)), NW_VGET(x, j)));
            }
            for (j = i + 1; j < n; ++j) {
                acc = NW_ADD(acc, NW_MUL(NW_MGET(a, i, j), NW_VGET(x, j)));
            }
        }
        acc = NW_MUL(alpha, acc);
        if (NW_IS_ZERO(beta)) {
            NW_VGET(y, i) = acc;
        } else {
            NW_VGET(y, i) = NW_ADD(acc, NW_MUL(beta, NW_VGET(y, i)));
        }
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_herk_, NW_SFX)(nw_uplo uplo, nw_trans trans, NW_REAL alpha,
                                                NW_CMAT a, NW_REAL beta, NW_MAT c) {
    nw_status st;
    NW_CMAT cc;
    size_t n;
    size_t kk;
    size_t i;
    size_t j;
    size_t p;
    int no_trans;
    st = NW_PASTE2(nw_cmat_check_, NW_SFX)(a);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_mat_check_, NW_SFX)(c);
    if (st != NW_OK) {
        return st;
    }
    if (!nw_uplo_valid(uplo)) {
        return NW_INVALID_ARGUMENT;
    }
    if (trans != NW_NO_TRANS && trans != NW_CONJ_TRANS) {
        return NW_INVALID_ARGUMENT;
    }
    no_trans = (trans == NW_NO_TRANS);
    n = no_trans ? a.rows : a.cols;
    kk = no_trans ? a.cols : a.rows;
    if (c.rows != n || c.cols != n) {
        return NW_INVALID_SHAPE;
    }
    cc.data = c.data;
    cc.rows = c.rows;
    cc.cols = c.cols;
    cc.rs = c.rs;
    cc.cs = c.cs;
    if (NW_PASTE2(nw_cmat_span_overlap_, NW_SFX)(cc, a)) {
        return NW_INVALID_ARGUMENT;
    }
    if (n == 0) {
        return NW_OK;
    }
    for (i = 0; i < n; ++i) {
        size_t j0 = (uplo == NW_UPLO_LOWER) ? 0u : i;
        size_t j1 = (uplo == NW_UPLO_LOWER) ? (i + 1u) : n;
        for (j = j0; j < j1; ++j) {
            NW_SCALAR acc = NW_ZERO;
            if (alpha != (NW_REAL)0) {
                for (p = 0; p < kk; ++p) {
                    NW_SCALAR ai;
                    NW_SCALAR aj;
                    if (no_trans) {
                        ai = NW_MGET(a, i, p);
                        aj = NW_CONJ(NW_MGET(a, j, p));
                    } else {
                        ai = NW_CONJ(NW_MGET(a, p, i));
                        aj = NW_MGET(a, p, j);
                    }
                    acc = NW_ADD(acc, NW_MUL(ai, aj));
                }
                acc = NW_MUL(NW_FROM_REAL(alpha), acc);
            }
            if (beta == (NW_REAL)0) {
                if (i == j) {
                    acc = NW_FROM_REAL(NW_REAL_OF(acc));
                }
                NW_MGET(c, i, j) = acc;
            } else {
                NW_SCALAR cv = NW_MGET(c, i, j);
                if (i == j) {
                    cv = NW_FROM_REAL(NW_REAL_OF(cv));
                }
                acc = NW_ADD(acc, NW_MUL(NW_FROM_REAL(beta), cv));
                if (i == j) {
                    acc = NW_FROM_REAL(NW_REAL_OF(acc));
                }
                NW_MGET(c, i, j) = acc;
            }
        }
    }
    return NW_OK;
}
#endif /* NW_IS_COMPLEX */

NW_INLINE nw_status NW_PASTE2(nw_tri_load_, NW_SFX)(NW_CMAT a, nw_uplo uplo, nw_diag diag,
                                                     int conj, size_t i, size_t j,
                                                     NW_SCALAR *out) {
    NW_SCALAR v;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (i == j) {
        if (diag == NW_DIAG_UNIT) {
            *out = NW_ONE;
            return NW_OK;
        }
        v = NW_PASTE2(nw_load_conj_, NW_SFX)(NW_MGET(a, i, i), conj);
        if (!NW_IS_FINITE(v)) {
            return NW_NONFINITE;
        }
        *out = v;
        return NW_OK;
    }
    if (uplo == NW_UPLO_LOWER) {
        if (i < j) {
            *out = NW_ZERO;
            return NW_OK;
        }
    } else {
        if (i > j) {
            *out = NW_ZERO;
            return NW_OK;
        }
    }
    *out = NW_PASTE2(nw_load_conj_, NW_SFX)(NW_MGET(a, i, j), conj);
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_trsm_, NW_SFX)(nw_side side, nw_uplo uplo, nw_trans trans,
                                                nw_diag diag, NW_SCALAR alpha, NW_CMAT a,
                                                NW_MAT b) {
    nw_status st;
    NW_CMAT aeff;
    NW_CMAT bc;
    nw_uplo uplo_eff;
    int conj;
    size_t m;
    size_t n;
    size_t i;
    size_t j;
    size_t k;
    st = NW_PASTE2(nw_cmat_check_, NW_SFX)(a);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_mat_check_, NW_SFX)(b);
    if (st != NW_OK) {
        return st;
    }
    if (!nw_side_valid(side) || !nw_uplo_valid(uplo) || !nw_trans_valid(trans) ||
        !nw_diag_valid(diag)) {
        return NW_INVALID_ARGUMENT;
    }
    if (a.rows != a.cols) {
        return NW_INVALID_SHAPE;
    }
    st = NW_PASTE2(nw_cmat_effective_, NW_SFX)(a, trans, &aeff, &conj);
    if (st != NW_OK) {
        return st;
    }
    uplo_eff = uplo;
    if (trans != NW_NO_TRANS) {
        uplo_eff = (uplo == NW_UPLO_LOWER) ? NW_UPLO_UPPER : NW_UPLO_LOWER;
    }
    m = b.rows;
    n = b.cols;
    if (side == NW_SIDE_LEFT) {
        if (aeff.rows != m) {
            return NW_INVALID_SHAPE;
        }
    } else if (aeff.rows != n) {
        return NW_INVALID_SHAPE;
    }
    bc.data = b.data;
    bc.rows = b.rows;
    bc.cols = b.cols;
    bc.rs = b.rs;
    bc.cs = b.cs;
    if (NW_PASTE2(nw_cmat_span_overlap_, NW_SFX)(bc, a)) {
        return NW_INVALID_ARGUMENT;
    }
    if (m == 0 || n == 0) {
        return NW_OK;
    }
    if (NW_IS_ZERO(alpha)) {
        return NW_PASTE2(nw_mat_fill_, NW_SFX)(b, NW_ZERO);
    }
    if (!NW_IS_ZERO(NW_SUB(alpha, NW_ONE))) {
        for (i = 0; i < m; ++i) {
            for (j = 0; j < n; ++j) {
                NW_MGET(b, i, j) = NW_MUL(alpha, NW_MGET(b, i, j));
            }
        }
    }
    if (side == NW_SIDE_LEFT && uplo_eff == NW_UPLO_LOWER) {
        for (j = 0; j < n; ++j) {
            for (i = 0; i < m; ++i) {
                NW_SCALAR s = NW_MGET(b, i, j);
                NW_SCALAR aii;
                for (k = 0; k < i; ++k) {
                    NW_SCALAR aik;
                    st = NW_PASTE2(nw_tri_load_, NW_SFX)(aeff, uplo_eff, diag, conj, i, k, &aik);
                    if (st != NW_OK) {
                        return st;
                    }
                    s = NW_SUB(s, NW_MUL(aik, NW_MGET(b, k, j)));
                }
                st = NW_PASTE2(nw_tri_load_, NW_SFX)(aeff, uplo_eff, diag, conj, i, i, &aii);
                if (st != NW_OK) {
                    return st;
                }
                if (NW_IS_ZERO(aii)) {
                    return NW_SINGULAR;
                }
                if (diag != NW_DIAG_UNIT) {
                    s = NW_DIV(s, aii);
                }
                NW_MGET(b, i, j) = s;
            }
        }
    } else if (side == NW_SIDE_LEFT && uplo_eff == NW_UPLO_UPPER) {
        for (j = 0; j < n; ++j) {
            i = m;
            while (i-- > 0) {
                NW_SCALAR s = NW_MGET(b, i, j);
                NW_SCALAR aii;
                for (k = i + 1; k < m; ++k) {
                    NW_SCALAR aik;
                    st = NW_PASTE2(nw_tri_load_, NW_SFX)(aeff, uplo_eff, diag, conj, i, k, &aik);
                    if (st != NW_OK) {
                        return st;
                    }
                    s = NW_SUB(s, NW_MUL(aik, NW_MGET(b, k, j)));
                }
                st = NW_PASTE2(nw_tri_load_, NW_SFX)(aeff, uplo_eff, diag, conj, i, i, &aii);
                if (st != NW_OK) {
                    return st;
                }
                if (NW_IS_ZERO(aii)) {
                    return NW_SINGULAR;
                }
                if (diag != NW_DIAG_UNIT) {
                    s = NW_DIV(s, aii);
                }
                NW_MGET(b, i, j) = s;
            }
        }
    } else if (side == NW_SIDE_RIGHT && uplo_eff == NW_UPLO_UPPER) {
        for (j = 0; j < n; ++j) {
            for (i = 0; i < m; ++i) {
                NW_SCALAR s = NW_MGET(b, i, j);
                NW_SCALAR ajj;
                for (k = 0; k < j; ++k) {
                    NW_SCALAR akj;
                    st = NW_PASTE2(nw_tri_load_, NW_SFX)(aeff, uplo_eff, diag, conj, k, j, &akj);
                    if (st != NW_OK) {
                        return st;
                    }
                    s = NW_SUB(s, NW_MUL(NW_MGET(b, i, k), akj));
                }
                st = NW_PASTE2(nw_tri_load_, NW_SFX)(aeff, uplo_eff, diag, conj, j, j, &ajj);
                if (st != NW_OK) {
                    return st;
                }
                if (NW_IS_ZERO(ajj)) {
                    return NW_SINGULAR;
                }
                if (diag != NW_DIAG_UNIT) {
                    s = NW_DIV(s, ajj);
                }
                NW_MGET(b, i, j) = s;
            }
        }
    } else {
        j = n;
        while (j-- > 0) {
            for (i = 0; i < m; ++i) {
                NW_SCALAR s = NW_MGET(b, i, j);
                NW_SCALAR ajj;
                for (k = j + 1; k < n; ++k) {
                    NW_SCALAR akj;
                    st = NW_PASTE2(nw_tri_load_, NW_SFX)(aeff, uplo_eff, diag, conj, k, j, &akj);
                    if (st != NW_OK) {
                        return st;
                    }
                    s = NW_SUB(s, NW_MUL(NW_MGET(b, i, k), akj));
                }
                st = NW_PASTE2(nw_tri_load_, NW_SFX)(aeff, uplo_eff, diag, conj, j, j, &ajj);
                if (st != NW_OK) {
                    return st;
                }
                if (NW_IS_ZERO(ajj)) {
                    return NW_SINGULAR;
                }
                if (diag != NW_DIAG_UNIT) {
                    s = NW_DIV(s, ajj);
                }
                NW_MGET(b, i, j) = s;
            }
        }
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_trsv_, NW_SFX)(nw_uplo uplo, nw_trans trans, nw_diag diag,
                                                NW_CMAT a, NW_VEC x) {
    NW_MAT b;
    nw_status st = NW_PASTE2(nw_vec_check_, NW_SFX)(x);
    if (st != NW_OK) {
        return st;
    }
    b.data = x.data;
    b.rows = x.n;
    b.cols = 1;
    b.rs = x.stride;
    b.cs = 1;
    return NW_PASTE2(nw_trsm_, NW_SFX)(NW_SIDE_LEFT, uplo, trans, diag, NW_ONE, a, b);
}

#include "pack_gen.h"

#undef NW_VGET
#undef NW_MGET
#undef NW_VEC
#undef NW_CVEC
#undef NW_MAT
#undef NW_CMAT
#undef NW_SCALAR
#undef NW_REAL
#undef NW_SFX
#undef NW_IS_COMPLEX
#undef NW_ADD
#undef NW_SUB
#undef NW_MUL
#undef NW_DIV
#undef NW_CONJ
#undef NW_NEG
#undef NW_ZERO
#undef NW_ONE
#undef NW_IS_ZERO
#undef NW_IS_FINITE
#undef NW_ABS_REAL
#undef NW_SQRT_REAL
#undef NW_FROM_REAL
#undef NW_REAL_OF
#undef NW_NREALS
#undef NW_ISA_PREC
#undef NW_CBLAS_AXPY
#undef NW_CBLAS_SCAL
#undef NW_CBLAS_COPY
#undef NW_CBLAS_DOT
#undef NW_CBLAS_DOTU_SUB
#undef NW_CBLAS_DOTC_SUB
#undef NW_CBLAS_GEMV
#undef NW_CBLAS_GEMM
