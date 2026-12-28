/*
 * Included repeatedly from view.h.
 * Requires:
 *   NW_SCALAR  element type
 *   NW_SFX     suffix (f32, f64, c32, c64)
 */

#ifndef NW_SCALAR
#  error "NW_SCALAR must be defined before including view_gen.h"
#endif
#ifndef NW_SFX
#  error "NW_SFX must be defined before including view_gen.h"
#endif

#define NW_VEC  NW_PASTE2(nw_vec_, NW_SFX)
#define NW_CVEC NW_PASTE2(nw_cvec_, NW_SFX)
#define NW_MAT  NW_PASTE2(nw_mat_, NW_SFX)
#define NW_CMAT NW_PASTE2(nw_cmat_, NW_SFX)

typedef struct {
    NW_SCALAR *data;
    size_t n;
    ptrdiff_t stride;
} NW_VEC;

typedef struct {
    const NW_SCALAR *data;
    size_t n;
    ptrdiff_t stride;
} NW_CVEC;

typedef struct {
    NW_SCALAR *data;
    size_t rows, cols;
    ptrdiff_t rs, cs;
} NW_MAT;

typedef struct {
    const NW_SCALAR *data;
    size_t rows, cols;
    ptrdiff_t rs, cs;
} NW_CMAT;

NW_INLINE nw_status NW_PASTE2(NW_VEC, _make)(NW_VEC *out,
                                             NW_SCALAR *data, size_t n_elem,
                                             size_t origin, size_t n, ptrdiff_t stride) {
    nw_status st;
    NW_VEC v;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    st = nw_writable_vec_ok(n, stride);
    if (st != NW_OK) {
        return st;
    }
    if (data == NULL) {
        if (n != 0 || n_elem != 0 || origin != 0) {
            return NW_INVALID_ARGUMENT;
        }
        v.data = NULL;
        v.n = 0;
        v.stride = stride < 0 ? 0 : stride;
        *out = v;
        return NW_OK;
    }
    st = nw_span_contains(n_elem, origin, n, stride);
    if (st != NW_OK) {
        return st;
    }
    v.data = data + origin;
    v.n = n;
    v.stride = stride;
    *out = v;
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_CVEC, _make)(NW_CVEC *out,
                                              const NW_SCALAR *data, size_t n_elem,
                                              size_t origin, size_t n, ptrdiff_t stride) {
    nw_status st;
    NW_CVEC v;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (stride < 0) {
        return NW_UNSUPPORTED;
    }
    if (data == NULL) {
        if (n != 0 || n_elem != 0 || origin != 0) {
            return NW_INVALID_ARGUMENT;
        }
        v.data = NULL;
        v.n = 0;
        v.stride = stride;
        *out = v;
        return NW_OK;
    }
    st = nw_span_contains(n_elem, origin, n, stride);
    if (st != NW_OK) {
        return st;
    }
    v.data = data + origin;
    v.n = n;
    v.stride = stride;
    *out = v;
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_VEC, _from_span)(NW_VEC *out, NW_SCALAR *data, size_t n) {
    return NW_PASTE2(NW_VEC, _make)(out, data, n, 0, n, 1);
}

NW_INLINE nw_status NW_PASTE2(NW_CVEC, _from_span)(NW_CVEC *out, const NW_SCALAR *data, size_t n) {
    return NW_PASTE2(NW_CVEC, _make)(out, data, n, 0, n, 1);
}

NW_INLINE NW_CVEC NW_PASTE2(NW_VEC, _as_const)(NW_VEC v) {
    NW_CVEC c;
    c.data = v.data;
    c.n = v.n;
    c.stride = v.stride;
    return c;
}

NW_INLINE NW_SCALAR NW_PASTE2(NW_VEC, _get)(const NW_VEC *v, size_t i) {
    return v->data[(size_t)i * (size_t)v->stride];
}

NW_INLINE NW_SCALAR NW_PASTE2(NW_CVEC, _get)(const NW_CVEC *v, size_t i) {
    return v->data[(size_t)i * (size_t)v->stride];
}

NW_INLINE void NW_PASTE2(NW_VEC, _set)(NW_VEC *v, size_t i, NW_SCALAR x) {
    v->data[(size_t)i * (size_t)v->stride] = x;
}

NW_INLINE nw_status NW_PASTE2(NW_MAT, _make)(NW_MAT *out,
                                             NW_SCALAR *data, size_t n_elem,
                                             size_t origin, size_t rows, size_t cols,
                                             ptrdiff_t rs, ptrdiff_t cs) {
    nw_status st;
    NW_MAT a;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    st = nw_writable_mat_ok(rows, cols, rs, cs);
    if (st != NW_OK) {
        return st;
    }
    if (data == NULL) {
        if ((rows != 0 && cols != 0) || n_elem != 0 || origin != 0) {
            return NW_INVALID_ARGUMENT;
        }
        a.data = NULL;
        a.rows = rows;
        a.cols = cols;
        a.rs = rs < 0 ? 0 : rs;
        a.cs = cs < 0 ? 0 : cs;
        *out = a;
        return NW_OK;
    }
    st = nw_span_mat(n_elem, origin, rows, cols, rs, cs);
    if (st != NW_OK) {
        return st;
    }
    a.data = data + origin;
    a.rows = rows;
    a.cols = cols;
    a.rs = rs;
    a.cs = cs;
    *out = a;
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_CMAT, _make)(NW_CMAT *out,
                                              const NW_SCALAR *data, size_t n_elem,
                                              size_t origin, size_t rows, size_t cols,
                                              ptrdiff_t rs, ptrdiff_t cs) {
    nw_status st;
    NW_CMAT a;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (rs < 0 || cs < 0) {
        return NW_UNSUPPORTED;
    }
    if (data == NULL) {
        if ((rows != 0 && cols != 0) || n_elem != 0 || origin != 0) {
            return NW_INVALID_ARGUMENT;
        }
        a.data = NULL;
        a.rows = rows;
        a.cols = cols;
        a.rs = rs;
        a.cs = cs;
        *out = a;
        return NW_OK;
    }
    st = nw_span_mat(n_elem, origin, rows, cols, rs, cs);
    if (st != NW_OK) {
        return st;
    }
    a.data = data + origin;
    a.rows = rows;
    a.cols = cols;
    a.rs = rs;
    a.cs = cs;
    *out = a;
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_MAT, _from_rowmajor)(NW_MAT *out, NW_SCALAR *data,
                                                      size_t rows, size_t cols) {
    size_t n_elem = 0;
    ptrdiff_t rs = 0;
    nw_status st;
    if (rows != 0 && cols != 0) {
        st = nw_mul_size(rows, cols, &n_elem);
        if (st != NW_OK) {
            return st;
        }
        st = nw_size_to_ptrdiff(cols, &rs);
        if (st != NW_OK) {
            return st;
        }
    }
    return NW_PASTE2(NW_MAT, _make)(out, data, n_elem, 0, rows, cols, rs, 1);
}

NW_INLINE nw_status NW_PASTE2(NW_CMAT, _from_rowmajor)(NW_CMAT *out, const NW_SCALAR *data,
                                                       size_t rows, size_t cols) {
    size_t n_elem = 0;
    ptrdiff_t rs = 0;
    nw_status st;
    if (rows != 0 && cols != 0) {
        st = nw_mul_size(rows, cols, &n_elem);
        if (st != NW_OK) {
            return st;
        }
        st = nw_size_to_ptrdiff(cols, &rs);
        if (st != NW_OK) {
            return st;
        }
    }
    return NW_PASTE2(NW_CMAT, _make)(out, data, n_elem, 0, rows, cols, rs, 1);
}

NW_INLINE nw_status NW_PASTE2(NW_MAT, _from_colmajor)(NW_MAT *out, NW_SCALAR *data,
                                                      size_t rows, size_t cols) {
    size_t n_elem = 0;
    ptrdiff_t cs = 0;
    nw_status st;
    if (rows != 0 && cols != 0) {
        st = nw_mul_size(rows, cols, &n_elem);
        if (st != NW_OK) {
            return st;
        }
        st = nw_size_to_ptrdiff(rows, &cs);
        if (st != NW_OK) {
            return st;
        }
    }
    return NW_PASTE2(NW_MAT, _make)(out, data, n_elem, 0, rows, cols, 1, cs);
}

NW_INLINE nw_status NW_PASTE2(NW_CMAT, _from_colmajor)(NW_CMAT *out, const NW_SCALAR *data,
                                                       size_t rows, size_t cols) {
    size_t n_elem = 0;
    ptrdiff_t cs = 0;
    nw_status st;
    if (rows != 0 && cols != 0) {
        st = nw_mul_size(rows, cols, &n_elem);
        if (st != NW_OK) {
            return st;
        }
        st = nw_size_to_ptrdiff(rows, &cs);
        if (st != NW_OK) {
            return st;
        }
    }
    return NW_PASTE2(NW_CMAT, _make)(out, data, n_elem, 0, rows, cols, 1, cs);
}

NW_INLINE NW_CMAT NW_PASTE2(NW_MAT, _as_const)(NW_MAT a) {
    NW_CMAT c;
    c.data = a.data;
    c.rows = a.rows;
    c.cols = a.cols;
    c.rs = a.rs;
    c.cs = a.cs;
    return c;
}

NW_INLINE nw_status NW_PASTE2(NW_MAT, _transpose)(const NW_MAT *a, NW_MAT *at) {
    NW_MAT t;
    if (!a || !at) {
        return NW_INVALID_ARGUMENT;
    }
    t.data = a->data;
    t.rows = a->cols;
    t.cols = a->rows;
    t.rs = a->cs;
    t.cs = a->rs;
    *at = t;
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_CMAT, _transpose)(const NW_CMAT *a, NW_CMAT *at) {
    NW_CMAT t;
    if (!a || !at) {
        return NW_INVALID_ARGUMENT;
    }
    t.data = a->data;
    t.rows = a->cols;
    t.cols = a->rows;
    t.rs = a->cs;
    t.cs = a->rs;
    *at = t;
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_MAT, _row)(const NW_MAT *a, size_t r, NW_VEC *out) {
    if (!a || !out) {
        return NW_INVALID_ARGUMENT;
    }
    if (r >= a->rows) {
        return NW_INVALID_SHAPE;
    }
    if (a->data == NULL) {
        return NW_PASTE2(NW_VEC, _make)(out, NULL, 0, 0, 0, a->cs);
    }
    out->data = a->data + (size_t)r * (size_t)a->rs;
    out->n = a->cols;
    out->stride = a->cs;
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_MAT, _col)(const NW_MAT *a, size_t c, NW_VEC *out) {
    if (!a || !out) {
        return NW_INVALID_ARGUMENT;
    }
    if (c >= a->cols) {
        return NW_INVALID_SHAPE;
    }
    if (a->data == NULL) {
        return NW_PASTE2(NW_VEC, _make)(out, NULL, 0, 0, 0, a->rs);
    }
    out->data = a->data + (size_t)c * (size_t)a->cs;
    out->n = a->rows;
    out->stride = a->rs;
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_MAT, _diag)(const NW_MAT *a, NW_VEC *out) {
    ptrdiff_t stride;
    size_t n;
    if (!a || !out) {
        return NW_INVALID_ARGUMENT;
    }
    n = a->rows < a->cols ? a->rows : a->cols;
    if (a->rs > PTRDIFF_MAX - a->cs) {
        return NW_OVERFLOW;
    }
    stride = a->rs + a->cs;
    if (a->data == NULL) {
        return NW_PASTE2(NW_VEC, _make)(out, NULL, 0, 0, 0, stride);
    }
    if (n > 1) {
        nw_status st = nw_writable_vec_ok(n, stride);
        if (st != NW_OK) {
            return st;
        }
    }
    out->data = a->data;
    out->n = n;
    out->stride = stride;
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_MAT, _block)(const NW_MAT *a,
                                              size_t r0, size_t c0,
                                              size_t rows, size_t cols,
                                              NW_MAT *out) {
    size_t r_end;
    size_t c_end;
    if (!a || !out) {
        return NW_INVALID_ARGUMENT;
    }
    if (nw_add_size(r0, rows, &r_end) != NW_OK || nw_add_size(c0, cols, &c_end) != NW_OK) {
        return NW_OVERFLOW;
    }
    if (r_end > a->rows || c_end > a->cols) {
        return NW_INVALID_SHAPE;
    }
    if (a->data == NULL) {
        return NW_PASTE2(NW_MAT, _make)(out, NULL, 0, 0, rows, cols, a->rs, a->cs);
    }
    out->data = a->data + (size_t)r0 * (size_t)a->rs + (size_t)c0 * (size_t)a->cs;
    out->rows = rows;
    out->cols = cols;
    out->rs = a->rs;
    out->cs = a->cs;
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_CMAT, _row)(const NW_CMAT *a, size_t r, NW_CVEC *out) {
    if (!a || !out) {
        return NW_INVALID_ARGUMENT;
    }
    if (r >= a->rows) {
        return NW_INVALID_SHAPE;
    }
    if (a->data == NULL) {
        return NW_PASTE2(NW_CVEC, _make)(out, NULL, 0, 0, 0, a->cs);
    }
    out->data = a->data + (size_t)r * (size_t)a->rs;
    out->n = a->cols;
    out->stride = a->cs;
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_CMAT, _col)(const NW_CMAT *a, size_t c, NW_CVEC *out) {
    if (!a || !out) {
        return NW_INVALID_ARGUMENT;
    }
    if (c >= a->cols) {
        return NW_INVALID_SHAPE;
    }
    if (a->data == NULL) {
        return NW_PASTE2(NW_CVEC, _make)(out, NULL, 0, 0, 0, a->rs);
    }
    out->data = a->data + (size_t)c * (size_t)a->cs;
    out->n = a->rows;
    out->stride = a->rs;
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_CMAT, _diag)(const NW_CMAT *a, NW_CVEC *out) {
    ptrdiff_t stride;
    size_t n;
    if (!a || !out) {
        return NW_INVALID_ARGUMENT;
    }
    n = a->rows < a->cols ? a->rows : a->cols;
    if (a->rs > PTRDIFF_MAX - a->cs) {
        return NW_OVERFLOW;
    }
    stride = a->rs + a->cs;
    if (a->data == NULL) {
        return NW_PASTE2(NW_CVEC, _make)(out, NULL, 0, 0, 0, stride);
    }
    out->data = a->data;
    out->n = n;
    out->stride = stride;
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(NW_CMAT, _block)(const NW_CMAT *a,
                                               size_t r0, size_t c0,
                                               size_t rows, size_t cols,
                                               NW_CMAT *out) {
    size_t r_end;
    size_t c_end;
    if (!a || !out) {
        return NW_INVALID_ARGUMENT;
    }
    if (nw_add_size(r0, rows, &r_end) != NW_OK || nw_add_size(c0, cols, &c_end) != NW_OK) {
        return NW_OVERFLOW;
    }
    if (r_end > a->rows || c_end > a->cols) {
        return NW_INVALID_SHAPE;
    }
    if (a->data == NULL) {
        return NW_PASTE2(NW_CMAT, _make)(out, NULL, 0, 0, rows, cols, a->rs, a->cs);
    }
    out->data = a->data + (size_t)r0 * (size_t)a->rs + (size_t)c0 * (size_t)a->cs;
    out->rows = rows;
    out->cols = cols;
    out->rs = a->rs;
    out->cs = a->cs;
    return NW_OK;
}

NW_INLINE NW_SCALAR NW_PASTE2(NW_MAT, _get)(const NW_MAT *a, size_t r, size_t c) {
    return a->data[(size_t)r * (size_t)a->rs + (size_t)c * (size_t)a->cs];
}

NW_INLINE NW_SCALAR NW_PASTE2(NW_CMAT, _get)(const NW_CMAT *a, size_t r, size_t c) {
    return a->data[(size_t)r * (size_t)a->rs + (size_t)c * (size_t)a->cs];
}

NW_INLINE void NW_PASTE2(NW_MAT, _set)(NW_MAT *a, size_t r, size_t c, NW_SCALAR x) {
    a->data[(size_t)r * (size_t)a->rs + (size_t)c * (size_t)a->cs] = x;
}

#undef NW_VEC
#undef NW_CVEC
#undef NW_MAT
#undef NW_CMAT
#undef NW_SCALAR
#undef NW_SFX
