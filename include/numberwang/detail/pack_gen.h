/*
 * Included from blas_gen.h. Caller-owned pack/unpack into BLAS-contiguous
 * storage (D020/D027/D028). No hidden allocation. Existing nw_gemm_* is
 * unchanged.
 *
 * Pack the original views; keep trans. A const source yields a const view
 * (borrow if already BLAS-contiguous, else copy). Packed GEMV/GEMM honor
 * alpha==0 / beta==0 before touching A/x/B or reading C/y.
 */

NW_INLINE int NW_PASTE2(nw_cmat_blas_contiguous_, NW_SFX)(NW_CMAT a, int colmajor) {
    if (a.rows == 0 || a.cols == 0) {
        return 1;
    }
    if (colmajor) {
        return a.rs == 1 && (size_t)a.cs >= a.rows;
    }
    return a.cs == 1 && (size_t)a.rs >= a.cols;
}

/* 0 = neither, 1 = row-major, 2 = col-major. Empty reports 0. Prefer col. */
NW_INLINE int NW_PASTE2(nw_cmat_blas_kind_, NW_SFX)(NW_CMAT a) {
    int col;
    int row;
    if (a.rows == 0 || a.cols == 0) {
        return 0;
    }
    col = (a.rs == 1 && (size_t)a.cs >= a.rows);
    row = (a.cs == 1 && (size_t)a.rs >= a.cols);
    if (col) {
        return 2;
    }
    if (row) {
        return 1;
    }
    return 0;
}

NW_INLINE int NW_PASTE2(nw_gemm_pack_colmajor_, NW_SFX)(NW_CMAT a, NW_CMAT b, NW_CMAT c) {
    int lc = NW_PASTE2(nw_cmat_blas_kind_, NW_SFX)(c);
    int la = NW_PASTE2(nw_cmat_blas_kind_, NW_SFX)(a);
    int lb = NW_PASTE2(nw_cmat_blas_kind_, NW_SFX)(b);
    if (lc == 2) {
        return 1;
    }
    if (lc == 1) {
        return 0;
    }
    if (la == 2) {
        return 1;
    }
    if (la == 1) {
        return 0;
    }
    if (lb == 2) {
        return 1;
    }
    if (lb == 1) {
        return 0;
    }
    return 1;
}

NW_INLINE nw_status NW_PASTE2(nw_pack_reserve_, NW_SFX)(size_t rows, size_t cols,
                                                       nw_workspace_need *need) {
    size_t n;
    size_t bytes;
    nw_status st;
    if (rows == 0 || cols == 0) {
        return NW_OK;
    }
    st = nw_mul_size(rows, cols, &n);
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(n, sizeof(NW_SCALAR), &bytes);
    if (st != NW_OK) {
        return st;
    }
    return nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_SCALAR));
}

NW_INLINE nw_status NW_PASTE2(nw_pack_mat_work_, NW_SFX)(size_t rows, size_t cols,
                                                        nw_workspace_need *need) {
    if (!need) {
        return NW_INVALID_ARGUMENT;
    }
    need->bytes = 0;
    need->align = sizeof(NW_SCALAR);
    return NW_PASTE2(nw_pack_reserve_, NW_SFX)(rows, cols, need);
}

NW_INLINE nw_status NW_PASTE2(nw_pack_vec_work_, NW_SFX)(size_t n, nw_workspace_need *need) {
    return NW_PASTE2(nw_pack_mat_work_, NW_SFX)(n, n == 0 ? 0 : 1, need);
}

NW_INLINE nw_status NW_PASTE2(nw_pack_mat_from_buf_, NW_SFX)(NW_SCALAR *p, size_t rows,
                                                            size_t cols, int colmajor,
                                                            NW_MAT *out) {
    if (colmajor) {
        return NW_PASTE2(NW_MAT, _from_colmajor)(out, p, rows, cols);
    }
    return NW_PASTE2(NW_MAT, _from_rowmajor)(out, p, rows, cols);
}

NW_INLINE nw_status NW_PASTE2(nw_pack_cmat_from_buf_, NW_SFX)(const NW_SCALAR *p, size_t rows,
                                                             size_t cols, int colmajor,
                                                             NW_CMAT *out) {
    if (colmajor) {
        return NW_PASTE2(NW_CMAT, _from_colmajor)(out, p, rows, cols);
    }
    return NW_PASTE2(NW_CMAT, _from_rowmajor)(out, p, rows, cols);
}

/* Alias src if it is already BLAS-contiguous. Never writes. */
NW_INLINE nw_status NW_PASTE2(nw_cmat_borrow_packed_, NW_SFX)(NW_CMAT src, int colmajor,
                                                             NW_CMAT *out) {
    nw_status st;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(nw_cmat_check_, NW_SFX)(src);
    if (st != NW_OK) {
        return st;
    }
    if (src.rows == 0 || src.cols == 0) {
        return NW_PASTE2(nw_pack_cmat_from_buf_, NW_SFX)(NULL, src.rows, src.cols,
                                                        colmajor, out);
    }
    if (!NW_PASTE2(nw_cmat_blas_contiguous_, NW_SFX)(src, colmajor)) {
        return NW_UNSUPPORTED;
    }
    *out = src;
    return NW_OK;
}

/* Always copy into buf[rows*cols]. Never aliases src. */
NW_INLINE nw_status NW_PASTE2(nw_pack_cmat_copy_, NW_SFX)(NW_CMAT src, int colmajor,
                                                         NW_SCALAR *buf, size_t n,
                                                         NW_CMAT *out) {
    nw_status st;
    size_t need_n;
    NW_MAT packed;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(nw_cmat_check_, NW_SFX)(src);
    if (st != NW_OK) {
        return st;
    }
    if (src.rows == 0 || src.cols == 0) {
        return NW_PASTE2(nw_pack_cmat_from_buf_, NW_SFX)(NULL, src.rows, src.cols,
                                                        colmajor, out);
    }
    st = nw_mul_size(src.rows, src.cols, &need_n);
    if (st != NW_OK) {
        return st;
    }
    if (!buf || n < need_n) {
        return NW_INSUFFICIENT_WORKSPACE;
    }
    st = NW_PASTE2(nw_pack_mat_from_buf_, NW_SFX)(buf, src.rows, src.cols, colmajor,
                                                 &packed);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_mat_copy_, NW_SFX)(src, packed);
    if (st != NW_OK) {
        return st;
    }
    *out = NW_PASTE2(NW_MAT, _as_const)(packed);
    return NW_OK;
}

/* Borrow if contiguous, else copy into buf. out is always const.
 * Borrowed iff out->data == src.data (buf unused). */
NW_INLINE nw_status NW_PASTE2(nw_pack_mat_into_, NW_SFX)(NW_CMAT src, int colmajor,
                                                         NW_SCALAR *buf, size_t n,
                                                         NW_CMAT *out) {
    nw_status st;
    st = NW_PASTE2(nw_cmat_borrow_packed_, NW_SFX)(src, colmajor, out);
    if (st == NW_OK || st != NW_UNSUPPORTED) {
        return st;
    }
    return NW_PASTE2(nw_pack_cmat_copy_, NW_SFX)(src, colmajor, buf, n, out);
}

NW_INLINE nw_status NW_PASTE2(nw_pack_mat_scratch_, NW_SFX)(size_t rows, size_t cols,
                                                           int colmajor, nw_workspace *ws,
                                                           NW_MAT *out) {
    nw_status st;
    size_t n;
    size_t bytes;
    size_t mark;
    void *p;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (rows == 0 || cols == 0) {
        return NW_PASTE2(nw_pack_mat_from_buf_, NW_SFX)(NULL, rows, cols, colmajor, out);
    }
    st = nw_mul_size(rows, cols, &n);
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(n, sizeof(NW_SCALAR), &bytes);
    if (st != NW_OK) {
        return st;
    }
    if (!ws) {
        return NW_INSUFFICIENT_WORKSPACE;
    }
    mark = nw_workspace_mark(ws);
    st = nw_workspace_alloc(ws, bytes, sizeof(NW_SCALAR), &p);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_pack_mat_from_buf_, NW_SFX)((NW_SCALAR *)p, rows, cols, colmajor,
                                                 out);
    if (st != NW_OK) {
        (void)nw_workspace_rewind(ws, mark);
        return st;
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_pack_mat_, NW_SFX)(NW_CMAT src, int colmajor,
                                                    nw_workspace *ws, NW_CMAT *out) {
    nw_status st;
    size_t mark = 0;
    NW_MAT packed;
    st = NW_PASTE2(nw_cmat_borrow_packed_, NW_SFX)(src, colmajor, out);
    if (st == NW_OK || st != NW_UNSUPPORTED) {
        return st;
    }
    if (ws) {
        mark = nw_workspace_mark(ws);
    }
    st = NW_PASTE2(nw_pack_mat_scratch_, NW_SFX)(src.rows, src.cols, colmajor, ws, &packed);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_mat_copy_, NW_SFX)(src, packed);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    *out = NW_PASTE2(NW_MAT, _as_const)(packed);
    return NW_OK;
}

/* Writable pack of a mutable matrix (C / activations). Aliases src. */
NW_INLINE nw_status NW_PASTE2(nw_pack_mat_rw_, NW_SFX)(NW_MAT src, int colmajor,
                                                       nw_workspace *ws, NW_MAT *out) {
    nw_status st;
    NW_CMAT cc;
    size_t mark = 0;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(nw_mat_check_, NW_SFX)(src);
    if (st != NW_OK) {
        return st;
    }
    cc = NW_PASTE2(NW_MAT, _as_const)(src);
    if (src.rows == 0 || src.cols == 0 ||
        NW_PASTE2(nw_cmat_blas_contiguous_, NW_SFX)(cc, colmajor)) {
        *out = src;
        return NW_OK;
    }
    if (ws) {
        mark = nw_workspace_mark(ws);
    }
    st = NW_PASTE2(nw_pack_mat_scratch_, NW_SFX)(src.rows, src.cols, colmajor, ws, out);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_mat_copy_, NW_SFX)(cc, *out);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_cvec_borrow_packed_, NW_SFX)(NW_CVEC src, NW_CVEC *out) {
    nw_status st;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(nw_cvec_check_, NW_SFX)(src);
    if (st != NW_OK) {
        return st;
    }
    if (src.n == 0) {
        return NW_PASTE2(NW_CVEC, _from_span)(out, NULL, 0);
    }
    if (src.stride != 1) {
        return NW_UNSUPPORTED;
    }
    *out = src;
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_pack_vec_scratch_, NW_SFX)(size_t n, nw_workspace *ws,
                                                           NW_VEC *out) {
    nw_status st;
    size_t bytes;
    size_t mark;
    void *p;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (n == 0) {
        return NW_PASTE2(NW_VEC, _from_span)(out, NULL, 0);
    }
    st = nw_mul_size(n, sizeof(NW_SCALAR), &bytes);
    if (st != NW_OK) {
        return st;
    }
    if (!ws) {
        return NW_INSUFFICIENT_WORKSPACE;
    }
    mark = nw_workspace_mark(ws);
    st = nw_workspace_alloc(ws, bytes, sizeof(NW_SCALAR), &p);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(NW_VEC, _from_span)(out, (NW_SCALAR *)p, n);
    if (st != NW_OK) {
        (void)nw_workspace_rewind(ws, mark);
        return st;
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_pack_vec_, NW_SFX)(NW_CVEC src, nw_workspace *ws, NW_CVEC *out) {
    nw_status st;
    size_t mark = 0;
    NW_VEC packed;
    st = NW_PASTE2(nw_cvec_borrow_packed_, NW_SFX)(src, out);
    if (st == NW_OK || st != NW_UNSUPPORTED) {
        return st;
    }
    if (ws) {
        mark = nw_workspace_mark(ws);
    }
    st = NW_PASTE2(nw_pack_vec_scratch_, NW_SFX)(src.n, ws, &packed);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_copy_, NW_SFX)(src, packed);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    *out = NW_PASTE2(NW_VEC, _as_const)(packed);
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_pack_vec_rw_, NW_SFX)(NW_VEC src, nw_workspace *ws, NW_VEC *out) {
    nw_status st;
    size_t mark = 0;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    st = NW_PASTE2(nw_vec_check_, NW_SFX)(src);
    if (st != NW_OK) {
        return st;
    }
    if (src.n == 0 || src.stride == 1) {
        *out = src;
        return NW_OK;
    }
    if (ws) {
        mark = nw_workspace_mark(ws);
    }
    st = NW_PASTE2(nw_pack_vec_scratch_, NW_SFX)(src.n, ws, out);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_copy_, NW_SFX)(NW_PASTE2(NW_VEC, _as_const)(src), *out);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_unpack_vec_, NW_SFX)(NW_CVEC packed, NW_VEC dst) {
    return NW_PASTE2(nw_copy_, NW_SFX)(packed, dst);
}

NW_INLINE nw_status NW_PASTE2(nw_gemm_pack_work_, NW_SFX)(size_t m, size_t n, size_t k,
                                                         int pack_a, int pack_b, int pack_c,
                                                         nw_workspace_need *need) {
    nw_status st;
    if (!need) {
        return NW_INVALID_ARGUMENT;
    }
    need->bytes = 0;
    need->align = sizeof(NW_SCALAR);
    if (pack_a) {
        st = NW_PASTE2(nw_pack_reserve_, NW_SFX)(m, k, need);
        if (st != NW_OK) {
            return st;
        }
    }
    if (pack_b) {
        st = NW_PASTE2(nw_pack_reserve_, NW_SFX)(k, n, need);
        if (st != NW_OK) {
            return st;
        }
    }
    if (pack_c) {
        st = NW_PASTE2(nw_pack_reserve_, NW_SFX)(m, n, need);
        if (st != NW_OK) {
            return st;
        }
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_gemm_packed_work_, NW_SFX)(NW_CMAT a, NW_CMAT b, NW_MAT c,
                                                           nw_workspace_need *need) {
    nw_status st;
    NW_CMAT cc;
    int colmajor;
    if (!need) {
        return NW_INVALID_ARGUMENT;
    }
    need->bytes = 0;
    need->align = sizeof(NW_SCALAR);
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
    cc.data = c.data;
    cc.rows = c.rows;
    cc.cols = c.cols;
    cc.rs = c.rs;
    cc.cs = c.cs;
    colmajor = NW_PASTE2(nw_gemm_pack_colmajor_, NW_SFX)(a, b, cc);
    if (!NW_PASTE2(nw_cmat_blas_contiguous_, NW_SFX)(a, colmajor)) {
        st = NW_PASTE2(nw_pack_reserve_, NW_SFX)(a.rows, a.cols, need);
        if (st != NW_OK) {
            return st;
        }
    }
    if (!NW_PASTE2(nw_cmat_blas_contiguous_, NW_SFX)(b, colmajor)) {
        st = NW_PASTE2(nw_pack_reserve_, NW_SFX)(b.rows, b.cols, need);
        if (st != NW_OK) {
            return st;
        }
    }
    if (!NW_PASTE2(nw_cmat_blas_contiguous_, NW_SFX)(cc, colmajor)) {
        st = NW_PASTE2(nw_pack_reserve_, NW_SFX)(c.rows, c.cols, need);
        if (st != NW_OK) {
            return st;
        }
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_gemm_packed_, NW_SFX)(nw_trans ta, nw_trans tb,
                                                      NW_SCALAR alpha, NW_CMAT a, NW_CMAT b,
                                                      NW_SCALAR beta, NW_MAT c,
                                                      nw_workspace *ws) {
    nw_status st;
    NW_CMAT aop;
    NW_CMAT bop;
    NW_CMAT cc;
    NW_CMAT ap;
    NW_CMAT bp;
    NW_MAT cp;
    int ca;
    int cb;
    int colmajor;
    int pack_a;
    int pack_b;
    int pack_c;
    size_t mark = 0;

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
    (void)ca;
    (void)cb;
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
        return NW_PASTE2(nw_gemm_, NW_SFX)(ta, tb, alpha, a, b, beta, c);
    }

    colmajor = NW_PASTE2(nw_gemm_pack_colmajor_, NW_SFX)(a, b, cc);
    pack_a = !NW_PASTE2(nw_cmat_blas_contiguous_, NW_SFX)(a, colmajor);
    pack_b = !NW_PASTE2(nw_cmat_blas_contiguous_, NW_SFX)(b, colmajor);
    pack_c = !NW_PASTE2(nw_cmat_blas_contiguous_, NW_SFX)(cc, colmajor);
    if (!pack_a && !pack_b && !pack_c) {
        return NW_PASTE2(nw_gemm_, NW_SFX)(ta, tb, alpha, a, b, beta, c);
    }

    if (ws) {
        mark = nw_workspace_mark(ws);
    }
    st = NW_PASTE2(nw_pack_mat_, NW_SFX)(a, colmajor, ws, &ap);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_pack_mat_, NW_SFX)(b, colmajor, ws, &bp);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    if (pack_c) {
        if (NW_IS_ZERO(beta)) {
            st = NW_PASTE2(nw_pack_mat_scratch_, NW_SFX)(c.rows, c.cols, colmajor, ws, &cp);
        } else {
            st = NW_PASTE2(nw_pack_mat_rw_, NW_SFX)(c, colmajor, ws, &cp);
        }
        if (st != NW_OK) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return st;
        }
    } else {
        cp = c;
    }

    st = NW_PASTE2(nw_gemm_, NW_SFX)(ta, tb, alpha, ap, bp, beta, cp);
    if (st == NW_OK && pack_c) {
        st = NW_PASTE2(nw_mat_copy_, NW_SFX)(NW_PASTE2(NW_MAT, _as_const)(cp), c);
    }
    if (ws) {
        (void)nw_workspace_rewind(ws, mark);
    }
    return st;
}

/* Prefer row-major A for the row-inner GEMV kernel unless A is already
 * col-contiguous (ISA then takes the saxpy path without a copy). */
NW_INLINE int NW_PASTE2(nw_gemv_pack_colmajor_, NW_SFX)(NW_CMAT a) {
    return NW_PASTE2(nw_cmat_blas_kind_, NW_SFX)(a) == 2;
}

NW_INLINE nw_status NW_PASTE2(nw_gemv_packed_work_, NW_SFX)(NW_CMAT a, NW_CVEC x, NW_VEC y,
                                                           nw_workspace_need *need) {
    nw_status st;
    int colmajor;
    if (!need) {
        return NW_INVALID_ARGUMENT;
    }
    need->bytes = 0;
    need->align = sizeof(NW_SCALAR);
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
    colmajor = NW_PASTE2(nw_gemv_pack_colmajor_, NW_SFX)(a);
    if (!NW_PASTE2(nw_cmat_blas_contiguous_, NW_SFX)(a, colmajor)) {
        st = NW_PASTE2(nw_pack_reserve_, NW_SFX)(a.rows, a.cols, need);
        if (st != NW_OK) {
            return st;
        }
    }
    if (x.n != 0 && x.stride != 1) {
        st = NW_PASTE2(nw_pack_reserve_, NW_SFX)(x.n, 1, need);
        if (st != NW_OK) {
            return st;
        }
    }
    if (y.n != 0 && y.stride != 1) {
        st = NW_PASTE2(nw_pack_reserve_, NW_SFX)(y.n, 1, need);
        if (st != NW_OK) {
            return st;
        }
    }
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_gemv_packed_, NW_SFX)(nw_trans trans, NW_SCALAR alpha,
                                                      NW_CMAT a, NW_CVEC x, NW_SCALAR beta,
                                                      NW_VEC y, nw_workspace *ws) {
    nw_status st;
    NW_CMAT aop;
    NW_CVEC yc;
    NW_CMAT ap;
    NW_CVEC xp;
    NW_VEC yp;
    int conj;
    int colmajor;
    int pack_a;
    int pack_x;
    int pack_y;
    size_t mark = 0;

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
    (void)conj;
    yc.data = y.data;
    yc.n = y.n;
    yc.stride = y.stride;
    if (NW_PASTE2(nw_cvec_overlap_, NW_SFX)(x, yc) ||
        NW_PASTE2(nw_cmat_cvec_span_overlap_, NW_SFX)(a, yc)) {
        return NW_INVALID_ARGUMENT;
    }
    if (y.n == 0) {
        return NW_OK;
    }
    if (NW_IS_ZERO(alpha)) {
        return NW_PASTE2(nw_gemv_, NW_SFX)(trans, alpha, a, x, beta, y);
    }

    colmajor = NW_PASTE2(nw_gemv_pack_colmajor_, NW_SFX)(a);
    pack_a = !NW_PASTE2(nw_cmat_blas_contiguous_, NW_SFX)(a, colmajor);
    pack_x = (x.n != 0 && x.stride != 1);
    pack_y = (y.stride != 1);
    if (!pack_a && !pack_x && !pack_y) {
        return NW_PASTE2(nw_gemv_, NW_SFX)(trans, alpha, a, x, beta, y);
    }

    if (ws) {
        mark = nw_workspace_mark(ws);
    }
    st = NW_PASTE2(nw_pack_mat_, NW_SFX)(a, colmajor, ws, &ap);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_pack_vec_, NW_SFX)(x, ws, &xp);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    if (pack_y) {
        if (NW_IS_ZERO(beta)) {
            st = NW_PASTE2(nw_pack_vec_scratch_, NW_SFX)(y.n, ws, &yp);
        } else {
            st = NW_PASTE2(nw_pack_vec_rw_, NW_SFX)(y, ws, &yp);
        }
        if (st != NW_OK) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return st;
        }
    } else {
        yp = y;
    }

    st = NW_PASTE2(nw_gemv_, NW_SFX)(trans, alpha, ap, xp, beta, yp);
    if (st == NW_OK && pack_y) {
        st = NW_PASTE2(nw_unpack_vec_, NW_SFX)(NW_PASTE2(NW_VEC, _as_const)(yp), y);
    }
    if (ws) {
        (void)nw_workspace_rewind(ws, mark);
    }
    return st;
}
