/*
 * Included repeatedly from funm.h.
 * Requires NW_SCALAR, NW_REAL, NW_SFX, NW_ADD/SUB/MUL, NW_ZERO/ONE,
 * NW_FROM_REAL, NW_ABS, NW_LOG2, NW_CEIL, NW_EXPM_M.
 */

#ifndef NW_SCALAR
#  error "NW_SCALAR must be defined before including funm_gen.h"
#endif
#ifndef NW_SFX
#  error "NW_SFX must be defined before including funm_gen.h"
#endif
#ifndef NW_EXPM_M
#  error "NW_EXPM_M must be defined before including funm_gen.h"
#endif

#define NW_MAT  NW_PASTE2(nw_mat_, NW_SFX)
#define NW_CMAT NW_PASTE2(nw_cmat_, NW_SFX)

NW_INLINE nw_status NW_PASTE2(nw_expm_work_, NW_SFX)(size_t n, nw_workspace_need *need) {
    size_t n2, bytes, i;
    nw_status st;
    if (!need) {
        return NW_INVALID_ARGUMENT;
    }
    need->bytes = 0;
    need->align = sizeof(NW_SCALAR);
    if (n == 0) {
        return NW_OK;
    }
    st = nw_mul_size(n, n, &n2);
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(n2, sizeof(NW_SCALAR), &bytes);
    if (st != NW_OK) {
        return st;
    }
    for (i = 0; i < 7u; ++i) {
        st = nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(NW_SCALAR));
        if (st != NW_OK) {
            return st;
        }
    }
    st = nw_mul_size(n, sizeof(size_t), &bytes);
    if (st != NW_OK) {
        return st;
    }
    return nw_workspace_reserve(&need->bytes, &need->align, bytes, sizeof(size_t));
}

NW_INLINE nw_status NW_PASTE2(nw_funm_square_, NW_SFX)(NW_MAT *m, NW_SCALAR *p, size_t n) {
    return NW_PASTE2(nw_mat_, NW_PASTE2(NW_SFX, _from_colmajor))(m, p, n, n);
}

NW_INLINE NW_REAL NW_PASTE2(nw_funm_onenorm_, NW_SFX)(NW_CMAT a) {
    size_t i, j;
    NW_REAL nrm = (NW_REAL)0;
    for (j = 0; j < a.cols; ++j) {
        NW_REAL col = (NW_REAL)0;
        for (i = 0; i < a.rows; ++i) {
            col += NW_ABS(a.data[(size_t)i * (size_t)a.rs + (size_t)j * (size_t)a.cs]);
        }
        if (col > nrm) {
            nrm = col;
        }
    }
    return nrm;
}

NW_INLINE void NW_PASTE2(nw_funm_addI_, NW_SFX)(NW_MAT a, NW_REAL c) {
    size_t i;
    for (i = 0; i < a.rows; ++i) {
        size_t idx = (size_t)i * (size_t)a.rs + (size_t)i * (size_t)a.cs;
        a.data[idx] = NW_ADD(a.data[idx], NW_FROM_REAL(c));
    }
}

NW_INLINE nw_status NW_PASTE2(nw_funm_lincomb_, NW_SFX)(NW_MAT dst, NW_REAL c0,
                                                       NW_REAL c2, NW_CMAT a2,
                                                       NW_REAL c4, NW_CMAT a4,
                                                       NW_REAL c6, NW_CMAT a6) {
    nw_status st;
    size_t n2, k;
    st = NW_PASTE2(nw_mat_fill_, NW_SFX)(dst, NW_ZERO);
    if (st != NW_OK) {
        return st;
    }
    st = nw_mul_size(dst.rows, dst.cols, &n2);
    if (st != NW_OK) {
        return st;
    }
    for (k = 0; k < n2; ++k) {
        NW_SCALAR s = NW_ZERO;
        s = NW_ADD(s, NW_MUL(NW_FROM_REAL(c2), a2.data[k]));
        s = NW_ADD(s, NW_MUL(NW_FROM_REAL(c4), a4.data[k]));
        s = NW_ADD(s, NW_MUL(NW_FROM_REAL(c6), a6.data[k]));
        dst.data[k] = s;
    }
    NW_PASTE2(nw_funm_addI_, NW_SFX)(dst, c0);
    return NW_OK;
}

NW_INLINE nw_status NW_PASTE2(nw_expm_, NW_SFX)(NW_CMAT a, NW_MAT f, nw_workspace *ws) {
    nw_workspace_need need;
    nw_status st;
    size_t n, n2, mark = 0, k;
    int s = 0;
    void *p = NULL;
    NW_SCALAR *base;
    NW_MAT As, A2, A4, A6, T, U, V;
    size_t *ipiv;
    NW_REAL n1, scale, theta;
    NW_CMAT cAs, cA2, cA4, cF;

    st = NW_PASTE2(nw_cmat_check_, NW_SFX)(a);
    if (st != NW_OK) {
        return st;
    }
    st = NW_PASTE2(nw_mat_check_, NW_SFX)(f);
    if (st != NW_OK) {
        return st;
    }
    if (a.rows != a.cols || f.rows != f.cols || a.rows != f.rows) {
        return NW_INVALID_SHAPE;
    }
    n = a.rows;
    if (n == 0) {
        return NW_OK;
    }
    {
        NW_CMAT fc;
        fc.data = f.data;
        fc.rows = f.rows;
        fc.cols = f.cols;
        fc.rs = f.rs;
        fc.cs = f.cs;
        if (NW_PASTE2(nw_cmat_span_overlap_, NW_SFX)(fc, a)) {
            if (!(a.data == f.data && a.rs == f.rs && a.cs == f.cs
                  && a.rows == f.rows && a.cols == f.cols)) {
                return NW_INVALID_ARGUMENT;
            }
        }
    }

    n1 = NW_PASTE2(nw_funm_onenorm_, NW_SFX)(a);
    if (!isfinite(n1)) {
        return NW_NONFINITE;
    }

    st = NW_PASTE2(nw_expm_work_, NW_SFX)(n, &need);
    if (st != NW_OK) {
        return st;
    }
    if (need.bytes > 0) {
        if (!ws) {
            return NW_INSUFFICIENT_WORKSPACE;
        }
        mark = nw_workspace_mark(ws);
        st = nw_workspace_alloc(ws, need.bytes, need.align, &p);
        if (st != NW_OK) {
            return st;
        }
    }
    st = nw_mul_size(n, n, &n2);
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    base = (NW_SCALAR *)p;
    st = NW_PASTE2(nw_funm_square_, NW_SFX)(&As, base, n);
    if (st == NW_OK) {
        st = NW_PASTE2(nw_funm_square_, NW_SFX)(&A2, base + n2, n);
    }
    if (st == NW_OK) {
        st = NW_PASTE2(nw_funm_square_, NW_SFX)(&A4, base + 2u * n2, n);
    }
    if (st == NW_OK) {
        st = NW_PASTE2(nw_funm_square_, NW_SFX)(&A6, base + 3u * n2, n);
    }
    if (st == NW_OK) {
        st = NW_PASTE2(nw_funm_square_, NW_SFX)(&T, base + 4u * n2, n);
    }
    if (st == NW_OK) {
        st = NW_PASTE2(nw_funm_square_, NW_SFX)(&U, base + 5u * n2, n);
    }
    if (st == NW_OK) {
        st = NW_PASTE2(nw_funm_square_, NW_SFX)(&V, base + 6u * n2, n);
    }
    if (st != NW_OK) {
        if (ws) {
            (void)nw_workspace_rewind(ws, mark);
        }
        return st;
    }
    {
        size_t real_bytes = 7u * n2 * sizeof(NW_SCALAR);
        size_t aligned = 0;
        st = nw_align_up_size(real_bytes, sizeof(size_t), &aligned);
        if (st != NW_OK) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return st;
        }
        ipiv = (size_t *)((unsigned char *)base + aligned);
    }

#if NW_EXPM_M == 13
    theta = (NW_REAL)NW_EXPM_THETA13;
#else
    theta = (NW_REAL)NW_EXPM_THETA5;
#endif
    if (n1 > theta) {
        NW_REAL lg = NW_LOG2(n1 / theta);
        if (!isfinite(lg) || lg > (NW_REAL)200) {
            if (ws) {
                (void)nw_workspace_rewind(ws, mark);
            }
            return NW_OVERFLOW;
        }
        s = (int)NW_CEIL(lg);
        if (s < 0) {
            s = 0;
        }
    }
    scale = (NW_REAL)1;
    for (k = 0; k < (size_t)s; ++k) {
        scale *= (NW_REAL)0.5;
    }

    st = NW_PASTE2(nw_mat_copy_, NW_SFX)(a, As);
    if (st == NW_OK && s > 0) {
        for (k = 0; k < n2; ++k) {
            As.data[k] = NW_MUL(As.data[k], NW_FROM_REAL(scale));
        }
    }
    cAs = NW_PASTE2(nw_mat_, NW_PASTE2(NW_SFX, _as_const))(As);
    if (st == NW_OK) {
        st = NW_PASTE2(nw_gemm_, NW_SFX)(NW_NO_TRANS, NW_NO_TRANS, NW_ONE, cAs, cAs, NW_ZERO, A2);
    }
    cA2 = NW_PASTE2(nw_mat_, NW_PASTE2(NW_SFX, _as_const))(A2);
    if (st == NW_OK) {
        st = NW_PASTE2(nw_gemm_, NW_SFX)(NW_NO_TRANS, NW_NO_TRANS, NW_ONE, cA2, cA2, NW_ZERO, A4);
    }
    cA4 = NW_PASTE2(nw_mat_, NW_PASTE2(NW_SFX, _as_const))(A4);

#if NW_EXPM_M == 13
    {
    NW_CMAT cA6, cT, cU;
    if (st == NW_OK) {
        st = NW_PASTE2(nw_gemm_, NW_SFX)(NW_NO_TRANS, NW_NO_TRANS, NW_ONE, cA2, cA4, NW_ZERO, A6);
    }
    cA6 = NW_PASTE2(nw_mat_, NW_PASTE2(NW_SFX, _as_const))(A6);

    if (st == NW_OK) {
        st = NW_PASTE2(nw_funm_lincomb_, NW_SFX)(T, (NW_REAL)0,
            (NW_REAL)NW_EXPM_PADE13_C[9], cA2,
            (NW_REAL)NW_EXPM_PADE13_C[11], cA4,
            (NW_REAL)NW_EXPM_PADE13_C[13], cA6);
    }
    cT = NW_PASTE2(nw_mat_, NW_PASTE2(NW_SFX, _as_const))(T);
    if (st == NW_OK) {
        st = NW_PASTE2(nw_gemm_, NW_SFX)(NW_NO_TRANS, NW_NO_TRANS, NW_ONE, cA6, cT, NW_ZERO, U);
    }
    if (st == NW_OK) {
        size_t idx;
        for (idx = 0; idx < n2; ++idx) {
            NW_SCALAR s7 = NW_MUL(NW_FROM_REAL((NW_REAL)NW_EXPM_PADE13_C[7]), A6.data[idx]);
            NW_SCALAR s5 = NW_MUL(NW_FROM_REAL((NW_REAL)NW_EXPM_PADE13_C[5]), A4.data[idx]);
            NW_SCALAR s3 = NW_MUL(NW_FROM_REAL((NW_REAL)NW_EXPM_PADE13_C[3]), A2.data[idx]);
            U.data[idx] = NW_ADD(U.data[idx], NW_ADD(s7, NW_ADD(s5, s3)));
        }
        NW_PASTE2(nw_funm_addI_, NW_SFX)(U, (NW_REAL)NW_EXPM_PADE13_C[1]);
    }
    cU = NW_PASTE2(nw_mat_, NW_PASTE2(NW_SFX, _as_const))(U);
    if (st == NW_OK) {
        st = NW_PASTE2(nw_gemm_, NW_SFX)(NW_NO_TRANS, NW_NO_TRANS, NW_ONE, cAs, cU, NW_ZERO, T);
    }
    if (st == NW_OK) {
        st = NW_PASTE2(nw_mat_copy_, NW_SFX)(
            NW_PASTE2(nw_mat_, NW_PASTE2(NW_SFX, _as_const))(T), U);
    }

    if (st == NW_OK) {
        st = NW_PASTE2(nw_funm_lincomb_, NW_SFX)(T, (NW_REAL)0,
            (NW_REAL)NW_EXPM_PADE13_C[8], cA2,
            (NW_REAL)NW_EXPM_PADE13_C[10], cA4,
            (NW_REAL)NW_EXPM_PADE13_C[12], cA6);
    }
    cT = NW_PASTE2(nw_mat_, NW_PASTE2(NW_SFX, _as_const))(T);
    if (st == NW_OK) {
        st = NW_PASTE2(nw_gemm_, NW_SFX)(NW_NO_TRANS, NW_NO_TRANS, NW_ONE, cA6, cT, NW_ZERO, V);
    }
    if (st == NW_OK) {
        size_t idx;
        for (idx = 0; idx < n2; ++idx) {
            NW_SCALAR s6 = NW_MUL(NW_FROM_REAL((NW_REAL)NW_EXPM_PADE13_C[6]), A6.data[idx]);
            NW_SCALAR s4 = NW_MUL(NW_FROM_REAL((NW_REAL)NW_EXPM_PADE13_C[4]), A4.data[idx]);
            NW_SCALAR s2 = NW_MUL(NW_FROM_REAL((NW_REAL)NW_EXPM_PADE13_C[2]), A2.data[idx]);
            V.data[idx] = NW_ADD(V.data[idx], NW_ADD(s6, NW_ADD(s4, s2)));
        }
        NW_PASTE2(nw_funm_addI_, NW_SFX)(V, (NW_REAL)NW_EXPM_PADE13_C[0]);
    }
    }
#else
    (void)A6;
    if (st == NW_OK) {
        st = NW_PASTE2(nw_funm_lincomb_, NW_SFX)(T,
            (NW_REAL)NW_EXPM_PADE5_C[1],
            (NW_REAL)NW_EXPM_PADE5_C[3], cA2,
            (NW_REAL)NW_EXPM_PADE5_C[5], cA4,
            (NW_REAL)0, cA2);
    }
    if (st == NW_OK) {
        st = NW_PASTE2(nw_gemm_, NW_SFX)(NW_NO_TRANS, NW_NO_TRANS, NW_ONE,
            cAs, NW_PASTE2(nw_mat_, NW_PASTE2(NW_SFX, _as_const))(T), NW_ZERO, U);
    }
    if (st == NW_OK) {
        st = NW_PASTE2(nw_funm_lincomb_, NW_SFX)(V,
            (NW_REAL)NW_EXPM_PADE5_C[0],
            (NW_REAL)NW_EXPM_PADE5_C[2], cA2,
            (NW_REAL)NW_EXPM_PADE5_C[4], cA4,
            (NW_REAL)0, cA2);
    }
#endif

    if (st == NW_OK) {
        size_t idx;
        for (idx = 0; idx < n2; ++idx) {
            T.data[idx] = NW_SUB(V.data[idx], U.data[idx]);
            A2.data[idx] = NW_ADD(V.data[idx], U.data[idx]);
        }
        st = NW_PASTE2(nw_mat_copy_, NW_SFX)(
            NW_PASTE2(nw_mat_, NW_PASTE2(NW_SFX, _as_const))(A2), f);
    }
    if (st == NW_OK) {
        st = NW_PASTE2(nw_lu_factor_, NW_SFX)(T, ipiv, n, NULL);
    }
    if (st == NW_OK) {
        st = NW_PASTE2(nw_lu_solve_, NW_SFX)(NW_NO_TRANS,
            NW_PASTE2(nw_mat_, NW_PASTE2(NW_SFX, _as_const))(T), ipiv, n, f);
    }

    cF = NW_PASTE2(nw_mat_, NW_PASTE2(NW_SFX, _as_const))(f);
    for (k = 0; st == NW_OK && k < (size_t)s; ++k) {
        st = NW_PASTE2(nw_gemm_, NW_SFX)(NW_NO_TRANS, NW_NO_TRANS, NW_ONE, cF, cF, NW_ZERO, A2);
        if (st == NW_OK) {
            st = NW_PASTE2(nw_mat_copy_, NW_SFX)(
                NW_PASTE2(nw_mat_, NW_PASTE2(NW_SFX, _as_const))(A2), f);
        }
        cF = NW_PASTE2(nw_mat_, NW_PASTE2(NW_SFX, _as_const))(f);
    }

    if (ws) {
        (void)nw_workspace_rewind(ws, mark);
    }
    return st;
}

#undef NW_MAT
#undef NW_CMAT
#undef NW_SCALAR
#undef NW_REAL
#undef NW_SFX
#undef NW_EXPM_M
#undef NW_IS_COMPLEX
#undef NW_ADD
#undef NW_SUB
#undef NW_MUL
#undef NW_ZERO
#undef NW_ONE
#undef NW_FROM_REAL
#undef NW_ABS
#undef NW_LOG2
#undef NW_CEIL
