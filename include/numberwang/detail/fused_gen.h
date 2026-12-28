/*
 * Included repeatedly from quant.h.
 * Fused dequant GEMV/GEMM: y/C are f32, A is reduced-precision.
 * Requires:
 *   NW_Q_SCALAR   A element type
 *   NW_Q_SFX      suffix (f16, bf16, i8, u8)
 *   NW_Q_TO_F32(e) convert one A element to f32 (may use extra params)
 * Optional:
 *   NW_Q_PARAMS    extra parameters after A (must end with a comma)
 *   NW_Q_VALID     validate explicit quantization metadata
 *   NW_Q_SKIP      skip reading A (e.g. scale==0)
 *   NW_Q_SCALE(acc) apply a scale to the inner product
 *   NW_Q_DOT_UNIT(q, x, n) unit-stride inner product before scale
 */

#ifndef NW_Q_SCALAR
#  error "NW_Q_SCALAR must be defined before including fused_gen.h"
#endif
#ifndef NW_Q_SFX
#  error "NW_Q_SFX must be defined before including fused_gen.h"
#endif
#ifndef NW_Q_TO_F32
#  error "NW_Q_TO_F32 must be defined before including fused_gen.h"
#endif

#define NW_Q_CMAT NW_PASTE2(nw_cmat_, NW_Q_SFX)
#define NW_Q_GEMV NW_PASTE3(nw_gemv_, NW_Q_SFX, _f32)
#define NW_Q_GEMM NW_PASTE3(nw_gemm_, NW_Q_SFX, _f32)
#define NW_Q_MGET(a, i, j) ((a).data[(size_t)(i) * (size_t)(a).rs + (size_t)(j) * (size_t)(a).cs])
#define NW_Q_VGET(v, i) ((v).data[(size_t)(i) * (size_t)(v).stride])
#define NW_Q_F32M(a, i, j) ((a).data[(size_t)(i) * (size_t)(a).rs + (size_t)(j) * (size_t)(a).cs])

#ifndef NW_Q_PARAMS
#  define NW_Q_PARAMS
#  define NW_Q_PARAMS_DEFAULT_ 1
#endif
#ifndef NW_Q_VALID
#  define NW_Q_VALID 1
#endif
#ifndef NW_Q_SKIP
#  define NW_Q_SKIP 0
#  define NW_Q_SKIP_DEFAULT_ 1
#endif
#ifndef NW_Q_SCALE
#  define NW_Q_SCALE(acc) (acc)
#  define NW_Q_SCALE_DEFAULT_ 1
#endif

NW_INLINE nw_status NW_Q_GEMV(nw_trans trans, float alpha, NW_Q_CMAT a, NW_Q_PARAMS
                              nw_cvec_f32 x, float beta, nw_vec_f32 y) {
    nw_status st;
    NW_Q_CMAT aop;
    size_t i;
    size_t k;
    if (!nw_trans_valid(trans)) {
        return NW_INVALID_ARGUMENT;
    }
    if (a.rs < 0 || a.cs < 0) {
        return NW_UNSUPPORTED;
    }
    if ((a.rows > 0 && a.cols > 0) && a.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    st = nw_cvec_f32_check_q_(x);
    if (st != NW_OK) {
        return st;
    }
    st = nw_vec_f32_check_q_(y);
    if (st != NW_OK) {
        return st;
    }
    if (trans == NW_NO_TRANS) {
        aop = a;
    } else {
        aop.data = a.data;
        aop.rows = a.cols;
        aop.cols = a.rows;
        aop.rs = a.cs;
        aop.cs = a.rs;
    }
    if (aop.cols != x.n || aop.rows != y.n) {
        return NW_INVALID_SHAPE;
    }
    if (nw_rect_byte_span_overlap(a.data, a.rows, a.cols, a.rs, a.cs, sizeof(NW_Q_SCALAR),
                                  y.data, y.n, 1, y.stride, 0, sizeof(float)) ||
        nw_strided_byte_span_overlap(x.data, x.n, x.stride, sizeof(float),
                                     y.data, y.n, y.stride, sizeof(float))) {
        return NW_INVALID_ARGUMENT;
    }
    if (y.n == 0) {
        return NW_OK;
    }
    if (alpha == 0.0f || aop.cols == 0) {
        return nw_vec_apply_beta_f32_(y, beta);
    }
    if (!(NW_Q_VALID)) {
        return NW_INVALID_ARGUMENT;
    }
    if (NW_Q_SKIP) {
        return nw_vec_apply_beta_f32_(y, beta);
    }
    for (i = 0; i < aop.rows; ++i) {
        float acc;
#ifdef NW_Q_DOT_UNIT
        if (aop.cs == 1 && x.stride == 1) {
            acc = NW_Q_DOT_UNIT(aop.data + (size_t)i * (size_t)aop.rs, x.data, aop.cols);
        } else
#endif
        {
            acc = 0.0f;
            for (k = 0; k < aop.cols; ++k) {
                acc += NW_Q_TO_F32(NW_Q_MGET(aop, i, k)) * NW_Q_VGET(x, k);
            }
        }
        acc = alpha * NW_Q_SCALE(acc);
        if (beta == 0.0f) {
            NW_Q_VGET(y, i) = acc;
        } else {
            NW_Q_VGET(y, i) = acc + beta * NW_Q_VGET(y, i);
        }
    }
    return NW_OK;
}

NW_INLINE nw_status NW_Q_GEMM(nw_trans ta, nw_trans tb, float alpha, NW_Q_CMAT a, NW_Q_PARAMS
                              nw_cmat_f32 b, float beta, nw_mat_f32 c) {
    nw_status st;
    NW_Q_CMAT aop;
    nw_cmat_f32 bop;
    size_t i;
    size_t j;
    size_t k;
    if (!nw_trans_valid(ta) || !nw_trans_valid(tb)) {
        return NW_INVALID_ARGUMENT;
    }
    if (a.rs < 0 || a.cs < 0) {
        return NW_UNSUPPORTED;
    }
    if ((a.rows > 0 && a.cols > 0) && a.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    st = nw_cmat_f32_check_q_(b);
    if (st != NW_OK) {
        return st;
    }
    st = nw_mat_f32_check_q_(c);
    if (st != NW_OK) {
        return st;
    }
    if (ta == NW_NO_TRANS) {
        aop = a;
    } else {
        aop.data = a.data;
        aop.rows = a.cols;
        aop.cols = a.rows;
        aop.rs = a.cs;
        aop.cs = a.rs;
    }
    st = nw_cmat_f32_effective_q_(b, tb, &bop);
    if (st != NW_OK) {
        return st;
    }
    if (aop.cols != bop.rows || c.rows != aop.rows || c.cols != bop.cols) {
        return NW_INVALID_SHAPE;
    }
    if (nw_rect_byte_span_overlap(a.data, a.rows, a.cols, a.rs, a.cs, sizeof(NW_Q_SCALAR),
                                  c.data, c.rows, c.cols, c.rs, c.cs, sizeof(float)) ||
        nw_rect_byte_span_overlap(b.data, b.rows, b.cols, b.rs, b.cs, sizeof(float),
                                  c.data, c.rows, c.cols, c.rs, c.cs, sizeof(float))) {
        return NW_INVALID_ARGUMENT;
    }
    if (c.rows == 0 || c.cols == 0) {
        return NW_OK;
    }
    if (alpha == 0.0f || aop.cols == 0) {
        return nw_mat_apply_beta_f32_(c, beta);
    }
    if (!(NW_Q_VALID)) {
        return NW_INVALID_ARGUMENT;
    }
    if (NW_Q_SKIP) {
        return nw_mat_apply_beta_f32_(c, beta);
    }
    for (i = 0; i < c.rows; ++i) {
        for (j = 0; j < c.cols; ++j) {
            float acc;
#ifdef NW_Q_DOT_UNIT
            if (aop.cs == 1 && bop.rs == 1) {
                acc = NW_Q_DOT_UNIT(aop.data + (size_t)i * (size_t)aop.rs,
                                    bop.data + (size_t)j * (size_t)bop.cs,
                                    aop.cols);
            } else
#endif
            {
                acc = 0.0f;
                for (k = 0; k < aop.cols; ++k) {
                    acc += NW_Q_TO_F32(NW_Q_MGET(aop, i, k)) * NW_Q_F32M(bop, k, j);
                }
            }
            acc = alpha * NW_Q_SCALE(acc);
            if (beta == 0.0f) {
                NW_Q_F32M(c, i, j) = acc;
            } else {
                NW_Q_F32M(c, i, j) = acc + beta * NW_Q_F32M(c, i, j);
            }
        }
    }
    return NW_OK;
}

#undef NW_Q_CMAT
#undef NW_Q_GEMV
#undef NW_Q_GEMM
#undef NW_Q_MGET
#undef NW_Q_VGET
#undef NW_Q_F32M
#undef NW_Q_SCALAR
#undef NW_Q_SFX
#undef NW_Q_TO_F32
#ifdef NW_Q_PARAMS_DEFAULT_
#  undef NW_Q_PARAMS_DEFAULT_
#endif
#undef NW_Q_PARAMS
#undef NW_Q_VALID
#ifdef NW_Q_SKIP_DEFAULT_
#  undef NW_Q_SKIP_DEFAULT_
#endif
#undef NW_Q_SKIP
#ifdef NW_Q_SCALE_DEFAULT_
#  undef NW_Q_SCALE_DEFAULT_
#endif
#undef NW_Q_SCALE
#ifdef NW_Q_DOT_UNIT
#  undef NW_Q_DOT_UNIT
#endif
