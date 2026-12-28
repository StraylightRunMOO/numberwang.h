/*
 * numberwang - quant.h
 * INT8 / block INT4 storage, conversion, mixed f32 dots, and fused
 * dequant GEMV/GEMM (f16/bf16/i8/u8/i4 A, f32 x/B/C/y). Packed i4 is a
 * Numberwang layout (two's-complement nibbles, low first), not a new ABI
 * dtype and not GGML Q4_0. No hidden allocation (D030/D031).
 * https://github.com/StraylightRunMOO/numberwang.h
 *
 * License: MIT
 */

#ifndef NUMBERWANG_QUANT_H
#define NUMBERWANG_QUANT_H

#include "view.h"
#include "scalar.h"
#include "convert.h"
#include "op.h"

#if NW_HAS_NEON
#  include <arm_neon.h>
#endif
#if NW_HAS_F16C || NW_HAS_AVX2 || NW_HAS_AVX512
#  include <immintrin.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#include "detail/quant_dot.h"

#ifndef NW_I4_BLOCK
#  define NW_I4_BLOCK 32u
#endif

NW_INLINE size_t nw_i4_packed_bytes(size_t n) {
    return n / 2u + n % 2u;
}

NW_INLINE size_t nw_i4_scale_count(size_t n, size_t block) {
    if (n == 0 || block == 0) {
        return 0;
    }
    return n / block + (n % block != 0u);
}

NW_INLINE int8_t nw_i4_get(const uint8_t *packed, size_t i) {
    uint8_t byte = packed[i >> 1];
    uint8_t nib = (i & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0fu);
    return (int8_t)((nib & 0x8u) ? (int)nib - 16 : (int)nib);
}

NW_INLINE void nw_i4_set(uint8_t *packed, size_t i, int8_t q) {
    uint8_t nib = (uint8_t)((uint8_t)q & 0x0fu);
    uint8_t *p = packed + (i >> 1);
    if (i & 1u) {
        *p = (uint8_t)((*p & 0x0fu) | (uint8_t)(nib << 4));
    } else {
        *p = (uint8_t)((*p & 0xf0u) | nib);
    }
}

/* Quantization metadata is finite; a zero scale represents an all-zero
 * block/tensor. Scalar encoders cannot report status: invalid metadata maps
 * to code 0. Scalar decoders return NaN for invalid metadata.
 * The final rounding of a bounded quotient is ties-to-even (not nearbyint,
 * which depends on the caller's rounding mode). Use binary64 intermediates
 * to avoid binary32 quotient overflow and reduce premature rounding. */
NW_INLINE int nw_quant_scale_valid_(float scale) {
    return isfinite(scale) && scale >= 0.0f;
}

NW_INLINE int nw_quant_u8_params_valid_(float scale, float zp) {
    return nw_quant_scale_valid_(scale) && isfinite(zp);
}

/* Bounds are small integer codes. Clamp before converting to int.
 * NaN is handled explicitly; +/-Inf saturate at the supplied bounds. */
NW_INLINE int nw_quant_round_(double v, int lo, int hi) {
    int q;
    double f;
    if (isnan(v)) {
        return 0;
    }
    if (v >= (double)hi) {
        return hi;
    }
    if (v <= (double)lo) {
        return lo;
    }
    q = (int)v;
    f = v - (double)q;
    if (f > 0.5 || (f == 0.5 && q % 2 != 0)) {
        ++q;
    } else if (f < -0.5 || (f == -0.5 && q % 2 != 0)) {
        --q;
    }
    return q;
}

/* Compare the exact sum of two nonnegative binary64 values with c.
 * When c/2 <= big <= c, c-big is exact (Sterbenz). No rounding-mode
 * dependent addition is needed. All callers use finite normal products
 * of binary32 operands or small half-integer code boundaries. */
NW_INLINE int nw_quant_pos_sum_cmp_(double a, double b, double c) {
    double big = a > b ? a : b;
    double small = a > b ? b : a;
    double d;
    if (big > c) {
        return 1;
    }
    if (big < c * 0.5) {
        return -1;
    }
    d = c - big;
    return (small > d) - (small < d);
}

/* Compare x/scale + zp with a nonnegative half-integer threshold.
 * With positive scale this is x + scale*zp vs scale*threshold.
 * Both products are exact in binary64 for binary32 inputs. Rearrange
 * mixed signs to compare a sum of nonnegative values, preserving even
 * sub-ulp displacements from a rounding boundary. */
NW_INLINE int nw_quant_u8_cmp_(double x, double offset, double threshold) {
    if (x >= 0.0 && offset >= 0.0) {
        return nw_quant_pos_sum_cmp_(x, offset, threshold);
    }
    if (x < 0.0 && offset < 0.0) {
        return -1;
    }
    if (x >= 0.0) {
        return -nw_quant_pos_sum_cmp_(-offset, threshold, x);
    }
    return -nw_quant_pos_sum_cmp_(-x, threshold, offset);
}

NW_INLINE nw_i8 nw_i8_from_f32(float x, float scale) {
    if (!nw_quant_scale_valid_(scale) || scale == 0.0f) {
        return 0;
    }
    return (nw_i8)nw_quant_round_((double)x / (double)scale, -127, 127);
}

NW_INLINE float nw_f32_from_i8(nw_i8 q, float scale) {
    if (!nw_quant_scale_valid_(scale)) {
        return NAN;
    }
    return scale == 0.0f ? 0.0f : scale * (float)q;
}

NW_INLINE nw_u8 nw_u8_from_f32(float x, float scale, float zp) {
    if (!nw_quant_u8_params_valid_(scale, zp)) {
        return 0;
    }
    if (scale == 0.0f || isnan(x)) {
        return (nw_u8)nw_quant_round_((double)zp, 0, 255);
    }
    if (isinf(x)) {
        return x > 0.0f ? (nw_u8)255 : (nw_u8)0;
    }
    {
        double sr = (double)scale;
        double xr = (double)x;
        double offset = sr * (double)zp;
        int q = nw_quant_round_((xr + offset) / sr, 0, 255);
        /* Correct a candidate around an exact midpoint. This also
         * handles tiny x added to a fractional zero-point under any
         * rounding mode. Encoding is not an inference hot path. */
        while (q > 0) {
            int cmp = nw_quant_u8_cmp_(xr, offset, sr * ((double)q - 0.5));
            if (cmp < 0 || (cmp == 0 && q % 2 != 0)) {
                --q;
            } else {
                break;
            }
        }
        while (q < 255) {
            int cmp = nw_quant_u8_cmp_(xr, offset, sr * ((double)q + 0.5));
            if (cmp > 0 || (cmp == 0 && q % 2 != 0)) {
                ++q;
            } else {
                break;
            }
        }
        return (nw_u8)q;
    }
}

NW_INLINE float nw_f32_from_u8(nw_u8 q, float scale, float zp) {
    if (!nw_quant_u8_params_valid_(scale, zp)) {
        return NAN;
    }
    return scale == 0.0f ? 0.0f : scale * ((float)q - zp);
}

NW_INLINE int8_t nw_i4_from_f32(float x, float scale) {
    if (!nw_quant_scale_valid_(scale) || scale == 0.0f) {
        return 0;
    }
    return (int8_t)nw_quant_round_((double)x / (double)scale, -8, 7);
}

NW_INLINE float nw_f32_from_i4(int8_t q, float scale) {
    if (!nw_quant_scale_valid_(scale)) {
        return NAN;
    }
    return scale == 0.0f ? 0.0f : scale * (float)q;
}

/* Check scale metadata before modifying outputs. Zero scale is valid.
 * No packed bytes are touched here. */
NW_INLINE nw_status nw_i4_scales_check_(const float *scale, size_t n) {
    size_t i;
    if (n > SIZE_MAX / sizeof(float)) {
        return NW_OVERFLOW;
    }
    if (n != 0 && !scale) {
        return NW_INVALID_ARGUMENT;
    }
    for (i = 0; i < n; ++i) {
        if (!nw_quant_scale_valid_(scale[i])) {
            return NW_INVALID_ARGUMENT;
        }
    }
    return NW_OK;
}

NW_INLINE int nw_i4_storage_overlap_(const uint8_t *packed, size_t bytes,
                                      const float *scale, size_t n_scale) {
    return nw_strided_byte_span_overlap(packed, bytes, 1, 1,
                                         scale, n_scale, 1, sizeof(float));
}

typedef struct {
    const uint8_t *packed;
    const float *scale;
    size_t n;
    size_t block;
} nw_cvec_i4;

typedef struct {
    uint8_t *packed;
    float *scale;
    size_t n;
    size_t block;
} nw_vec_i4;

NW_INLINE nw_cvec_i4 nw_vec_i4_as_const(nw_vec_i4 v) {
    nw_cvec_i4 c;
    c.packed = v.packed;
    c.scale = v.scale;
    c.n = v.n;
    c.block = v.block;
    return c;
}

NW_INLINE nw_status nw_cvec_i4_make(nw_cvec_i4 *out,
                                    const uint8_t *packed, size_t packed_bytes,
                                    const float *scale, size_t n_scale,
                                    size_t n, size_t block) {
    size_t need_pack;
    size_t need_scale;
    nw_cvec_i4 v;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (block == 0) {
        return NW_INVALID_ARGUMENT;
    }
    need_pack = nw_i4_packed_bytes(n);
    need_scale = nw_i4_scale_count(n, block);
    if (need_scale > SIZE_MAX / sizeof(float)) {
        return NW_OVERFLOW;
    }
    if (n == 0) {
        if (packed_bytes != 0 || n_scale != 0) {
            return NW_INVALID_ARGUMENT;
        }
        v.packed = packed;
        v.scale = scale;
        v.n = 0;
        v.block = block;
        *out = v;
        return NW_OK;
    }
    if (packed == NULL || scale == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    if (packed_bytes < need_pack || n_scale < need_scale) {
        return NW_INVALID_ARGUMENT;
    }
    v.packed = packed;
    v.scale = scale;
    v.n = n;
    v.block = block;
    *out = v;
    return NW_OK;
}

NW_INLINE nw_status nw_vec_i4_make(nw_vec_i4 *out,
                                   uint8_t *packed, size_t packed_bytes,
                                   float *scale, size_t n_scale,
                                   size_t n, size_t block) {
    nw_cvec_i4 c;
    nw_status st;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    st = nw_cvec_i4_make(&c, packed, packed_bytes, scale, n_scale, n, block);
    if (st != NW_OK) {
        return st;
    }
    if (nw_i4_storage_overlap_(packed, nw_i4_packed_bytes(c.n),
                                 scale, nw_i4_scale_count(c.n, c.block))) {
        return NW_INVALID_ARGUMENT;
    }
    out->packed = packed;
    out->scale = scale;
    out->n = c.n;
    out->block = c.block;
    return NW_OK;
}

typedef struct {
    const uint8_t *packed;
    const float *scale;
    size_t rows;
    size_t cols;
    size_t block;
} nw_cmat_i4;

typedef struct {
    uint8_t *packed;
    float *scale;
    size_t rows;
    size_t cols;
    size_t block;
} nw_mat_i4;

NW_INLINE nw_cmat_i4 nw_mat_i4_as_const(nw_mat_i4 a) {
    nw_cmat_i4 c;
    c.packed = a.packed;
    c.scale = a.scale;
    c.rows = a.rows;
    c.cols = a.cols;
    c.block = a.block;
    return c;
}

NW_INLINE nw_status nw_i4_mat_need_(size_t rows, size_t cols, size_t block,
                                    size_t *need_pack, size_t *need_scale) {
    size_t row_bytes;
    size_t n_scale;
    if (!need_pack || !need_scale) {
        return NW_INVALID_ARGUMENT;
    }
    if (block == 0) {
        return NW_INVALID_ARGUMENT;
    }
    if (rows == 0 || cols == 0) {
        *need_pack = 0;
        *need_scale = 0;
        return NW_OK;
    }
    row_bytes = nw_i4_packed_bytes(cols);
    n_scale = nw_i4_scale_count(cols, block);
    if (nw_mul_size(rows, row_bytes, need_pack) != NW_OK) {
        return NW_OVERFLOW;
    }
    if (nw_mul_size(rows, n_scale, need_scale) != NW_OK ||
        *need_scale > SIZE_MAX / sizeof(float)) {
        return NW_OVERFLOW;
    }
    return NW_OK;
}

NW_INLINE nw_status nw_cmat_i4_make(nw_cmat_i4 *out,
                                    const uint8_t *packed, size_t packed_bytes,
                                    const float *scale, size_t n_scale,
                                    size_t rows, size_t cols, size_t block) {
    size_t need_pack;
    size_t need_scale;
    nw_status st;
    nw_cmat_i4 a;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    st = nw_i4_mat_need_(rows, cols, block, &need_pack, &need_scale);
    if (st != NW_OK) {
        return st;
    }
    if (rows == 0 || cols == 0) {
        if (packed_bytes != 0 || n_scale != 0) {
            return NW_INVALID_ARGUMENT;
        }
        a.packed = packed;
        a.scale = scale;
        a.rows = rows;
        a.cols = cols;
        a.block = block;
        *out = a;
        return NW_OK;
    }
    if (packed == NULL || scale == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    if (packed_bytes < need_pack || n_scale < need_scale) {
        return NW_INVALID_ARGUMENT;
    }
    a.packed = packed;
    a.scale = scale;
    a.rows = rows;
    a.cols = cols;
    a.block = block;
    *out = a;
    return NW_OK;
}

NW_INLINE nw_status nw_mat_i4_make(nw_mat_i4 *out,
                                   uint8_t *packed, size_t packed_bytes,
                                   float *scale, size_t n_scale,
                                   size_t rows, size_t cols, size_t block) {
    nw_cmat_i4 c;
    nw_status st;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    st = nw_cmat_i4_make(&c, packed, packed_bytes, scale, n_scale, rows, cols, block);
    if (st != NW_OK) {
        return st;
    }
    {
        size_t bytes, scales;
        st = nw_i4_mat_need_(c.rows, c.cols, c.block, &bytes, &scales);
        if (st != NW_OK) {
            return st;
        }
        if (nw_i4_storage_overlap_(packed, bytes, scale, scales)) {
            return NW_INVALID_ARGUMENT;
        }
    }
    out->packed = packed;
    out->scale = scale;
    out->rows = c.rows;
    out->cols = c.cols;
    out->block = c.block;
    return NW_OK;
}

NW_INLINE nw_status nw_cvec_i8_check_(nw_cvec_i8 q) {
    if (q.stride < 0) {
        return NW_UNSUPPORTED;
    }
    if (q.n > 0 && q.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    return NW_OK;
}

NW_INLINE nw_status nw_cvec_u8_check_(nw_cvec_u8 q) {
    if (q.stride < 0) {
        return NW_UNSUPPORTED;
    }
    if (q.n > 0 && q.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    return NW_OK;
}

NW_INLINE nw_status nw_cvec_f32_check_q_(nw_cvec_f32 x) {
    if (x.stride < 0) {
        return NW_UNSUPPORTED;
    }
    if (x.n > 0 && x.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    return NW_OK;
}

NW_INLINE nw_status nw_vec_f32_check_q_(nw_vec_f32 y) {
    nw_status st = nw_writable_vec_ok(y.n, y.stride);
    if (st != NW_OK) {
        return st;
    }
    if (y.n > 0 && y.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    return NW_OK;
}

NW_INLINE nw_status nw_cmat_f32_check_q_(nw_cmat_f32 a) {
    if (a.rs < 0 || a.cs < 0) {
        return NW_UNSUPPORTED;
    }
    if ((a.rows > 0 && a.cols > 0) && a.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    return NW_OK;
}

NW_INLINE nw_status nw_mat_f32_check_q_(nw_mat_f32 a) {
    nw_status st = nw_writable_mat_ok(a.rows, a.cols, a.rs, a.cs);
    if (st != NW_OK) {
        return st;
    }
    if ((a.rows > 0 && a.cols > 0) && a.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    return NW_OK;
}

NW_INLINE nw_status nw_cmat_f32_effective_q_(nw_cmat_f32 a, nw_trans t, nw_cmat_f32 *out) {
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (!nw_trans_valid(t)) {
        return NW_INVALID_ARGUMENT;
    }
    if (t == NW_NO_TRANS) {
        *out = a;
        return NW_OK;
    }
    out->data = a.data;
    out->rows = a.cols;
    out->cols = a.rows;
    out->rs = a.cs;
    out->cs = a.rs;
    return NW_OK;
}

NW_INLINE nw_status nw_vec_apply_beta_f32_(nw_vec_f32 y, float beta) {
    size_t i;
    if (beta == 0.0f) {
        for (i = 0; i < y.n; ++i) {
            y.data[(size_t)i * (size_t)y.stride] = 0.0f;
        }
        return NW_OK;
    }
    for (i = 0; i < y.n; ++i) {
        y.data[(size_t)i * (size_t)y.stride] *= beta;
    }
    return NW_OK;
}

NW_INLINE nw_status nw_mat_apply_beta_f32_(nw_mat_f32 c, float beta) {
    size_t i;
    size_t j;
    if (beta == 0.0f) {
        for (i = 0; i < c.rows; ++i) {
            for (j = 0; j < c.cols; ++j) {
                c.data[(size_t)i * (size_t)c.rs + (size_t)j * (size_t)c.cs] = 0.0f;
            }
        }
        return NW_OK;
    }
    for (i = 0; i < c.rows; ++i) {
        for (j = 0; j < c.cols; ++j) {
            c.data[(size_t)i * (size_t)c.rs + (size_t)j * (size_t)c.cs] *= beta;
        }
    }
    return NW_OK;
}

NW_INLINE float nw_dot_f16_unit_(const nw_f16 *NW_RESTRICT q,
                                 const float *NW_RESTRICT x,
                                 size_t n) {
    float acc = 0.0f;
    size_t i = 0;
#if NW_HAS_NEON_F16
    float32x4_t v = vdupq_n_f32(0.0f);
    for (; i < n && n - i >= 4u; i += 4u) {
        uint16x4_t h = vld1_u16(q + i);
        float32x4_t qf = vcvt_f32_f16(vreinterpret_f16_u16(h));
#  if NW_HAS_FMA
        v = vfmaq_f32(v, qf, vld1q_f32(x + i));
#  else
        v = vaddq_f32(v, vmulq_f32(qf, vld1q_f32(x + i)));
#  endif
    }
    {
        float32x2_t s = vadd_f32(vget_low_f32(v), vget_high_f32(v));
        acc = vget_lane_f32(vpadd_f32(s, s), 0);
    }
#elif NW_HAS_F16C
    {
        __m128 v = _mm_setzero_ps();
        for (; i < n && n - i >= 4u; i += 4u) {
            __m128i h = _mm_loadl_epi64((const __m128i *)(const void *)(q + i));
            __m128 qf = _mm_cvtph_ps(h);
#  if NW_HAS_FMA
            v = _mm_fmadd_ps(qf, _mm_loadu_ps(x + i), v);
#  else
            v = _mm_add_ps(v, _mm_mul_ps(qf, _mm_loadu_ps(x + i)));
#  endif
        }
        {
            float tmp[4];
            _mm_storeu_ps(tmp, v);
            acc = tmp[0] + tmp[1] + tmp[2] + tmp[3];
        }
    }
#endif
    for (; i < n; ++i) {
        acc += nw_f32_from_f16(q[i]) * x[i];
    }
    return acc;
}

NW_INLINE float nw_dot_bf16_unit_(const nw_bf16 *NW_RESTRICT q,
                                  const float *NW_RESTRICT x,
                                  size_t n) {
    float acc = 0.0f;
    size_t i;
    for (i = 0; i < n; ++i) {
        acc += nw_f32_from_bf16(q[i]) * x[i];
    }
    return acc;
}

NW_INLINE nw_status nw_vec_amax_f32(nw_cvec_f32 x, float *out) {
    size_t i;
    float m;
    nw_status st;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    st = nw_cvec_f32_check_q_(x);
    if (st != NW_OK) {
        return st;
    }
    m = 0.0f;
    for (i = 0; i < x.n; ++i) {
        float a = nw_abs_f32(x.data[(size_t)i * (size_t)x.stride]);
        if (!isfinite(a)) {
            return NW_NONFINITE;
        }
        if (a > m) {
            m = a;
        }
    }
    *out = m;
    return NW_OK;
}

NW_INLINE nw_status nw_i8_scale_f32(nw_cvec_f32 x, float *scale) {
    nw_status st = nw_vec_amax_f32(x, scale);
    if (st != NW_OK) {
        return st;
    }
    {
        float amax = *scale;
        *scale = amax / 127.0f;
        if (amax != 0.0f && *scale == 0.0f) {
            *scale = FLT_TRUE_MIN;
        }
    }
    return NW_OK;
}

NW_INLINE float nw_dot_i8_unit_(const nw_i8 *NW_RESTRICT q,
                                const float *NW_RESTRICT x, size_t n) {
    return nw_q_dot8_(q, x, n, 1, 0.0f);
}

NW_INLINE float nw_dot_u8_unit_(const nw_u8 *NW_RESTRICT q,
                                const float *NW_RESTRICT x,
                                float zp, size_t n) {
    return nw_q_dot8_(q, x, n, 0, zp);
}

NW_INLINE nw_status nw_convert_i8_to_f32(nw_cvec_i8 q, float scale, nw_vec_f32 y) {
    nw_status st;
    size_t i;
    st = nw_cvec_i8_check_(q);
    if (st != NW_OK) {
        return st;
    }
    st = nw_writable_vec_ok(y.n, y.stride);
    if (st != NW_OK) {
        return st;
    }
    if (y.n > 0 && y.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    if (q.n != y.n) {
        return NW_INVALID_SHAPE;
    }
    if (q.n == 0) {
        return NW_OK;
    }
    if (!nw_quant_scale_valid_(scale)) {
        return NW_INVALID_ARGUMENT;
    }
    if (nw_strided_byte_span_overlap(q.data, q.n, q.stride, sizeof(nw_i8),
                                     y.data, y.n, y.stride, sizeof(float))) {
        return NW_INVALID_ARGUMENT;
    }
    if (scale == 0.0f) {
        for (i = 0; i < y.n; ++i) {
            y.data[(size_t)i * (size_t)y.stride] = 0.0f;
        }
        return NW_OK;
    }
    for (i = 0; i < q.n; ++i) {
        y.data[(size_t)i * (size_t)y.stride] =
            scale * (float)q.data[(size_t)i * (size_t)q.stride];
    }
    return NW_OK;
}

NW_INLINE nw_status nw_convert_f32_to_i8(nw_cvec_f32 x, float scale, nw_vec_i8 q) {
    nw_status st;
    size_t i;
    st = nw_cvec_f32_check_q_(x);
    if (st != NW_OK) {
        return st;
    }
    st = nw_writable_vec_ok(q.n, q.stride);
    if (st != NW_OK) {
        return st;
    }
    if (q.n > 0 && q.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    if (x.n != q.n) {
        return NW_INVALID_SHAPE;
    }
    if (x.n == 0) {
        return NW_OK;
    }
    if (!nw_quant_scale_valid_(scale)) {
        return NW_INVALID_ARGUMENT;
    }
    if (nw_strided_byte_span_overlap(x.data, x.n, x.stride, sizeof(float),
                                     q.data, q.n, q.stride, sizeof(nw_i8))) {
        return NW_INVALID_ARGUMENT;
    }
    if (scale == 0.0f) {
        nw_i8 zero = 0;
        for (i = 0; i < q.n; ++i) {
            q.data[(size_t)i * (size_t)q.stride] = zero;
        }
        return NW_OK;
    }
    for (i = 0; i < x.n; ++i) {
        q.data[(size_t)i * (size_t)q.stride] =
            nw_i8_from_f32(x.data[(size_t)i * (size_t)x.stride], scale);
    }
    return NW_OK;
}

NW_INLINE nw_status nw_convert_u8_to_f32(nw_cvec_u8 q, float scale, float zp, nw_vec_f32 y) {
    nw_status st;
    size_t i;
    st = nw_cvec_u8_check_(q);
    if (st != NW_OK) {
        return st;
    }
    st = nw_writable_vec_ok(y.n, y.stride);
    if (st != NW_OK) {
        return st;
    }
    if (y.n > 0 && y.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    if (q.n != y.n) {
        return NW_INVALID_SHAPE;
    }
    if (q.n == 0) {
        return NW_OK;
    }
    if (!nw_quant_u8_params_valid_(scale, zp)) {
        return NW_INVALID_ARGUMENT;
    }
    if (nw_strided_byte_span_overlap(q.data, q.n, q.stride, sizeof(nw_u8),
                                     y.data, y.n, y.stride, sizeof(float))) {
        return NW_INVALID_ARGUMENT;
    }
    if (scale == 0.0f) {
        for (i = 0; i < y.n; ++i) {
            y.data[(size_t)i * (size_t)y.stride] = 0.0f;
        }
        return NW_OK;
    }
    for (i = 0; i < q.n; ++i) {
        y.data[(size_t)i * (size_t)y.stride] =
            scale * ((float)q.data[(size_t)i * (size_t)q.stride] - zp);
    }
    return NW_OK;
}

NW_INLINE nw_status nw_convert_f32_to_u8(nw_cvec_f32 x, float scale, float zp, nw_vec_u8 q) {
    nw_status st;
    size_t i;
    st = nw_cvec_f32_check_q_(x);
    if (st != NW_OK) {
        return st;
    }
    st = nw_writable_vec_ok(q.n, q.stride);
    if (st != NW_OK) {
        return st;
    }
    if (q.n > 0 && q.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    if (x.n != q.n) {
        return NW_INVALID_SHAPE;
    }
    if (x.n == 0) {
        return NW_OK;
    }
    if (!nw_quant_u8_params_valid_(scale, zp)) {
        return NW_INVALID_ARGUMENT;
    }
    if (nw_strided_byte_span_overlap(x.data, x.n, x.stride, sizeof(float),
                                     q.data, q.n, q.stride, sizeof(nw_u8))) {
        return NW_INVALID_ARGUMENT;
    }
    if (scale == 0.0f) {
        nw_u8 zero = (nw_u8)nw_quant_round_((double)zp, 0, 255);
        for (i = 0; i < q.n; ++i) {
            q.data[(size_t)i * (size_t)q.stride] = zero;
        }
        return NW_OK;
    }
    for (i = 0; i < x.n; ++i) {
        q.data[(size_t)i * (size_t)q.stride] =
            nw_u8_from_f32(x.data[(size_t)i * (size_t)x.stride], scale, zp);
    }
    return NW_OK;
}

NW_INLINE nw_status nw_convert_i4_to_f32(nw_cvec_i4 q, nw_vec_f32 y) {
    nw_status st;
    size_t i;
    size_t packed_n;
    size_t n_scale;
    st = nw_writable_vec_ok(y.n, y.stride);
    if (st != NW_OK) {
        return st;
    }
    if (q.block == 0) {
        return NW_INVALID_ARGUMENT;
    }
    if (q.n > 0 && (q.packed == NULL || q.scale == NULL)) {
        return NW_INVALID_ARGUMENT;
    }
    if (y.n > 0 && y.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    if (q.n != y.n) {
        return NW_INVALID_SHAPE;
    }
    if (q.n == 0) {
        return NW_OK;
    }
    packed_n = nw_i4_packed_bytes(q.n);
    n_scale = nw_i4_scale_count(q.n, q.block);
    if (n_scale > SIZE_MAX / sizeof(float)) {
        return NW_OVERFLOW;
    }
    if (nw_strided_byte_span_overlap(q.packed, packed_n, 1, 1,
                                     y.data, y.n, y.stride, sizeof(float)) ||
        nw_strided_byte_span_overlap(q.scale, n_scale, 1, sizeof(float),
                                     y.data, y.n, y.stride, sizeof(float))) {
        return NW_INVALID_ARGUMENT;
    }
    st = nw_i4_scales_check_(q.scale, n_scale);
    if (st != NW_OK) {
        return st;
    }
    for (i = 0; i < q.n; ++i) {
        float scale = q.scale[i / q.block];
        y.data[(size_t)i * (size_t)y.stride] = scale == 0.0f ? 0.0f :
            scale * (float)nw_i4_get(q.packed, i);
    }
    return NW_OK;
}

NW_INLINE nw_status nw_convert_f32_to_i4(nw_cvec_f32 x, nw_vec_i4 q) {
    nw_status st;
    size_t i;
    size_t b;
    size_t n_scale;
    size_t packed_n;
    st = nw_cvec_f32_check_q_(x);
    if (st != NW_OK) {
        return st;
    }
    if (q.block == 0) {
        return NW_INVALID_ARGUMENT;
    }
    if (q.n > 0 && (q.packed == NULL || q.scale == NULL)) {
        return NW_INVALID_ARGUMENT;
    }
    if (x.n != q.n) {
        return NW_INVALID_SHAPE;
    }
    if (x.n == 0) {
        return NW_OK;
    }
    packed_n = nw_i4_packed_bytes(q.n);
    n_scale = nw_i4_scale_count(q.n, q.block);
    if (n_scale > SIZE_MAX / sizeof(float)) {
        return NW_OVERFLOW;
    }
    if (nw_strided_byte_span_overlap(x.data, x.n, x.stride, sizeof(float),
                                     q.packed, packed_n, 1, 1) ||
        nw_strided_byte_span_overlap(x.data, x.n, x.stride, sizeof(float),
                                     q.scale, n_scale, 1, sizeof(float)) ||
        nw_i4_storage_overlap_(q.packed, packed_n, q.scale, n_scale)) {
        return NW_INVALID_ARGUMENT;
    }
    /* Validate before writing either output. A derived scale cannot encode
     * nonfinite input. Start with defined bytes, including the odd tail. */
    for (i = 0; i < x.n; ++i) {
        if (!isfinite(x.data[(size_t)i * (size_t)x.stride])) {
            return NW_NONFINITE;
        }
    }
    memset(q.packed, 0, packed_n);
    for (b = 0; b < n_scale; ++b) {
        size_t begin = b * q.block;
        size_t end = begin + (q.n - begin < q.block ? q.n - begin : q.block);
        float amax = 0.0f;
        for (i = begin; i < end; ++i) {
            float a = nw_abs_f32(x.data[(size_t)i * (size_t)x.stride]);
            if (a > amax) {
                amax = a;
            }
        }
        q.scale[b] = amax / 7.0f;
        if (amax != 0.0f && q.scale[b] == 0.0f) {
            q.scale[b] = FLT_TRUE_MIN;
        }
        for (i = begin; i < end; ++i) {
            nw_i4_set(q.packed, i,
                      nw_i4_from_f32(x.data[(size_t)i * (size_t)x.stride], q.scale[b]));
        }
    }
    return NW_OK;
}

NW_INLINE nw_status nw_dot_i8_f32(nw_cvec_i8 q, nw_cvec_f32 x, float scale, float *out) {
    nw_status st;
    size_t i;
    float acc;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    st = nw_cvec_f32_check_q_(x);
    if (st != NW_OK) {
        return st;
    }
    if (q.n != x.n) {
        return NW_INVALID_SHAPE;
    }
    if (x.n != 0 && !nw_quant_scale_valid_(scale)) {
        return NW_INVALID_ARGUMENT;
    }
    if (x.n == 0 || scale == 0.0f) {
        *out = 0.0f;
        return NW_OK;
    }
    st = nw_cvec_i8_check_(q);
    if (st != NW_OK) {
        return st;
    }
    if (q.stride == 1 && x.stride == 1) {
        *out = scale * nw_dot_i8_unit_(q.data, x.data, x.n);
        return NW_OK;
    }
    acc = 0.0f;
    for (i = 0; i < x.n; ++i) {
        acc += (float)q.data[(size_t)i * (size_t)q.stride] *
               x.data[(size_t)i * (size_t)x.stride];
    }
    *out = scale * acc;
    return NW_OK;
}

NW_INLINE nw_status nw_dot_u8_f32(nw_cvec_u8 q, nw_cvec_f32 x, float scale, float zp, float *out) {
    nw_status st;
    size_t i;
    float acc;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    st = nw_cvec_f32_check_q_(x);
    if (st != NW_OK) {
        return st;
    }
    if (q.n != x.n) {
        return NW_INVALID_SHAPE;
    }
    if (x.n != 0 && !nw_quant_u8_params_valid_(scale, zp)) {
        return NW_INVALID_ARGUMENT;
    }
    if (x.n == 0 || scale == 0.0f) {
        *out = 0.0f;
        return NW_OK;
    }
    st = nw_cvec_u8_check_(q);
    if (st != NW_OK) {
        return st;
    }
    if (q.stride == 1 && x.stride == 1) {
        *out = scale * nw_dot_u8_unit_(q.data, x.data, zp, x.n);
        return NW_OK;
    }
    acc = 0.0f;
    for (i = 0; i < x.n; ++i) {
        acc += ((float)q.data[(size_t)i * (size_t)q.stride] - zp) *
               x.data[(size_t)i * (size_t)x.stride];
    }
    *out = scale * acc;
    return NW_OK;
}

/* Keep the length check warning-clean on narrow size_t targets. */
NW_INLINE int nw_q_i8_length_ok_(size_t n) {
#if SIZE_MAX > INT64_MAX / 16384
    return n <= (size_t)(INT64_MAX / 16384);
#else
    (void)n;
    return 1;
#endif
}

/* Exact signed-code dot, including -128. All inputs are caller-owned,
 * valid nonnegative-stride views; read-only operands may alias each other.
 * Out must be an aligned int64_t, disjoint from both inputs. No allocation;
 * reentrant on disjoint outputs. Failure leaves out unchanged. Empty dot=0.
 * Reject lengths for which the worst-case sum could exceed INT64_MAX. */
NW_INLINE nw_status nw_dot_i8_i8(nw_cvec_i8 a, nw_cvec_i8 b, int64_t *out) {
    nw_status st;
    int64_t sum = 0;
    if (!out) return NW_INVALID_ARGUMENT;
    if (a.n != b.n) return NW_INVALID_SHAPE;
    if (!nw_q_i8_length_ok_(a.n)) return NW_OVERFLOW;
    st = nw_cvec_i8_check_(a);
    if (st != NW_OK) return st;
    st = nw_cvec_i8_check_(b);
    if (st != NW_OK) return st;
    if (nw_strided_byte_span_overlap(a.data, a.n, a.stride, sizeof(nw_i8),
                                    out, 1, 1, sizeof(*out)) ||
        nw_strided_byte_span_overlap(b.data, b.n, b.stride, sizeof(nw_i8),
                                    out, 1, 1, sizeof(*out))) return NW_INVALID_ARGUMENT;
    if (a.stride == 1 && b.stride == 1) {
        sum = nw_q_dot_i8_exact_(a.data, b.data, a.n);
    } else {
        for (size_t i = 0; i < a.n; ++i)
            sum += (int64_t)a.data[i * (size_t)a.stride] *
                   (int64_t)b.data[i * (size_t)b.stride];
    }
    *out = sum;
    return NW_OK;
}

/* Explicit symmetric INT8 activation GEMV. Caller quantizes x once into
 * their own storage; no implicit approximation of the f32 activation API.
 * y = alpha * a_scale * x_scale * op(a) * x + beta*y.
 * Both scales must be finite and nonnegative for active work. Exact int64
 * sums, binary64 scaling/combination, rounded to f32; results beyond the
 * f32 finite range map to signed infinity. Valid caller-owned views with
 * normal C alignment, no negative strides, no output/input overlap.
 * No allocation; reentrant on disjoint outputs; validation failure leaves
 * y unchanged. Empty output is a no-op. Alpha/scale zero or empty reduction
 * skips unused operands; beta zero never reads y. CONJ_TRANS equals TRANS. */
NW_INLINE nw_status nw_gemv_i8_i8_f32(nw_trans trans, float alpha,
                                      nw_cmat_i8 a, float a_scale,
                                      nw_cvec_i8 x, float x_scale,
                                      float beta, nw_vec_f32 y) {
    nw_status st;
    size_t m, k;
    ptrdiff_t rs, cs;
    if (!nw_trans_valid(trans)) return NW_INVALID_ARGUMENT;
    if (a.rs < 0 || a.cs < 0) return NW_UNSUPPORTED;
    if (a.rows != 0 && a.cols != 0 && !a.data) return NW_INVALID_ARGUMENT;
    st = nw_cvec_i8_check_(x);
    if (st != NW_OK) return st;
    st = nw_vec_f32_check_q_(y);
    if (st != NW_OK) return st;
    m = trans == NW_NO_TRANS ? a.rows : a.cols;
    k = trans == NW_NO_TRANS ? a.cols : a.rows;
    rs = trans == NW_NO_TRANS ? a.rs : a.cs;
    cs = trans == NW_NO_TRANS ? a.cs : a.rs;
    if (m != y.n || k != x.n) return NW_INVALID_SHAPE;
    if (nw_rect_byte_span_overlap(a.data, a.rows, a.cols, a.rs, a.cs, sizeof(nw_i8),
                                  y.data, y.n, 1, y.stride, 0, sizeof(float)) ||
        nw_strided_byte_span_overlap(x.data, x.n, x.stride, sizeof(nw_i8),
                                     y.data, y.n, y.stride, sizeof(float))) return NW_INVALID_ARGUMENT;
    if (m == 0) return NW_OK;
    if (alpha == 0.0f || k == 0) return nw_vec_apply_beta_f32_(y, beta);
    if (!nw_quant_scale_valid_(a_scale) || !nw_quant_scale_valid_(x_scale))
        return NW_INVALID_ARGUMENT;
    if (a_scale == 0.0f || x_scale == 0.0f) return nw_vec_apply_beta_f32_(y, beta);
    if (!nw_q_i8_length_ok_(k)) return NW_OVERFLOW;
    for (size_t i = 0; i < m; ++i) {
        const nw_i8 *row = a.data + i * (size_t)rs;
        float *dest = y.data + i * (size_t)y.stride;
        int64_t sum = 0;
        double value;
        if (cs == 1 && x.stride == 1) {
            sum = nw_q_dot_i8_exact_(row, x.data, k);
        } else {
            for (size_t j = 0; j < k; ++j)
                sum += (int64_t)row[j * (size_t)cs] *
                       (int64_t)x.data[j * (size_t)x.stride];
        }
        value = (double)alpha * (double)a_scale * (double)x_scale * (double)sum;
        if (beta != 0.0f) value += (double)beta * (double)*dest;
        *dest = value > (double)FLT_MAX ? INFINITY :
                value < -(double)FLT_MAX ? -INFINITY : (float)value;
    }
    return NW_OK;
}

/* Inputs and scale metadata are checked by the public operation once. */
NW_INLINE float nw_dot_i4_acc_(nw_cvec_i4 q, nw_cvec_f32 x) {
    size_t b;
    size_t i;
    size_t n_scale = nw_i4_scale_count(q.n, q.block);
    float acc;
    acc = 0.0f;
    for (b = 0; b < n_scale; ++b) {
        float s = q.scale[b];
        float blk = 0.0f;
        size_t begin = b * q.block;
        size_t end = begin + (q.n - begin < q.block ? q.n - begin : q.block);
        if (s == 0.0f) {
            continue;
        }
#if NW_HAS_AVX512 || NW_HAS_AVX2 || NW_HAS_NEON
        if (q.block == 32u && end - begin == 32u && x.stride == 1) {
            blk = nw_q_dot4_block32_(q.packed + begin / 2u, x.data + begin);
        } else
#endif
        for (i = begin; i < end; ++i) {
            blk += (float)nw_i4_get(q.packed, i) *
                   x.data[(size_t)i * (size_t)x.stride];
        }
        acc += s * blk;
    }
    return acc;
}

NW_INLINE nw_status nw_dot_i4_f32(nw_cvec_i4 q, nw_cvec_f32 x, float *out) {
    nw_status st;
    size_t n_scale;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    st = nw_cvec_f32_check_q_(x);
    if (st != NW_OK) {
        return st;
    }
    if (q.block == 0) {
        return NW_INVALID_ARGUMENT;
    }
    if (q.n != x.n) {
        return NW_INVALID_SHAPE;
    }
    if (x.n == 0) {
        *out = 0.0f;
        return NW_OK;
    }
    if (q.packed == NULL || q.scale == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    n_scale = nw_i4_scale_count(q.n, q.block);
    st = nw_i4_scales_check_(q.scale, n_scale);
    if (st != NW_OK) {
        return st;
    }
    *out = nw_dot_i4_acc_(q, x);
    return NW_OK;
}

#define NW_Q_SCALAR nw_f16
#define NW_Q_SFX f16
#define NW_Q_TO_F32(e) nw_f32_from_f16(e)
#define NW_Q_DOT_UNIT(q, x, n) nw_dot_f16_unit_((q), (x), (n))
#include "detail/fused_gen.h"

#define NW_Q_SCALAR nw_bf16
#define NW_Q_SFX bf16
#define NW_Q_TO_F32(e) nw_f32_from_bf16(e)
#define NW_Q_DOT_UNIT(q, x, n) nw_dot_bf16_unit_((q), (x), (n))
#include "detail/fused_gen.h"

#define NW_Q_SCALAR nw_i8
#define NW_Q_SFX i8
#define NW_Q_TO_F32(e) ((float)(e))
#define NW_Q_DOT_UNIT(q, x, n) nw_dot_i8_unit_((q), (x), (n))
#define NW_Q_PARAMS float scale,
#define NW_Q_VALID nw_quant_scale_valid_(scale)
#define NW_Q_SKIP (scale == 0.0f)
#define NW_Q_SCALE(acc) ((acc) * (scale))
#include "detail/fused_gen.h"

#define NW_Q_SCALAR nw_u8
#define NW_Q_SFX u8
#define NW_Q_TO_F32(e) ((float)(e) - (zp))
#define NW_Q_DOT_UNIT(q, x, n) nw_dot_u8_unit_((q), (x), (zp), (n))
#define NW_Q_PARAMS float scale, float zp,
#define NW_Q_VALID nw_quant_u8_params_valid_(scale, zp)
#define NW_Q_SKIP (scale == 0.0f)
#define NW_Q_SCALE(acc) ((acc) * (scale))
#include "detail/fused_gen.h"

NW_INLINE nw_status nw_cmat_i4_row_(nw_cmat_i4 a, size_t r, nw_cvec_i4 *out) {
    size_t row_bytes;
    size_t n_scale;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    if (a.block == 0) {
        return NW_INVALID_ARGUMENT;
    }
    if (r >= a.rows) {
        return NW_INVALID_SHAPE;
    }
    row_bytes = nw_i4_packed_bytes(a.cols);
    n_scale = nw_i4_scale_count(a.cols, a.block);
    out->packed = (a.cols == 0) ? a.packed : a.packed + r * row_bytes;
    out->scale = (n_scale == 0) ? a.scale : a.scale + r * n_scale;
    out->n = a.cols;
    out->block = a.block;
    return NW_OK;
}

NW_INLINE nw_status nw_gemv_i4_f32(nw_trans trans, float alpha, nw_cmat_i4 a,
                                   nw_cvec_f32 x, float beta, nw_vec_f32 y) {
    nw_status st;
    size_t m;
    size_t kdim;
    size_t i;
    size_t kk;
    size_t packed_n;
    size_t n_scale;
    if (!nw_trans_valid(trans)) {
        return NW_INVALID_ARGUMENT;
    }
    if (a.block == 0) {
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
    m = (trans == NW_NO_TRANS) ? a.rows : a.cols;
    kdim = (trans == NW_NO_TRANS) ? a.cols : a.rows;
    if (kdim != x.n || m != y.n) {
        return NW_INVALID_SHAPE;
    }
    if ((a.rows > 0 && a.cols > 0) && (a.packed == NULL || a.scale == NULL)) {
        return NW_INVALID_ARGUMENT;
    }
    st = nw_i4_mat_need_(a.rows, a.cols, a.block, &packed_n, &n_scale);
    if (st != NW_OK) {
        return st;
    }
    if (nw_strided_byte_span_overlap(a.packed, packed_n, 1, 1,
                                     y.data, y.n, y.stride, sizeof(float)) ||
        nw_strided_byte_span_overlap(a.scale, n_scale, 1, sizeof(float),
                                     y.data, y.n, y.stride, sizeof(float)) ||
        nw_strided_byte_span_overlap(x.data, x.n, x.stride, sizeof(float),
                                     y.data, y.n, y.stride, sizeof(float))) {
        return NW_INVALID_ARGUMENT;
    }
    if (y.n == 0) {
        return NW_OK;
    }
    if (alpha == 0.0f || kdim == 0) {
        return nw_vec_apply_beta_f32_(y, beta);
    }
    st = nw_i4_scales_check_(a.scale, n_scale);
    if (st != NW_OK) {
        return st;
    }
    if (trans == NW_NO_TRANS) {
        for (i = 0; i < m; ++i) {
            nw_cvec_i4 row;
            float acc;
            st = nw_cmat_i4_row_(a, i, &row);
            if (st != NW_OK) {
                return st;
            }
            acc = nw_dot_i4_acc_(row, x);
            acc *= alpha;
            if (beta == 0.0f) {
                y.data[(size_t)i * (size_t)y.stride] = acc;
            } else {
                y.data[(size_t)i * (size_t)y.stride] =
                    acc + beta * y.data[(size_t)i * (size_t)y.stride];
            }
        }
        return NW_OK;
    }
    {
        size_t row_bytes = nw_i4_packed_bytes(a.cols);
        size_t nb = nw_i4_scale_count(a.cols, a.block);
        for (i = 0; i < m; ++i) {
            float acc = 0.0f;
            for (kk = 0; kk < kdim; ++kk) {
                float s = a.scale[kk * nb + i / a.block];
                int8_t q;
                if (s == 0.0f) {
                    continue;
                }
                q = nw_i4_get(a.packed + kk * row_bytes, i);
                acc += s * (float)q * x.data[(size_t)kk * (size_t)x.stride];
            }
            acc *= alpha;
            if (beta == 0.0f) {
                y.data[(size_t)i * (size_t)y.stride] = acc;
            } else {
                y.data[(size_t)i * (size_t)y.stride] =
                    acc + beta * y.data[(size_t)i * (size_t)y.stride];
            }
        }
    }
    return NW_OK;
}

NW_INLINE nw_status nw_gemm_i4_f32(nw_trans ta, nw_trans tb, float alpha, nw_cmat_i4 a,
                                   nw_cmat_f32 b, float beta, nw_mat_f32 c) {
    nw_status st;
    nw_cmat_f32 bop;
    size_t m;
    size_t kdim;
    size_t i;
    size_t j;
    size_t packed_n;
    size_t n_scale;
    if (!nw_trans_valid(ta) || !nw_trans_valid(tb)) {
        return NW_INVALID_ARGUMENT;
    }
    if (a.block == 0) {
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
    st = nw_cmat_f32_effective_q_(b, tb, &bop);
    if (st != NW_OK) {
        return st;
    }
    m = (ta == NW_NO_TRANS) ? a.rows : a.cols;
    kdim = (ta == NW_NO_TRANS) ? a.cols : a.rows;
    if (kdim != bop.rows || c.rows != m || c.cols != bop.cols) {
        return NW_INVALID_SHAPE;
    }
    if ((a.rows > 0 && a.cols > 0) && (a.packed == NULL || a.scale == NULL)) {
        return NW_INVALID_ARGUMENT;
    }
    st = nw_i4_mat_need_(a.rows, a.cols, a.block, &packed_n, &n_scale);
    if (st != NW_OK) {
        return st;
    }
    if (nw_rect_byte_span_overlap(a.packed, packed_n, 1, 1, 0, 1,
                                  c.data, c.rows, c.cols, c.rs, c.cs, sizeof(float)) ||
        nw_rect_byte_span_overlap(a.scale, n_scale, 1, 1, 0, sizeof(float),
                                  c.data, c.rows, c.cols, c.rs, c.cs, sizeof(float)) ||
        nw_rect_byte_span_overlap(b.data, b.rows, b.cols, b.rs, b.cs, sizeof(float),
                                  c.data, c.rows, c.cols, c.rs, c.cs, sizeof(float))) {
        return NW_INVALID_ARGUMENT;
    }
    if (c.rows == 0 || c.cols == 0) {
        return NW_OK;
    }
    if (alpha == 0.0f || kdim == 0) {
        return nw_mat_apply_beta_f32_(c, beta);
    }
    st = nw_i4_scales_check_(a.scale, n_scale);
    if (st != NW_OK) {
        return st;
    }
    for (j = 0; j < c.cols; ++j) {
        nw_cvec_f32 bj;
        bj.data = bop.data + (size_t)j * (size_t)bop.cs;
        bj.n = bop.rows;
        bj.stride = bop.rs;
        if (ta == NW_NO_TRANS) {
            for (i = 0; i < m; ++i) {
                nw_cvec_i4 row;
                float acc;
                st = nw_cmat_i4_row_(a, i, &row);
                if (st != NW_OK) {
                    return st;
                }
                acc = nw_dot_i4_acc_(row, bj);
                acc *= alpha;
                if (beta == 0.0f) {
                    c.data[(size_t)i * (size_t)c.rs + (size_t)j * (size_t)c.cs] = acc;
                } else {
                    c.data[(size_t)i * (size_t)c.rs + (size_t)j * (size_t)c.cs] =
                        acc + beta * c.data[(size_t)i * (size_t)c.rs + (size_t)j * (size_t)c.cs];
                }
            }
        } else {
            size_t row_bytes = nw_i4_packed_bytes(a.cols);
            size_t nb = nw_i4_scale_count(a.cols, a.block);
            size_t kk;
            for (i = 0; i < m; ++i) {
                float acc = 0.0f;
                for (kk = 0; kk < kdim; ++kk) {
                    float s = a.scale[kk * nb + i / a.block];
                    int8_t q;
                    if (s == 0.0f) {
                        continue;
                    }
                    q = nw_i4_get(a.packed + kk * row_bytes, i);
                    acc += s * (float)q * bj.data[(size_t)kk * (size_t)bj.stride];
                }
                acc *= alpha;
                if (beta == 0.0f) {
                    c.data[(size_t)i * (size_t)c.rs + (size_t)j * (size_t)c.cs] = acc;
                } else {
                    c.data[(size_t)i * (size_t)c.rs + (size_t)j * (size_t)c.cs] =
                        acc + beta * c.data[(size_t)i * (size_t)c.rs + (size_t)j * (size_t)c.cs];
                }
            }
        }
    }
    return NW_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_QUANT_H */
