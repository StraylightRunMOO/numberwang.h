/*
 * numberwang - quant.h
 * INT8 / block INT4 storage, conversion, and mixed f32 dot products.
 * Packed i4 is a Numberwang layout (two's-complement nibbles, low first),
 * not a new ABI dtype and not GGML Q4_0. No fused GEMV/GEMM (D030).
 * https://github.com/StraylightRunMOO/numberwang.h
 *
 * License: MIT
 */

#ifndef NUMBERWANG_QUANT_H
#define NUMBERWANG_QUANT_H

#include "view.h"
#include "scalar.h"

#if NW_HAS_NEON
#  include <arm_neon.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#ifndef NW_I4_BLOCK
#  define NW_I4_BLOCK 32u
#endif

NW_INLINE size_t nw_i4_packed_bytes(size_t n) {
    return (n + 1u) / 2u;
}

NW_INLINE size_t nw_i4_scale_count(size_t n, size_t block) {
    if (n == 0 || block == 0) {
        return 0;
    }
    return (n + block - 1u) / block;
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

NW_INLINE nw_i8 nw_i8_from_f32(float x, float scale) {
    float y;
    float r;
    if (!isfinite(x)) {
        if (isinf(x)) {
            return x > 0.0f ? (nw_i8)127 : (nw_i8)-127;
        }
        return 0;
    }
    if (scale == 0.0f) {
        return 0;
    }
    y = x / scale;
    if (y >= 127.0f) {
        return 127;
    }
    if (y <= -127.0f) {
        return (nw_i8)-127;
    }
    r = nearbyintf(y);
    if (r > 127.0f) {
        return 127;
    }
    if (r < -127.0f) {
        return (nw_i8)-127;
    }
    return (nw_i8)r;
}

NW_INLINE float nw_f32_from_i8(nw_i8 q, float scale) {
    return scale * (float)q;
}

NW_INLINE nw_u8 nw_u8_from_f32(float x, float scale, float zp) {
    float y;
    float r;
    if (!isfinite(x) || scale == 0.0f) {
        if (isinf(x) && scale != 0.0f) {
            return x > 0.0f ? (nw_u8)255 : (nw_u8)0;
        }
        if (zp >= 255.0f) {
            return 255;
        }
        if (zp <= 0.0f) {
            return 0;
        }
        return (nw_u8)nearbyintf(zp);
    }
    y = x / scale + zp;
    if (y >= 255.0f) {
        return 255;
    }
    if (y <= 0.0f) {
        return 0;
    }
    r = nearbyintf(y);
    if (r > 255.0f) {
        return 255;
    }
    if (r < 0.0f) {
        return 0;
    }
    return (nw_u8)r;
}

NW_INLINE float nw_f32_from_u8(nw_u8 q, float scale, float zp) {
    return scale * ((float)q - zp);
}

NW_INLINE int8_t nw_i4_from_f32(float x, float scale) {
    float y;
    float r;
    if (!isfinite(x)) {
        if (isinf(x)) {
            return x > 0.0f ? (int8_t)7 : (int8_t)-8;
        }
        return 0;
    }
    if (scale == 0.0f) {
        return 0;
    }
    y = x / scale;
    if (y >= 7.0f) {
        return 7;
    }
    if (y <= -8.0f) {
        return (int8_t)-8;
    }
    r = nearbyintf(y);
    if (r > 7.0f) {
        return 7;
    }
    if (r < -8.0f) {
        return (int8_t)-8;
    }
    return (int8_t)r;
}

NW_INLINE float nw_f32_from_i4(int8_t q, float scale) {
    return scale * (float)q;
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
    out->packed = packed;
    out->scale = scale;
    out->n = c.n;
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
    *scale = *scale / 127.0f;
    return NW_OK;
}

NW_INLINE float nw_dot_i8_unit_(const nw_i8 *NW_RESTRICT q,
                                const float *NW_RESTRICT x,
                                size_t n) {
    float acc = 0.0f;
    size_t i = 0;
#if NW_HAS_NEON
    float32x4_t v = vdupq_n_f32(0.0f);
    for (; i < n && n - i >= 8u; i += 8u) {
        int16x8_t q16 = vmovl_s8(vld1_s8(q + i));
        float32x4_t qlo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
        float32x4_t qhi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
#  if NW_HAS_FMA
        v = vfmaq_f32(v, qlo, vld1q_f32(x + i));
        v = vfmaq_f32(v, qhi, vld1q_f32(x + i + 4u));
#  else
        v = vaddq_f32(v, vmulq_f32(qlo, vld1q_f32(x + i)));
        v = vaddq_f32(v, vmulq_f32(qhi, vld1q_f32(x + i + 4u)));
#  endif
    }
    {
        float32x2_t s = vadd_f32(vget_low_f32(v), vget_high_f32(v));
        acc = vget_lane_f32(vpadd_f32(s, s), 0);
    }
#endif
    for (; i < n; ++i) {
        acc += (float)q[i] * x[i];
    }
    return acc;
}

NW_INLINE float nw_dot_u8_unit_(const nw_u8 *NW_RESTRICT q,
                                const float *NW_RESTRICT x,
                                float zp, size_t n) {
    float acc = 0.0f;
    size_t i = 0;
#if NW_HAS_NEON
    float32x4_t v = vdupq_n_f32(0.0f);
    float32x4_t vzp = vdupq_n_f32(zp);
    for (; i < n && n - i >= 8u; i += 8u) {
        uint16x8_t q16 = vmovl_u8(vld1_u8(q + i));
        float32x4_t qlo = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(q16))), vzp);
        float32x4_t qhi = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(q16))), vzp);
#  if NW_HAS_FMA
        v = vfmaq_f32(v, qlo, vld1q_f32(x + i));
        v = vfmaq_f32(v, qhi, vld1q_f32(x + i + 4u));
#  else
        v = vaddq_f32(v, vmulq_f32(qlo, vld1q_f32(x + i)));
        v = vaddq_f32(v, vmulq_f32(qhi, vld1q_f32(x + i + 4u)));
#  endif
    }
    {
        float32x2_t s = vadd_f32(vget_low_f32(v), vget_high_f32(v));
        acc = vget_lane_f32(vpadd_f32(s, s), 0);
    }
#endif
    for (; i < n; ++i) {
        acc += ((float)q[i] - zp) * x[i];
    }
    return acc;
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
    if (scale == 0.0f) {
        for (i = 0; i < y.n; ++i) {
            y.data[(size_t)i * (size_t)y.stride] = 0.0f;
        }
        return NW_OK;
    }
    if (nw_strided_byte_span_overlap(q.data, q.n, q.stride, sizeof(nw_i8),
                                     y.data, y.n, y.stride, sizeof(float))) {
        return NW_INVALID_ARGUMENT;
    }
    for (i = 0; i < q.n; ++i) {
        y.data[(size_t)i * (size_t)y.stride] =
            nw_f32_from_i8(q.data[(size_t)i * (size_t)q.stride], scale);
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
    if (nw_strided_byte_span_overlap(x.data, x.n, x.stride, sizeof(float),
                                     q.data, q.n, q.stride, sizeof(nw_i8))) {
        return NW_INVALID_ARGUMENT;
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
    if (scale == 0.0f) {
        for (i = 0; i < y.n; ++i) {
            y.data[(size_t)i * (size_t)y.stride] = 0.0f;
        }
        return NW_OK;
    }
    if (nw_strided_byte_span_overlap(q.data, q.n, q.stride, sizeof(nw_u8),
                                     y.data, y.n, y.stride, sizeof(float))) {
        return NW_INVALID_ARGUMENT;
    }
    for (i = 0; i < q.n; ++i) {
        y.data[(size_t)i * (size_t)y.stride] =
            nw_f32_from_u8(q.data[(size_t)i * (size_t)q.stride], scale, zp);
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
    if (nw_strided_byte_span_overlap(x.data, x.n, x.stride, sizeof(float),
                                     q.data, q.n, q.stride, sizeof(nw_u8))) {
        return NW_INVALID_ARGUMENT;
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
    if (nw_strided_byte_span_overlap(q.packed, packed_n, 1, 1,
                                     y.data, y.n, y.stride, sizeof(float)) ||
        nw_strided_byte_span_overlap(q.scale, nw_i4_scale_count(q.n, q.block), 1, sizeof(float),
                                     y.data, y.n, y.stride, sizeof(float))) {
        return NW_INVALID_ARGUMENT;
    }
    for (i = 0; i < q.n; ++i) {
        y.data[(size_t)i * (size_t)y.stride] =
            nw_f32_from_i4(nw_i4_get(q.packed, i), q.scale[i / q.block]);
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
    if (nw_strided_byte_span_overlap(x.data, x.n, x.stride, sizeof(float),
                                     q.packed, packed_n, 1, 1) ||
        nw_strided_byte_span_overlap(x.data, x.n, x.stride, sizeof(float),
                                     q.scale, n_scale, 1, sizeof(float))) {
        return NW_INVALID_ARGUMENT;
    }
    for (b = 0; b < n_scale; ++b) {
        size_t begin = b * q.block;
        size_t end = begin + q.block;
        float amax = 0.0f;
        if (end > q.n) {
            end = q.n;
        }
        for (i = begin; i < end; ++i) {
            float a = nw_abs_f32(x.data[(size_t)i * (size_t)x.stride]);
            if (a > amax) {
                amax = a;
            }
        }
        q.scale[b] = amax / 7.0f;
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

NW_INLINE nw_status nw_dot_i4_f32(nw_cvec_i4 q, nw_cvec_f32 x, float *out) {
    nw_status st;
    size_t b;
    size_t i;
    size_t n_scale;
    float acc;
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
    acc = 0.0f;
    for (b = 0; b < n_scale; ++b) {
        float s = q.scale[b];
        float blk = 0.0f;
        size_t begin = b * q.block;
        size_t end = begin + q.block;
        if (s == 0.0f) {
            continue;
        }
        if (end > q.n) {
            end = q.n;
        }
        for (i = begin; i < end; ++i) {
            blk += (float)nw_i4_get(q.packed, i) *
                   x.data[(size_t)i * (size_t)x.stride];
        }
        acc += s * blk;
    }
    *out = acc;
    return NW_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_QUANT_H */
