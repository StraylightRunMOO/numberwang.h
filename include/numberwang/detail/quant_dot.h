/*
 * Internal quantized unit-stride reductions. Compile-time ISA selection,
 * unaligned loads, scalar tails. Included by quant.h.
 */
#ifndef NUMBERWANG_DETAIL_QUANT_DOT_H
#define NUMBERWANG_DETAIL_QUANT_DOT_H

#if NW_HAS_AVX512
NW_INLINE __m512 nw_q_cvt16_(const void *p, int signed_codes) {
    __m128i v = _mm_loadu_si128((const __m128i *)p);
    return _mm512_cvtepi32_ps(signed_codes ? _mm512_cvtepi8_epi32(v)
                                         : _mm512_cvtepu8_epi32(v));
}
#elif NW_HAS_AVX2
NW_INLINE __m256 nw_q_cvt8_(const void *p, int signed_codes) {
    __m128i v = _mm_loadl_epi64((const __m128i *)p);
    return _mm256_cvtepi32_ps(signed_codes ? _mm256_cvtepi8_epi32(v)
                                         : _mm256_cvtepu8_epi32(v));
}
NW_INLINE __m256 nw_q_muladd8_(__m256 a, __m256 b, __m256 c) {
#if NW_HAS_FMA
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}
NW_INLINE float nw_q_sum8_(__m256 a) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}
#elif NW_HAS_NEON
NW_INLINE float32x4_t nw_q_muladd4_(float32x4_t a, float32x4_t b, float32x4_t c) {
#if NW_HAS_FMA
    return vfmaq_f32(c, a, b);
#else
    return vaddq_f32(c, vmulq_f32(a, b));
#endif
}
NW_INLINE float nw_q_sum4_(float32x4_t a) {
    float32x2_t s = vadd_f32(vget_low_f32(a), vget_high_f32(a));
    return vget_lane_f32(vpadd_f32(s, s), 0);
}
NW_INLINE void nw_q_cvt_neon8_(const uint8_t *p, int signed_codes,
                               float32x4_t *lo, float32x4_t *hi) {
    uint8x8_t v = vld1_u8(p);
    if (signed_codes) {
        int16x8_t w = vmovl_s8(vreinterpret_s8_u8(v));
        *lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w)));
        *hi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w)));
    } else {
        uint16x8_t w = vmovl_u8(v);
        *lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(w)));
        *hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(w)));
    }
}
#endif

/* signed_codes is constant at call sites. U8 permits any finite floating
 * zero point, so subtract before multiplication (not a bias correction
 * after the reduction). Quantization scales are applied by the caller. */
NW_INLINE float nw_q_dot8_(const void *codes, const float *x,
                            size_t n, int signed_codes, float zp) {
    const uint8_t *q = (const uint8_t *)codes;
    size_t i = 0;
    float acc = 0.0f;
#if NW_HAS_AVX512
    __m512 a = _mm512_setzero_ps(), b = a, c = a, d = a;
    __m512 z = _mm512_set1_ps(zp);
    for (; n - i >= 64u; i += 64u) {
        a = _mm512_fmadd_ps(_mm512_sub_ps(nw_q_cvt16_(q+i, signed_codes), z), _mm512_loadu_ps(x+i), a);
        b = _mm512_fmadd_ps(_mm512_sub_ps(nw_q_cvt16_(q+i+16u, signed_codes), z), _mm512_loadu_ps(x+i+16u), b);
        c = _mm512_fmadd_ps(_mm512_sub_ps(nw_q_cvt16_(q+i+32u, signed_codes), z), _mm512_loadu_ps(x+i+32u), c);
        d = _mm512_fmadd_ps(_mm512_sub_ps(nw_q_cvt16_(q+i+48u, signed_codes), z), _mm512_loadu_ps(x+i+48u), d);
    }
    a = _mm512_add_ps(_mm512_add_ps(a, b), _mm512_add_ps(c, d));
    for (; n - i >= 16u; i += 16u) {
        a = _mm512_fmadd_ps(_mm512_sub_ps(nw_q_cvt16_(q+i, signed_codes), z), _mm512_loadu_ps(x+i), a);
    }
    acc = _mm512_reduce_add_ps(a);
#elif NW_HAS_AVX2
    __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
    __m256 z = _mm256_set1_ps(zp);
    for (; n - i >= 32u; i += 32u) {
        a = nw_q_muladd8_(_mm256_sub_ps(nw_q_cvt8_(q+i, signed_codes), z), _mm256_loadu_ps(x+i), a);
        b = nw_q_muladd8_(_mm256_sub_ps(nw_q_cvt8_(q+i+8u, signed_codes), z), _mm256_loadu_ps(x+i+8u), b);
        c = nw_q_muladd8_(_mm256_sub_ps(nw_q_cvt8_(q+i+16u, signed_codes), z), _mm256_loadu_ps(x+i+16u), c);
        d = nw_q_muladd8_(_mm256_sub_ps(nw_q_cvt8_(q+i+24u, signed_codes), z), _mm256_loadu_ps(x+i+24u), d);
    }
    a = _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d));
    for (; n - i >= 8u; i += 8u) {
        a = nw_q_muladd8_(_mm256_sub_ps(nw_q_cvt8_(q+i, signed_codes), z), _mm256_loadu_ps(x+i), a);
    }
    acc = nw_q_sum8_(a);
#elif NW_HAS_NEON
    float32x4_t a = vdupq_n_f32(0.0f), b = a, c = a, d = a;
    float32x4_t z = vdupq_n_f32(zp);
    for (; n - i >= 16u; i += 16u) {
        float32x4_t l, h;
        nw_q_cvt_neon8_(q+i, signed_codes, &l, &h);
        a = nw_q_muladd4_(vsubq_f32(l, z), vld1q_f32(x+i), a);
        b = nw_q_muladd4_(vsubq_f32(h, z), vld1q_f32(x+i+4u), b);
        nw_q_cvt_neon8_(q+i+8u, signed_codes, &l, &h);
        c = nw_q_muladd4_(vsubq_f32(l, z), vld1q_f32(x+i+8u), c);
        d = nw_q_muladd4_(vsubq_f32(h, z), vld1q_f32(x+i+12u), d);
    }
    a = vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d));
    for (; n - i >= 8u; i += 8u) {
        float32x4_t l, h;
        nw_q_cvt_neon8_(q+i, signed_codes, &l, &h);
        a = nw_q_muladd4_(vsubq_f32(l, z), vld1q_f32(x+i), a);
        a = nw_q_muladd4_(vsubq_f32(h, z), vld1q_f32(x+i+4u), a);
    }
    acc = nw_q_sum4_(a);
#endif
    for (; i < n; ++i) {
        float v = signed_codes ? (float)((const nw_i8 *)codes)[i] : (float)q[i];
        acc += (v - zp) * x[i];
    }
    return acc;
}

#if NW_HAS_AVX512 || NW_HAS_AVX2 || NW_HAS_NEON
/* Exactly 16 packed bytes and 32 floats. Keep the unscaled block reduction
 * separate: multiplying codes by their scale first changes overflow and
 * underflow behavior. No read of a partial or zero-scale block here. */
NW_INLINE float nw_q_dot4_block32_(const uint8_t *q, const float *x) {
#if NW_HAS_AVX512 || NW_HAS_AVX2
    __m128i v = _mm_loadu_si128((const __m128i *)(const void *)q);
    __m128i mask = _mm_set1_epi8(15), sign = _mm_set1_epi8(8);
    __m128i lo = _mm_and_si128(v, mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
    lo = _mm_sub_epi8(_mm_xor_si128(lo, sign), sign);
    hi = _mm_sub_epi8(_mm_xor_si128(hi, sign), sign);
    v = _mm_unpacklo_epi8(lo, hi);
    hi = _mm_unpackhi_epi8(lo, hi);
#  if NW_HAS_AVX512
    __m512 a = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v)), _mm512_loadu_ps(x));
    __m512 b = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), _mm512_loadu_ps(x+16u));
    return _mm512_reduce_add_ps(_mm512_add_ps(a, b));
#  else
    __m256 a = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)), _mm256_loadu_ps(x));
    __m256 b = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v, 8))), _mm256_loadu_ps(x+8u));
    __m256 c = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_loadu_ps(x+16u));
    __m256 d = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), _mm256_loadu_ps(x+24u));
    return nw_q_sum8_(_mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d)));
#  endif
#else
    uint8x16_t v = vld1q_u8(q), mask = vdupq_n_u8(15), sign = vdupq_n_u8(8);
    uint8x16_t lo = vsubq_u8(veorq_u8(vandq_u8(v, mask), sign), sign);
    uint8x16_t hi = vsubq_u8(veorq_u8(vshrq_n_u8(v, 4), sign), sign);
    uint8x16x2_t z = vzipq_u8(lo, hi);
    float32x4_t a = vdupq_n_f32(0.0f), b = a;
    for (size_t j = 0; j < 2u; ++j) {
        int8x16_t w = vreinterpretq_s8_u8(z.val[j]);
        int16x8_t l = vmovl_s8(vget_low_s8(w)), h = vmovl_s8(vget_high_s8(w));
        const float *p = x + j * 16u;
        a = nw_q_muladd4_(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l))), vld1q_f32(p), a);
        b = nw_q_muladd4_(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l))), vld1q_f32(p+4u), b);
        a = nw_q_muladd4_(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h))), vld1q_f32(p+8u), a);
        b = nw_q_muladd4_(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h))), vld1q_f32(p+12u), b);
    }
    return nw_q_sum4_(vaddq_f32(a, b));
#endif
}
#endif

/* Exact signed 8-bit dot. Flush vector accumulators every 32768 elements:
 * even all -128 operands cannot overflow a signed 32-bit lane. The public
 * caller bounds the entire dot by INT64_MAX / 16384. */
NW_INLINE int64_t nw_q_dot_i8_exact_(const nw_i8 *a, const nw_i8 *b, size_t n) {
    size_t i = 0;
    int64_t sum = 0;
#if NW_HAS_AVX512 && defined(__AVX512VNNI__)
    /* VPDPBUSD is unsigned x signed. Bias a by 128 and subtract exactly
     * the dot of the bias with b. Never use the saturating instruction. */
    const __m512i bias = _mm512_set1_epi32(-2139062144);
    while (n - i >= 64u) {
        size_t end = i + ((n - i < 32768u ? n - i : 32768u) / 64u) * 64u;
        __m512i p = _mm512_setzero_si512(), correction = p;
        int32_t lanes[16];
        for (; i < end; i += 64u) {
            __m512i av = _mm512_loadu_si512((const void *)(a+i));
            __m512i bv = _mm512_loadu_si512((const void *)(b+i));
            p = _mm512_dpbusd_epi32(p, _mm512_xor_si512(av, bias), bv);
            correction = _mm512_dpbusd_epi32(correction, bias, bv);
        }
        _mm512_storeu_si512((void *)lanes, _mm512_sub_epi32(p, correction));
        for (size_t j = 0; j < 16u; ++j) sum += (int64_t)lanes[j];
    }
#elif NW_HAS_AVX2
    while (n - i >= 16u) {
        size_t end = i + ((n - i < 32768u ? n - i : 32768u) / 16u) * 16u;
        __m256i p = _mm256_setzero_si256();
        int32_t lanes[8];
        for (; i < end; i += 16u) {
            __m128i av = _mm_loadu_si128((const __m128i *)(const void *)(a+i));
            __m128i bv = _mm_loadu_si128((const __m128i *)(const void *)(b+i));
            p = _mm256_add_epi32(p, _mm256_madd_epi16(_mm256_cvtepi8_epi16(av), _mm256_cvtepi8_epi16(bv)));
        }
        _mm256_storeu_si256((__m256i *)(void *)lanes, p);
        for (size_t j = 0; j < 8u; ++j) sum += (int64_t)lanes[j];
    }
#elif NW_HAS_NEON
    while (n - i >= 16u) {
        size_t end = i + ((n - i < 32768u ? n - i : 32768u) / 16u) * 16u;
        int32x4_t p = vdupq_n_s32(0);
        int32_t lanes[4];
        for (; i < end; i += 16u) {
            int8x16_t av = vld1q_s8(a+i), bv = vld1q_s8(b+i);
#  if defined(__ARM_FEATURE_DOTPROD)
            p = vdotq_s32(p, av, bv);
#  else
            p = vpadalq_s16(p, vmull_s8(vget_low_s8(av), vget_low_s8(bv)));
            p = vpadalq_s16(p, vmull_s8(vget_high_s8(av), vget_high_s8(bv)));
#  endif
        }
        vst1q_s32(lanes, p);
        for (size_t j = 0; j < 4u; ++j) sum += (int64_t)lanes[j];
    }
#endif
    for (; i < n; ++i) sum += (int64_t)a[i] * (int64_t)b[i];
    return sum;
}
#endif
