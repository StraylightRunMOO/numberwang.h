/*
 * numberwang - convert.h
 * Strided f16/bf16 <-> f32 conversion. Storage encodings, not arithmetic.
 * No hidden allocation. Overlapping byte spans are rejected.
 * https://github.com/StraylightRunMOO/numberwang.h
 *
 * License: MIT
 */

#ifndef NUMBERWANG_CONVERT_H
#define NUMBERWANG_CONVERT_H

#include "view.h"
#include "scalar.h"

#if NW_HAS_NEON_F16
#  include <arm_neon.h>
#endif
#if NW_HAS_F16C
#  include <immintrin.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

NW_INLINE void nw_convert_unit_f16_to_f32_(float *NW_RESTRICT dst,
                                           const nw_f16 *NW_RESTRICT src,
                                           size_t n) {
    size_t i = 0;
#if NW_HAS_NEON_F16
    for (; i < n && n - i >= 4u; i += 4u) {
        uint16x4_t h = vld1_u16(src + i);
        vst1q_f32(dst + i, vcvt_f32_f16(vreinterpret_f16_u16(h)));
    }
#elif NW_HAS_F16C
    for (; i < n && n - i >= 4u; i += 4u) {
        __m128i h = _mm_loadl_epi64((const __m128i *)(const void *)(src + i));
        _mm_storeu_ps(dst + i, _mm_cvtph_ps(h));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = nw_f32_from_f16(src[i]);
    }
}

NW_INLINE void nw_convert_unit_f32_to_f16_(nw_f16 *NW_RESTRICT dst,
                                           const float *NW_RESTRICT src,
                                           size_t n) {
    size_t i = 0;
#if NW_HAS_NEON_F16
    for (; i < n && n - i >= 4u; i += 4u) {
        float16x4_t h = vcvt_f16_f32(vld1q_f32(src + i));
        vst1_u16(dst + i, vreinterpret_u16_f16(h));
    }
#elif NW_HAS_F16C
    for (; i < n && n - i >= 4u; i += 4u) {
        __m128i h = _mm_cvtps_ph(_mm_loadu_ps(src + i),
                                 _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storel_epi64((__m128i *)(void *)(dst + i), h);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = nw_f16_from_f32(src[i]);
    }
}

#define NW_SRC_SCALAR nw_f16
#define NW_DST_SCALAR float
#define NW_SRC_SFX f16
#define NW_DST_SFX f32
#define NW_CVT nw_f32_from_f16
#define NW_CVT_UNIT(dst, src, n) nw_convert_unit_f16_to_f32_((dst), (src), (n))
#include "detail/convert_gen.h"

#define NW_SRC_SCALAR float
#define NW_DST_SCALAR nw_f16
#define NW_SRC_SFX f32
#define NW_DST_SFX f16
#define NW_CVT nw_f16_from_f32
#define NW_CVT_UNIT(dst, src, n) nw_convert_unit_f32_to_f16_((dst), (src), (n))
#include "detail/convert_gen.h"

#define NW_SRC_SCALAR nw_bf16
#define NW_DST_SCALAR float
#define NW_SRC_SFX bf16
#define NW_DST_SFX f32
#define NW_CVT nw_f32_from_bf16
#include "detail/convert_gen.h"

#define NW_SRC_SCALAR float
#define NW_DST_SCALAR nw_bf16
#define NW_SRC_SFX f32
#define NW_DST_SFX bf16
#define NW_CVT nw_bf16_from_f32
#include "detail/convert_gen.h"

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_CONVERT_H */
