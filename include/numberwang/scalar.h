/*
 * numberwang - scalar.h
 * Scalar helpers shared by views and later kernels.
 * https://github.com/StraylightRunMOO/numberwang.h
 *
 * License: MIT
 */

#ifndef NUMBERWANG_SCALAR_H
#define NUMBERWANG_SCALAR_H

#include "core.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NW_PI        3.14159265358979323846
#define NW_2PI       6.28318530717958647693
#define NW_PI_2      1.57079632679489661923
#define NW_1_PI      0.31830988618379067154
#define NW_SQRT2     1.41421356237309504880
#define NW_LN2       0.69314718055994530942
#define NW_E         2.71828182845904523536

NW_INLINE float nw_eps_f32(void) { return FLT_EPSILON; }
NW_INLINE double nw_eps_f64(void) { return DBL_EPSILON; }

NW_INLINE float nw_clamp_f32(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

NW_INLINE double nw_clamp_f64(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

NW_INLINE float nw_abs_f32(float x) { return fabsf(x); }
NW_INLINE double nw_abs_f64(double x) { return fabs(x); }

NW_INLINE int nw_isfinite_f32(float x) { return isfinite(x); }
NW_INLINE int nw_isfinite_f64(double x) { return isfinite(x); }

NW_INLINE float nw_hypot_f32(float a, float b) { return hypotf(a, b); }
NW_INLINE double nw_hypot_f64(double a, double b) { return hypot(a, b); }

NW_INLINE float nw_sq_f32(float x) { return x * x; }
NW_INLINE double nw_sq_f64(double x) { return x * x; }

NW_INLINE float nw_min_f32(float a, float b) { return a < b ? a : b; }
NW_INLINE float nw_max_f32(float a, float b) { return a > b ? a : b; }
NW_INLINE double nw_min_f64(double a, double b) { return a < b ? a : b; }
NW_INLINE double nw_max_f64(double a, double b) { return a > b ? a : b; }

NW_INLINE nw_c32 nw_c32_make(float re, float im) {
    nw_c32 z;
    z.re = re;
    z.im = im;
    return z;
}

NW_INLINE nw_c64 nw_c64_make(double re, double im) {
    nw_c64 z;
    z.re = re;
    z.im = im;
    return z;
}

NW_INLINE nw_c32 nw_c32_zero(void) { return nw_c32_make(0.0f, 0.0f); }
NW_INLINE nw_c64 nw_c64_zero(void) { return nw_c64_make(0.0, 0.0); }
NW_INLINE nw_c32 nw_c32_one(void) { return nw_c32_make(1.0f, 0.0f); }
NW_INLINE nw_c64 nw_c64_one(void) { return nw_c64_make(1.0, 0.0); }
NW_INLINE nw_c32 nw_c32_from_real(float re) { return nw_c32_make(re, 0.0f); }
NW_INLINE nw_c64 nw_c64_from_real(double re) { return nw_c64_make(re, 0.0); }

NW_INLINE nw_c32 nw_c32_conj(nw_c32 a) { return nw_c32_make(a.re, -a.im); }
NW_INLINE nw_c64 nw_c64_conj(nw_c64 a) { return nw_c64_make(a.re, -a.im); }
NW_INLINE nw_c32 nw_c32_neg(nw_c32 a) { return nw_c32_make(-a.re, -a.im); }
NW_INLINE nw_c64 nw_c64_neg(nw_c64 a) { return nw_c64_make(-a.re, -a.im); }

NW_INLINE nw_c32 nw_c32_add(nw_c32 a, nw_c32 b) { return nw_c32_make(a.re + b.re, a.im + b.im); }
NW_INLINE nw_c64 nw_c64_add(nw_c64 a, nw_c64 b) { return nw_c64_make(a.re + b.re, a.im + b.im); }
NW_INLINE nw_c32 nw_c32_sub(nw_c32 a, nw_c32 b) { return nw_c32_make(a.re - b.re, a.im - b.im); }
NW_INLINE nw_c64 nw_c64_sub(nw_c64 a, nw_c64 b) { return nw_c64_make(a.re - b.re, a.im - b.im); }

NW_INLINE nw_c32 nw_c32_mul(nw_c32 a, nw_c32 b) {
    return nw_c32_make(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}

NW_INLINE nw_c64 nw_c64_mul(nw_c64 a, nw_c64 b) {
    return nw_c64_make(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}

NW_INLINE nw_c32 nw_c32_scale(nw_c32 a, float s) { return nw_c32_make(a.re * s, a.im * s); }
NW_INLINE nw_c64 nw_c64_scale(nw_c64 a, double s) { return nw_c64_make(a.re * s, a.im * s); }

NW_INLINE float nw_c32_abs2(nw_c32 a) { return a.re * a.re + a.im * a.im; }
NW_INLINE double nw_c64_abs2(nw_c64 a) { return a.re * a.re + a.im * a.im; }
NW_INLINE float nw_c32_abs(nw_c32 a) { return nw_hypot_f32(a.re, a.im); }
NW_INLINE double nw_c64_abs(nw_c64 a) { return nw_hypot_f64(a.re, a.im); }

NW_INLINE int nw_c32_is_zero(nw_c32 a) { return a.re == 0.0f && a.im == 0.0f; }
NW_INLINE int nw_c64_is_zero(nw_c64 a) { return a.re == 0.0 && a.im == 0.0; }
NW_INLINE int nw_c32_isfinite(nw_c32 a) { return isfinite(a.re) && isfinite(a.im); }
NW_INLINE int nw_c64_isfinite(nw_c64 a) { return isfinite(a.re) && isfinite(a.im); }

/* Smith's complex division. Caller must reject a zero denominator. */
NW_INLINE nw_c32 nw_c32_div(nw_c32 a, nw_c32 b) {
    nw_c32 z;
    if (nw_abs_f32(b.re) >= nw_abs_f32(b.im)) {
        float r = b.im / b.re;
        float den = b.re + r * b.im;
        z.re = (a.re + a.im * r) / den;
        z.im = (a.im - a.re * r) / den;
    } else {
        float r = b.re / b.im;
        float den = b.im + r * b.re;
        z.re = (a.re * r + a.im) / den;
        z.im = (a.im * r - a.re) / den;
    }
    return z;
}

NW_INLINE nw_c64 nw_c64_div(nw_c64 a, nw_c64 b) {
    nw_c64 z;
    if (nw_abs_f64(b.re) >= nw_abs_f64(b.im)) {
        double r = b.im / b.re;
        double den = b.re + r * b.im;
        z.re = (a.re + a.im * r) / den;
        z.im = (a.im - a.re * r) / den;
    } else {
        double r = b.re / b.im;
        double den = b.im + r * b.re;
        z.re = (a.re * r + a.im) / den;
        z.im = (a.im * r - a.re) / den;
    }
    return z;
}

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_SCALAR_H */
