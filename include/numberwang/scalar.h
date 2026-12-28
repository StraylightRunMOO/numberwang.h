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

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_SCALAR_H */
