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
#include <complex>
#else
#include <complex.h>
#endif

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

NW_INLINE uint32_t nw_f32_to_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

NW_INLINE float nw_f32_from_bits(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

NW_INLINE int nw_f16_isnan(nw_f16 h) {
    return ((h & 0x7c00u) == 0x7c00u) && ((h & 0x03ffu) != 0u);
}

NW_INLINE int nw_f16_isinf(nw_f16 h) {
    return (h & 0x7fffu) == 0x7c00u;
}

NW_INLINE int nw_bf16_isnan(nw_bf16 h) {
    return ((h & 0x7f80u) == 0x7f80u) && ((h & 0x007fu) != 0u);
}

NW_INLINE int nw_bf16_isinf(nw_bf16 h) {
    return (h & 0x7fffu) == 0x7f80u;
}

/* binary16 <-> binary32. Storage is the IEEE bit pattern, not _Float16.
 * Round-to-nearest-even, including signed zero, subnormals, Inf, and NaN.
 * f16->f32 is exact. NaN payloads keep the top 10 fraction bits; a payload
 * that would collapse to Inf is forced to a NaN. */
NW_INLINE float nw_f32_from_f16(nw_f16 h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = ((uint32_t)h >> 10) & 0x1fu;
    uint32_t mant = (uint32_t)h & 0x3ffu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 127u - 15u + 1u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3ffu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 0x1fu) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    return nw_f32_from_bits(bits);
}

NW_INLINE nw_f16 nw_f16_from_f32(float x) {
    uint32_t f = nw_f32_to_bits(x);
    uint32_t sign = (f >> 16) & 0x8000u;
    uint32_t exp = (f >> 23) & 0xffu;
    uint32_t mant = f & 0x7fffffu;
    int32_t e;
    uint32_t result;
    uint32_t round_bit;
    uint32_t sticky;
    uint32_t sig;
    int shift;

    if (exp == 255u) {
        if (mant == 0u) {
            return (nw_f16)(sign | 0x7c00u);
        }
        result = mant >> 13;
        if (result == 0u) {
            result = 1u;
        }
        return (nw_f16)(sign | 0x7c00u | result);
    }
    if (exp == 0u) {
        return (nw_f16)sign;
    }

    e = (int32_t)exp - 127 + 15;
    if (e >= 31) {
        return (nw_f16)(sign | 0x7c00u);
    }
    if (e <= 0) {
        if (e < -10) {
            return (nw_f16)sign;
        }
        shift = 14 - e;
        sig = mant | 0x800000u;
        result = sig >> (unsigned)shift;
        round_bit = (sig >> (unsigned)(shift - 1)) & 1u;
        sticky = (sig & ((1u << (unsigned)(shift - 1)) - 1u)) != 0u;
        if (round_bit && (sticky || (result & 1u))) {
            result += 1u;
        }
        return (nw_f16)(sign | result);
    }

    result = mant >> 13;
    round_bit = (mant >> 12) & 1u;
    sticky = (mant & 0xfffu) != 0u;
    if (round_bit && (sticky || (result & 1u))) {
        result += 1u;
    }
    if (result == 0x400u) {
        result = 0u;
        e += 1;
        if (e >= 31) {
            return (nw_f16)(sign | 0x7c00u);
        }
    }
    return (nw_f16)(sign | ((uint32_t)e << 10) | result);
}

/* bfloat16 <-> binary32. Decode pads 16 zero bits. Encode is IEEE
 * round-to-nearest-even on the discarded 16 bits; NaNs stay NaNs. */
NW_INLINE float nw_f32_from_bf16(nw_bf16 h) {
    return nw_f32_from_bits(((uint32_t)h) << 16);
}

NW_INLINE nw_bf16 nw_bf16_from_f32(float x) {
    uint32_t u = nw_f32_to_bits(x);
    uint32_t rounding_bias;
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        uint32_t nan_bits = u >> 16;
        if ((nan_bits & 0x007fu) == 0u) {
            nan_bits |= 1u;
        }
        return (nw_bf16)nan_bits;
    }
    rounding_bias = 0x7fffu + ((u >> 16) & 1u);
    u += rounding_bias;
    return (nw_bf16)(u >> 16);
}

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

/* Internal: x*y + u*v as mantissa times 2^exponent, for finite inputs.
 * Separately scale each product, so a tiny component is not discarded
 * just because another component of the same complex number is huge.
 */
NW_INLINE double nw_c64_scaled_dot_(double x, double y, double u, double v,
                                   int *exponent) {
    int ex, ey, eu, ev;
    double p = frexp(x, &ex) * frexp(y, &ey);
    double q = frexp(u, &eu) * frexp(v, &ev);
    int ep = ex + ey, eq = eu + ev;
    if (p == 0.0 && q == 0.0) {
        *exponent = 0;
        return p + q;
    }
    if (p == 0.0) { *exponent = eq; return q; }
    if (q == 0.0) { *exponent = ep; return p; }
    *exponent = ep > eq ? ep : eq;
    return ldexp(p, ep - *exponent) + ldexp(q, eq - *exponent);
}

NW_INLINE nw_c64 nw_c64_div_scaled_(nw_c64 a, nw_c64 b) {
    int er, ei, ed;
    double r = nw_c64_scaled_dot_(a.re, b.re, a.im, b.im, &er);
    double i = nw_c64_scaled_dot_(a.im, b.re, -a.re, b.im, &ei);
    double d = nw_c64_scaled_dot_(b.re, b.re, b.im, b.im, &ed);
    return nw_c64_make(ldexp(r / d, er - ed), ldexp(i / d, ei - ed));
}

NW_INLINE int nw_c64_extreme_(double x) {
    double a = nw_abs_f64(x);
    return a > 1e100 || (a != 0.0 && a < 1e-100);
}

NW_INLINE int nw_c32_extreme_(float x) {
    float a = nw_abs_f32(x);
    return a > 1e10f || (a != 0.0f && a < 1e-10f);
}

/* Complex division, by value, thread-safe and allocation-free.
 * Caller must reject a zero denominator. Finite inputs use Smith in the
 * ordinary exponent range and a scaled path at extreme magnitudes.
 * Nonfinite inputs retain the IEEE arithmetic behavior of the Smith path;
 * no correct-rounding guarantee. The result may overflow/underflow when
 * its mathematical components are outside the representable range.
 */
/* Narrow finite binary64 intermediates without out-of-range C casts. */
NW_INLINE float nw_c32_div_narrow_(double x) {
    if (x > (double)FLT_MAX) return INFINITY;
    if (x < -(double)FLT_MAX) return -INFINITY;
    return (float)x;
}

NW_INLINE nw_c32 nw_c32_div(nw_c32 a, nw_c32 b) {
    nw_c32 z;
    if ((nw_c32_extreme_(a.re) || nw_c32_extreme_(a.im) ||
         nw_c32_extreme_(b.re) || nw_c32_extreme_(b.im)) &&
        nw_c32_isfinite(a) && nw_c32_isfinite(b) && !nw_c32_is_zero(b)) {
        /* Every binary32 component product fits in binary64's exponent
         * range, and its significand product is exact in binary64. */
        double ar = (double)a.re, ai = (double)a.im;
        double br = (double)b.re, bi = (double)b.im;
        double d = br * br + bi * bi;
        return nw_c32_make(nw_c32_div_narrow_((ar * br + ai * bi) / d),
                           nw_c32_div_narrow_((ai * br - ar * bi) / d));
    }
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
    if ((nw_c64_extreme_(a.re) || nw_c64_extreme_(a.im) ||
         nw_c64_extreme_(b.re) || nw_c64_extreme_(b.im)) &&
        nw_c64_isfinite(a) && nw_c64_isfinite(b) && !nw_c64_is_zero(b)) {
        return nw_c64_div_scaled_(a, b);
    }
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

/*
 * Elementary transcedentals: C11 libm / std::complex principal branch,
 * including signed zero. Return by value (libm NaN/Inf). Distinct from
 * D012 dual-number domain statuses. nw_c*_cin_/cout_ are internal.
 */
#ifndef __cplusplus
NW_INLINE float _Complex nw_c32_cin_(nw_c32 z) {
    float parts[2];
    float _Complex w;
    parts[0] = z.re;
    parts[1] = z.im;
    memcpy(&w, parts, sizeof(w));
    return w;
}

NW_INLINE double _Complex nw_c64_cin_(nw_c64 z) {
    double parts[2];
    double _Complex w;
    parts[0] = z.re;
    parts[1] = z.im;
    memcpy(&w, parts, sizeof(w));
    return w;
}

NW_INLINE nw_c32 nw_c32_cout_(float _Complex z) {
    return nw_c32_make(crealf(z), cimagf(z));
}

NW_INLINE nw_c64 nw_c64_cout_(double _Complex z) {
    return nw_c64_make(creal(z), cimag(z));
}

NW_INLINE float nw_c32_arg(nw_c32 z) { return cargf(nw_c32_cin_(z)); }
NW_INLINE double nw_c64_arg(nw_c64 z) { return carg(nw_c64_cin_(z)); }
NW_INLINE nw_c32 nw_c32_sqrt(nw_c32 z) { return nw_c32_cout_(csqrtf(nw_c32_cin_(z))); }
NW_INLINE nw_c64 nw_c64_sqrt(nw_c64 z) { return nw_c64_cout_(csqrt(nw_c64_cin_(z))); }
NW_INLINE nw_c32 nw_c32_exp(nw_c32 z) { return nw_c32_cout_(cexpf(nw_c32_cin_(z))); }
NW_INLINE nw_c64 nw_c64_exp(nw_c64 z) { return nw_c64_cout_(cexp(nw_c64_cin_(z))); }
NW_INLINE nw_c32 nw_c32_log(nw_c32 z) { return nw_c32_cout_(clogf(nw_c32_cin_(z))); }
NW_INLINE nw_c64 nw_c64_log(nw_c64 z) { return nw_c64_cout_(clog(nw_c64_cin_(z))); }
NW_INLINE nw_c32 nw_c32_sin(nw_c32 z) { return nw_c32_cout_(csinf(nw_c32_cin_(z))); }
NW_INLINE nw_c64 nw_c64_sin(nw_c64 z) { return nw_c64_cout_(csin(nw_c64_cin_(z))); }
NW_INLINE nw_c32 nw_c32_cos(nw_c32 z) { return nw_c32_cout_(ccosf(nw_c32_cin_(z))); }
NW_INLINE nw_c64 nw_c64_cos(nw_c64 z) { return nw_c64_cout_(ccos(nw_c64_cin_(z))); }
NW_INLINE nw_c32 nw_c32_pow(nw_c32 a, nw_c32 b) {
    return nw_c32_cout_(cpowf(nw_c32_cin_(a), nw_c32_cin_(b)));
}
NW_INLINE nw_c64 nw_c64_pow(nw_c64 a, nw_c64 b) {
    return nw_c64_cout_(cpow(nw_c64_cin_(a), nw_c64_cin_(b)));
}
#else
NW_INLINE float nw_c32_arg(nw_c32 z) {
    return std::arg(std::complex<float>(z.re, z.im));
}
NW_INLINE double nw_c64_arg(nw_c64 z) {
    return std::arg(std::complex<double>(z.re, z.im));
}
NW_INLINE nw_c32 nw_c32_sqrt(nw_c32 z) {
    std::complex<float> w = std::sqrt(std::complex<float>(z.re, z.im));
    return nw_c32_make(w.real(), w.imag());
}
NW_INLINE nw_c64 nw_c64_sqrt(nw_c64 z) {
    std::complex<double> w = std::sqrt(std::complex<double>(z.re, z.im));
    return nw_c64_make(w.real(), w.imag());
}
NW_INLINE nw_c32 nw_c32_exp(nw_c32 z) {
    std::complex<float> w = std::exp(std::complex<float>(z.re, z.im));
    return nw_c32_make(w.real(), w.imag());
}
NW_INLINE nw_c64 nw_c64_exp(nw_c64 z) {
    std::complex<double> w = std::exp(std::complex<double>(z.re, z.im));
    return nw_c64_make(w.real(), w.imag());
}
NW_INLINE nw_c32 nw_c32_log(nw_c32 z) {
    std::complex<float> w = std::log(std::complex<float>(z.re, z.im));
    return nw_c32_make(w.real(), w.imag());
}
NW_INLINE nw_c64 nw_c64_log(nw_c64 z) {
    std::complex<double> w = std::log(std::complex<double>(z.re, z.im));
    return nw_c64_make(w.real(), w.imag());
}
NW_INLINE nw_c32 nw_c32_sin(nw_c32 z) {
    std::complex<float> w = std::sin(std::complex<float>(z.re, z.im));
    return nw_c32_make(w.real(), w.imag());
}
NW_INLINE nw_c64 nw_c64_sin(nw_c64 z) {
    std::complex<double> w = std::sin(std::complex<double>(z.re, z.im));
    return nw_c64_make(w.real(), w.imag());
}
NW_INLINE nw_c32 nw_c32_cos(nw_c32 z) {
    std::complex<float> w = std::cos(std::complex<float>(z.re, z.im));
    return nw_c32_make(w.real(), w.imag());
}
NW_INLINE nw_c64 nw_c64_cos(nw_c64 z) {
    std::complex<double> w = std::cos(std::complex<double>(z.re, z.im));
    return nw_c64_make(w.real(), w.imag());
}
NW_INLINE nw_c32 nw_c32_pow(nw_c32 a, nw_c32 b) {
    std::complex<float> w = std::pow(std::complex<float>(a.re, a.im),
                                    std::complex<float>(b.re, b.im));
    return nw_c32_make(w.real(), w.imag());
}
NW_INLINE nw_c64 nw_c64_pow(nw_c64 a, nw_c64 b) {
    std::complex<double> w = std::pow(std::complex<double>(a.re, a.im),
                                     std::complex<double>(b.re, b.im));
    return nw_c64_make(w.real(), w.imag());
}
#endif

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_SCALAR_H */

