/* Mathbits complex arithmetic on the shared numeric ABI.
 * Public interfaces are ordinary structs; C complex is implementation-only.
 * SPDX-License-Identifier: MIT
 */
#ifndef MATHBITS_COMPLEX_H
#define MATHBITS_COMPLEX_H
#include "number_abi.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Values passed and returned by value; no allocation or borrowed storage.
 * Uses the C implementation's complex/libm semantics, including principal
 * branches and signed zero. No errno/exception or cross-libm bitwise promise.
 * Run with ordinary IEEE rounding and without fast-math. Thread-safe subject
 * to libm and independent floating-point environments. */
#define MB_COMPLEX_DECLARE_(T,R,P) \
    T P##_add(T a,T b); T P##_sub(T a,T b); \
    T P##_mul(T a,T b); T P##_div(T a,T b); \
    T P##_conj(T z); R P##_abs(T z); R P##_arg(T z); \
    T P##_sqrt(T z); T P##_exp(T z); T P##_log(T z); \
    T P##_sin(T z); T P##_cos(T z); T P##_pow(T a,T b);
MB_COMPLEX_DECLARE_(mb_complex32,float,mb_c32)
MB_COMPLEX_DECLARE_(mb_complex64,double,mb_c64)
#undef MB_COMPLEX_DECLARE_
#ifdef __cplusplus
}
#endif
#endif
#if defined(MATHBITS_IMPLEMENTATION) && !defined(MATHBITS_COMPLEX_IMPLEMENTED)
#define MATHBITS_COMPLEX_IMPLEMENTED
#include <complex.h>
#include <string.h>
/* C specifies complex object representation as a two-element array of the
 * corresponding real type. Copy the array, never alias it; this preserves
 * signed zeros and infinities without arithmetic like re + I*im. */
#define MB_COMPLEX_DEFINE_(T,R,P,S) \
    static R _Complex P##_in_(T z) { \
        R parts[2]={z.re,z.im}; R _Complex w; \
        memcpy(&w,parts,sizeof(w)); return w; } \
    static T P##_out_(R _Complex z) { \
        T w={creal##S(z),cimag##S(z)}; return w; } \
    T P##_add(T a,T b) { T z={a.re+b.re,a.im+b.im}; return z; } \
    T P##_sub(T a,T b) { T z={a.re-b.re,a.im-b.im}; return z; } \
    T P##_mul(T a,T b) { return P##_out_(P##_in_(a)*P##_in_(b)); } \
    T P##_div(T a,T b) { return P##_out_(P##_in_(a)/P##_in_(b)); } \
    T P##_conj(T z) { z.im=-z.im; return z; } \
    R P##_abs(T z) { return cabs##S(P##_in_(z)); } \
    R P##_arg(T z) { return carg##S(P##_in_(z)); } \
    T P##_sqrt(T z) { return P##_out_(csqrt##S(P##_in_(z))); } \
    T P##_exp(T z) { return P##_out_(cexp##S(P##_in_(z))); } \
    T P##_log(T z) { return P##_out_(clog##S(P##_in_(z))); } \
    T P##_sin(T z) { return P##_out_(csin##S(P##_in_(z))); } \
    T P##_cos(T z) { return P##_out_(ccos##S(P##_in_(z))); } \
    T P##_pow(T a,T b) { return P##_out_(cpow##S(P##_in_(a),P##_in_(b))); }
MB_COMPLEX_DEFINE_(mb_complex32,float,mb_c32,f)
MB_COMPLEX_DEFINE_(mb_complex64,double,mb_c64,)
#undef MB_COMPLEX_DEFINE_
#endif
