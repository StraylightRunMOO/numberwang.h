/*
 * numberwang - config.h
 * Version, platform, SIMD capability flags, compiler attributes.
 * https://github.com/StraylightRunMOO/numberwang.h
 *
 * License: MIT
 */

#ifndef NUMBERWANG_CONFIG_H
#define NUMBERWANG_CONFIG_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NW_VERSION_MAJOR 0
#define NW_VERSION_MINOR 1
#define NW_VERSION_PATCH 0
#define NW_VERSION_STRING "0.1.0"

#define NW_URL "https://github.com/StraylightRunMOO/numberwang.h"

/* ========================================================================
 * Architecture / SIMD capability (detection only; kernels live in backends)
 * ======================================================================== */
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#  define NW_ARCH_X86 1
#else
#  define NW_ARCH_X86 0
#endif

#if defined(__aarch64__) || defined(_M_ARM64) || defined(__arm__) || defined(_M_ARM)
#  define NW_ARCH_ARM 1
#else
#  define NW_ARCH_ARM 0
#endif

#if NW_ARCH_X86 && defined(__AVX512F__)
#  define NW_HAS_AVX512 1
#else
#  define NW_HAS_AVX512 0
#endif

#if NW_ARCH_X86 && defined(__AVX2__)
#  define NW_HAS_AVX2 1
#else
#  define NW_HAS_AVX2 0
#endif

#if NW_ARCH_ARM && (defined(__ARM_NEON) || defined(__ARM_NEON__))
#  define NW_HAS_NEON 1
#else
#  define NW_HAS_NEON 0
#endif

#if defined(__FMA__) || defined(__ARM_FEATURE_FMA)
#  define NW_HAS_FMA 1
#else
#  define NW_HAS_FMA 0
#endif

#if NW_ARCH_X86 && defined(__F16C__)
#  define NW_HAS_F16C 1
#else
#  define NW_HAS_F16C 0
#endif

#if NW_HAS_NEON && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#  define NW_HAS_NEON_F16 1
#else
#  define NW_HAS_NEON_F16 0
#endif

#if NW_HAS_AVX512
#  define NW_SIMD_WIDTH_F32 16
#  define NW_SIMD_WIDTH_F64 8
#elif NW_HAS_AVX2
#  define NW_SIMD_WIDTH_F32 8
#  define NW_SIMD_WIDTH_F64 4
#elif NW_HAS_NEON
#  define NW_SIMD_WIDTH_F32 4
#  if defined(__aarch64__)
#    define NW_SIMD_WIDTH_F64 2
#  else
#    define NW_SIMD_WIDTH_F64 0
#  endif
#else
#  define NW_SIMD_WIDTH_F32 0
#  define NW_SIMD_WIDTH_F64 0
#endif

/* ========================================================================
 * Compiler attributes
 * ======================================================================== */
#if defined(__GNUC__) || defined(__clang__)
#  define NW_INLINE   static inline __attribute__((always_inline))
#  define NW_NOINLINE __attribute__((noinline))
#  define NW_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define NW_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define NW_RESTRICT __restrict
#  define NW_ALIGNED(x) __attribute__((aligned(x)))
#  define NW_UNUSED __attribute__((unused))
#elif defined(_MSC_VER)
#  define NW_INLINE   static __forceinline
#  define NW_NOINLINE __declspec(noinline)
#  define NW_LIKELY(x)   (x)
#  define NW_UNLIKELY(x) (x)
#  define NW_RESTRICT __restrict
#  define NW_ALIGNED(x) __declspec(align(x))
#  define NW_UNUSED
#else
#  define NW_INLINE   static inline
#  define NW_NOINLINE
#  define NW_LIKELY(x)   (x)
#  define NW_UNLIKELY(x) (x)
#  define NW_RESTRICT
#  define NW_ALIGNED(x)
#  define NW_UNUSED
#endif

#ifndef NW_ALIGN
#  define NW_ALIGN 32
#endif

#define NW_CACHE_LINE 64
#define NW_ALIGN_CACHE NW_ALIGNED(NW_CACHE_LINE)

#define NW_PASTE2_(a, b) a##b
#define NW_PASTE2(a, b) NW_PASTE2_(a, b)
#define NW_PASTE3_(a, b, c) a##b##c
#define NW_PASTE3(a, b, c) NW_PASTE3_(a, b, c)
#define NW_PASTE4_(a, b, c, d) a##b##c##d
#define NW_PASTE4(a, b, c, d) NW_PASTE4_(a, b, c, d)

#define NW_STRINGIFY_(x) #x
#define NW_STRINGIFY(x) NW_STRINGIFY_(x)

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_CONFIG_H */
