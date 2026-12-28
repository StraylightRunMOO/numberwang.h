/*
 * numberwang - detail/isa.h
 * Compile-time SIMD detection and intrinsic includes.
 * Kernels live in blas_isa_gen.h. No illegal-instruction risk: these
 * headers are only pulled when the compiler already defines the ISA.
 */

#ifndef NUMBERWANG_DETAIL_ISA_H
#define NUMBERWANG_DETAIL_ISA_H

#include "../config.h"

#if NW_HAS_NEON
#  include <arm_neon.h>
#endif
#if NW_HAS_AVX512 || NW_HAS_AVX2
#  include <immintrin.h>
#endif

#if NW_HAS_NEON && (defined(__aarch64__) || defined(_M_ARM64))
#  define NW_HAS_NEON_F64 1
#else
#  define NW_HAS_NEON_F64 0
#endif

#define NW_HAS_ISA_F32 ((NW_HAS_NEON) || (NW_HAS_AVX512) || (NW_HAS_AVX2))
#define NW_HAS_ISA_F64 ((NW_HAS_NEON_F64) || (NW_HAS_AVX512) || (NW_HAS_AVX2))

#endif /* NUMBERWANG_DETAIL_ISA_H */
