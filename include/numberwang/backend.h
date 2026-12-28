/*
 * numberwang - backend.h
 * Versioned backend capability contract. Scalar reference BLAS (P2),
 * dense factorizations (P3), geometry (P4), differentiation (P5),
 * ODE integration (P6), matrix functions / Krylov (P7), and
 * optimization (P8). P9 adds ISA, optional CBLAS, optional CUDA, and
 * optional LAPACK capability bits. CUDA is not AUTO BLAS dispatch.
 * D029 adds F16/BF16 storage-conversion caps (not BLAS precisions).
 * D030 adds I8/I4 quantized-dot caps. D031 fused dequant GEMV/GEMM
 * uses those storage caps (not a new bit, not CUDA half).
 * https://github.com/StraylightRunMOO/numberwang.h
 *
 * License: MIT
 */

#ifndef NUMBERWANG_BACKEND_H
#define NUMBERWANG_BACKEND_H

#include "core.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NW_BACKEND_ABI_VERSION 1u

typedef enum {
    NW_BACKEND_SCALAR = 1,
    NW_BACKEND_ISA = 2,
    NW_BACKEND_CBLAS = 3,
    NW_BACKEND_LAPACK = 4,
    NW_BACKEND_CUDA = 5
} nw_backend_kind;

/* Compile-time BLAS dispatch. These are macros so #if can see them. */
#define NW_BLAS_AUTO   0
#define NW_BLAS_SCALAR 1
#define NW_BLAS_ISA    2
#define NW_BLAS_CBLAS  3
#ifndef NW_BLAS_BACKEND
#  define NW_BLAS_BACKEND NW_BLAS_AUTO
#endif

/* Compile-time LAPACK dispatch for factorizations. Macros so #if can see them. */
#define NW_LAPACK_AUTO   0
#define NW_LAPACK_SCALAR 1
#define NW_LAPACK_LAPACK 2
#ifndef NW_LAPACK_BACKEND
#  define NW_LAPACK_BACKEND NW_LAPACK_AUTO
#endif

enum {
    NW_CAP_F32 = 1u << 0,
    NW_CAP_F64 = 1u << 1,
    NW_CAP_C32 = 1u << 2,
    NW_CAP_C64 = 1u << 3,
    NW_CAP_BLAS1 = 1u << 4,
    NW_CAP_BLAS2 = 1u << 5,
    NW_CAP_BLAS3 = 1u << 6,
    NW_CAP_FACTOR = 1u << 7,
    NW_CAP_GEOM = 1u << 8,
    NW_CAP_AD = 1u << 9,
    NW_CAP_ODE = 1u << 10,
    NW_CAP_FUNM = 1u << 11,
    NW_CAP_KRYLOV = 1u << 12,
    NW_CAP_OPTIM = 1u << 13,
    NW_CAP_ISA = 1u << 14,
    NW_CAP_CBLAS = 1u << 15,
    NW_CAP_CUDA = 1u << 16,
    NW_CAP_LAPACK = 1u << 17,
    NW_CAP_F16 = 1u << 18,
    NW_CAP_BF16 = 1u << 19,
    NW_CAP_I8 = 1u << 20,
    NW_CAP_I4 = 1u << 21
};

typedef struct {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t kind;
    uint32_t caps;
} nw_backend_info;

NW_INLINE uint32_t nw_backend_scalar_caps(void) {
    return NW_CAP_F32 | NW_CAP_F64 | NW_CAP_C32 | NW_CAP_C64 |
           NW_CAP_BLAS1 | NW_CAP_BLAS2 | NW_CAP_BLAS3 | NW_CAP_FACTOR |
           NW_CAP_GEOM | NW_CAP_AD | NW_CAP_ODE |
           NW_CAP_FUNM | NW_CAP_KRYLOV | NW_CAP_OPTIM |
           NW_CAP_F16 | NW_CAP_BF16 | NW_CAP_I8 | NW_CAP_I4;
}

NW_INLINE nw_backend_info nw_backend_scalar_info(void) {
    nw_backend_info info;
    info.abi_version = NW_BACKEND_ABI_VERSION;
    info.struct_size = (uint32_t)sizeof(nw_backend_info);
    info.kind = (uint32_t)NW_BACKEND_SCALAR;
    info.caps = nw_backend_scalar_caps();
    return info;
}

NW_INLINE uint32_t nw_backend_active_caps(void) {
    uint32_t caps = nw_backend_scalar_caps();
#if NW_HAS_NEON || NW_HAS_AVX512 || NW_HAS_AVX2
    caps |= NW_CAP_ISA;
#endif
#ifdef NW_HAVE_CBLAS
    caps |= NW_CAP_CBLAS;
#endif
#ifdef NW_HAVE_LAPACK
    caps |= NW_CAP_LAPACK;
#endif
    return caps;
}

NW_INLINE nw_backend_info nw_backend_active_info(void) {
    nw_backend_info info;
    info.abi_version = NW_BACKEND_ABI_VERSION;
    info.struct_size = (uint32_t)sizeof(nw_backend_info);
    info.caps = nw_backend_active_caps();
#if NW_BLAS_BACKEND == NW_BLAS_CBLAS
    info.kind = (uint32_t)NW_BACKEND_CBLAS;
#elif NW_BLAS_BACKEND == NW_BLAS_ISA
    info.kind = (uint32_t)NW_BACKEND_ISA;
#elif NW_BLAS_BACKEND == NW_BLAS_SCALAR
    info.kind = (uint32_t)NW_BACKEND_SCALAR;
#elif defined(NW_HAVE_CBLAS)
    info.kind = (uint32_t)NW_BACKEND_CBLAS;
#elif NW_HAS_NEON || NW_HAS_AVX512 || NW_HAS_AVX2
    info.kind = (uint32_t)NW_BACKEND_ISA;
#else
    info.kind = (uint32_t)NW_BACKEND_SCALAR;
#endif
    return info;
}

#ifdef __cplusplus
#  define NW_TLS thread_local
#elif defined(_MSC_VER)
#  define NW_TLS __declspec(thread)
#else
#  define NW_TLS _Thread_local
#endif

/* Last kernel that accepted a BLAS/LAPACK op in this TU/thread. 0 = none. */
NW_INLINE nw_backend_kind *nw_last_dispatch_slot_(void) {
    static NW_TLS nw_backend_kind kind;
    return &kind;
}

NW_INLINE void nw_note_dispatch(nw_backend_kind kind) {
    *nw_last_dispatch_slot_() = kind;
}

NW_INLINE nw_backend_kind nw_last_dispatch(void) {
    return *nw_last_dispatch_slot_();
}

#undef NW_TLS

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_BACKEND_H */
