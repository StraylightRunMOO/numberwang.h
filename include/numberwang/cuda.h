/*
 * numberwang - cuda.h
 * Optional compiled CUDA adapter (P9D). Not part of the umbrella.
 * C11 compiles without CUDA headers. Stubs return NW_UNSUPPORTED
 * unless the program links numberwang::cuda (NW_HAVE_CUDA).
 *
 * CUDA is never AUTO BLAS dispatch. Explicit APIs only (D017).
 * Submission success is not execution success. No silent sync or copy.
 * https://github.com/StraylightRunMOO/numberwang.h
 *
 * License: MIT
 */

#ifndef NUMBERWANG_CUDA_H
#define NUMBERWANG_CUDA_H

#include "view.h"
#include "op.h"
#include "backend.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nw_cuda_ctx nw_cuda_ctx;

typedef enum {
    NW_CUDA_H2D = 0,
    NW_CUDA_D2H = 1,
    NW_CUDA_D2D = 2
} nw_cuda_copy_kind;

typedef struct {
    int device;
    int compute_major;
    int compute_minor;
    int clock_khz;
    size_t total_mem;
    char name[256];
} nw_cuda_device_info;

NW_INLINE uint32_t nw_cuda_caps(void) {
#ifdef NW_HAVE_CUDA
    return NW_CAP_CUDA | NW_CAP_F32 | NW_CAP_F64 |
           NW_CAP_BLAS1 | NW_CAP_BLAS2 | NW_CAP_BLAS3 | NW_CAP_FACTOR;
#else
    return 0u;
#endif
}

NW_INLINE nw_backend_info nw_cuda_backend_info(void) {
    nw_backend_info info;
    info.abi_version = NW_BACKEND_ABI_VERSION;
    info.struct_size = (uint32_t)sizeof(nw_backend_info);
    info.kind = (uint32_t)NW_BACKEND_CUDA;
    info.caps = nw_cuda_caps();
    return info;
}

/* Map a host-copied cuSOLVER potrf info code. 0 success, >0 not PD,
 * <0 illegal argument. Does not require CUDA. */
NW_INLINE nw_status nw_cuda_potrf_status(int host_info) {
    if (host_info == 0) {
        return NW_OK;
    }
    if (host_info > 0) {
        return NW_NOT_POSITIVE_DEFINITE;
    }
    return NW_INVALID_ARGUMENT;
}

#ifdef NW_HAVE_CUDA

int nw_cuda_available(void);
nw_status nw_cuda_query_device(nw_cuda_device_info *out);

/* cuda_stream == NULL creates an owned stream. Non-NULL borrows it
 * (void * is a cudaStream_t). Handles are created here; destroy frees them. */
nw_status nw_cuda_ctx_init(nw_cuda_ctx **out, void *cuda_stream);
nw_status nw_cuda_ctx_destroy(nw_cuda_ctx *ctx);

/* Device / managed / pinned host. malloc/free may synchronize.
 * bytes == 0 stores NULL and returns NW_OK. */
nw_status nw_cuda_malloc(void **ptr, size_t bytes);
nw_status nw_cuda_malloc_managed(void **ptr, size_t bytes);
nw_status nw_cuda_malloc_host(void **ptr, size_t bytes);
nw_status nw_cuda_free(void *ptr);
nw_status nw_cuda_free_host(void *ptr);

/* Async on ctx's stream. Pointers stay live until stream_sync or a
 * recorded event reports done. */
nw_status nw_cuda_memcpy_async(void *dst, const void *src, size_t bytes,
                               nw_cuda_copy_kind kind, nw_cuda_ctx *ctx);
nw_status nw_cuda_stream_sync(nw_cuda_ctx *ctx);

nw_status nw_cuda_event_create(void **event);
nw_status nw_cuda_event_record(nw_cuda_ctx *ctx, void *event);
nw_status nw_cuda_event_query(void *event, int *done);
nw_status nw_cuda_event_destroy(void *event);

/* Device views: contiguous BLAS layout only (col-major rs==1 or
 * row-major cs==1). Mixed gemm layouts are NW_UNSUPPORTED.
 * Positive strides that fit in int. n==0 is a no-op. */
nw_status nw_cuda_axpy_f32(nw_cuda_ctx *ctx, float alpha,
                           nw_cvec_f32 x, nw_vec_f32 y);
nw_status nw_cuda_axpy_f64(nw_cuda_ctx *ctx, double alpha,
                           nw_cvec_f64 x, nw_vec_f64 y);
nw_status nw_cuda_scal_f32(nw_cuda_ctx *ctx, float alpha, nw_vec_f32 x);
nw_status nw_cuda_scal_f64(nw_cuda_ctx *ctx, double alpha, nw_vec_f64 x);
nw_status nw_cuda_gemv_f32(nw_cuda_ctx *ctx, nw_trans t, float alpha,
                           nw_cmat_f32 a, nw_cvec_f32 x, float beta,
                           nw_vec_f32 y);
nw_status nw_cuda_gemv_f64(nw_cuda_ctx *ctx, nw_trans t, double alpha,
                           nw_cmat_f64 a, nw_cvec_f64 x, double beta,
                           nw_vec_f64 y);
nw_status nw_cuda_gemm_f32(nw_cuda_ctx *ctx, nw_trans ta, nw_trans tb,
                           float alpha, nw_cmat_f32 a, nw_cmat_f32 b,
                           float beta, nw_mat_f32 c);
nw_status nw_cuda_gemm_f64(nw_cuda_ctx *ctx, nw_trans ta, nw_trans tb,
                           double alpha, nw_cmat_f64 a, nw_cmat_f64 b,
                           double beta, nw_mat_f64 c);

/* Col-major Cholesky only. Row-major is NW_UNSUPPORTED (no pack).
 * Launch success is not factorization success: copy *dev_info after
 * stream_sync and pass it to nw_cuda_potrf_status. */
nw_status nw_cuda_chol_work_f32(nw_cuda_ctx *ctx, nw_uplo uplo,
                                nw_mat_f32 a, size_t *bytes);
nw_status nw_cuda_chol_work_f64(nw_cuda_ctx *ctx, nw_uplo uplo,
                                nw_mat_f64 a, size_t *bytes);
nw_status nw_cuda_chol_factor_f32(nw_cuda_ctx *ctx, nw_uplo uplo,
                                  nw_mat_f32 a, void *dev_work,
                                  size_t work_bytes, int *dev_info);
nw_status nw_cuda_chol_factor_f64(nw_cuda_ctx *ctx, nw_uplo uplo,
                                  nw_mat_f64 a, void *dev_work,
                                  size_t work_bytes, int *dev_info);

#else /* !NW_HAVE_CUDA */

NW_INLINE int nw_cuda_available(void) {
    return 0;
}

NW_INLINE nw_status nw_cuda_query_device(nw_cuda_device_info *out) {
    (void)out;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_ctx_init(nw_cuda_ctx **out, void *cuda_stream) {
    (void)out;
    (void)cuda_stream;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_ctx_destroy(nw_cuda_ctx *ctx) {
    (void)ctx;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_malloc(void **ptr, size_t bytes) {
    (void)ptr;
    (void)bytes;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_malloc_managed(void **ptr, size_t bytes) {
    (void)ptr;
    (void)bytes;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_malloc_host(void **ptr, size_t bytes) {
    (void)ptr;
    (void)bytes;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_free(void *ptr) {
    (void)ptr;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_free_host(void *ptr) {
    (void)ptr;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_memcpy_async(void *dst, const void *src, size_t bytes,
                                         nw_cuda_copy_kind kind, nw_cuda_ctx *ctx) {
    (void)dst;
    (void)src;
    (void)bytes;
    (void)kind;
    (void)ctx;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_stream_sync(nw_cuda_ctx *ctx) {
    (void)ctx;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_event_create(void **event) {
    (void)event;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_event_record(nw_cuda_ctx *ctx, void *event) {
    (void)ctx;
    (void)event;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_event_query(void *event, int *done) {
    (void)event;
    (void)done;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_event_destroy(void *event) {
    (void)event;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_axpy_f32(nw_cuda_ctx *ctx, float alpha,
                                     nw_cvec_f32 x, nw_vec_f32 y) {
    (void)ctx;
    (void)alpha;
    (void)x;
    (void)y;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_axpy_f64(nw_cuda_ctx *ctx, double alpha,
                                     nw_cvec_f64 x, nw_vec_f64 y) {
    (void)ctx;
    (void)alpha;
    (void)x;
    (void)y;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_scal_f32(nw_cuda_ctx *ctx, float alpha, nw_vec_f32 x) {
    (void)ctx;
    (void)alpha;
    (void)x;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_scal_f64(nw_cuda_ctx *ctx, double alpha, nw_vec_f64 x) {
    (void)ctx;
    (void)alpha;
    (void)x;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_gemv_f32(nw_cuda_ctx *ctx, nw_trans t, float alpha,
                                     nw_cmat_f32 a, nw_cvec_f32 x, float beta,
                                     nw_vec_f32 y) {
    (void)ctx;
    (void)t;
    (void)alpha;
    (void)a;
    (void)x;
    (void)beta;
    (void)y;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_gemv_f64(nw_cuda_ctx *ctx, nw_trans t, double alpha,
                                     nw_cmat_f64 a, nw_cvec_f64 x, double beta,
                                     nw_vec_f64 y) {
    (void)ctx;
    (void)t;
    (void)alpha;
    (void)a;
    (void)x;
    (void)beta;
    (void)y;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_gemm_f32(nw_cuda_ctx *ctx, nw_trans ta, nw_trans tb,
                                     float alpha, nw_cmat_f32 a, nw_cmat_f32 b,
                                     float beta, nw_mat_f32 c) {
    (void)ctx;
    (void)ta;
    (void)tb;
    (void)alpha;
    (void)a;
    (void)b;
    (void)beta;
    (void)c;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_gemm_f64(nw_cuda_ctx *ctx, nw_trans ta, nw_trans tb,
                                     double alpha, nw_cmat_f64 a, nw_cmat_f64 b,
                                     double beta, nw_mat_f64 c) {
    (void)ctx;
    (void)ta;
    (void)tb;
    (void)alpha;
    (void)a;
    (void)b;
    (void)beta;
    (void)c;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_chol_work_f32(nw_cuda_ctx *ctx, nw_uplo uplo,
                                          nw_mat_f32 a, size_t *bytes) {
    (void)ctx;
    (void)uplo;
    (void)a;
    (void)bytes;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_chol_work_f64(nw_cuda_ctx *ctx, nw_uplo uplo,
                                          nw_mat_f64 a, size_t *bytes) {
    (void)ctx;
    (void)uplo;
    (void)a;
    (void)bytes;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_chol_factor_f32(nw_cuda_ctx *ctx, nw_uplo uplo,
                                            nw_mat_f32 a, void *dev_work,
                                            size_t work_bytes, int *dev_info) {
    (void)ctx;
    (void)uplo;
    (void)a;
    (void)dev_work;
    (void)work_bytes;
    (void)dev_info;
    return NW_UNSUPPORTED;
}

NW_INLINE nw_status nw_cuda_chol_factor_f64(nw_cuda_ctx *ctx, nw_uplo uplo,
                                            nw_mat_f64 a, void *dev_work,
                                            size_t work_bytes, int *dev_info) {
    (void)ctx;
    (void)uplo;
    (void)a;
    (void)dev_work;
    (void)work_bytes;
    (void)dev_info;
    return NW_UNSUPPORTED;
}

#endif /* NW_HAVE_CUDA */

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_CUDA_H */
