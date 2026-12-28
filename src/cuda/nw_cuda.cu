/*
 * numberwang - compiled CUDA adapter (P9D)
 * cuBLAS axpy/scal/gemv/gemm and cuSOLVER potrf. C ABI.
 * No silent sync or host/device copy. CUBLAS_PEDANTIC_MATH.
 * https://github.com/StraylightRunMOO/numberwang.h
 *
 * License: MIT
 */

#include "numberwang/cuda.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>

#include <climits>
#include <cstdlib>
#include <cstring>

struct nw_cuda_ctx {
    cudaStream_t stream;
    cublasHandle_t blas;
    cusolverDnHandle_t solver;
    int owns_stream;
    int device;
};

static nw_status map_cuda(cudaError_t e) {
    if (e == cudaSuccess) {
        return NW_OK;
    }
    if (e == cudaErrorMemoryAllocation) {
        return NW_BACKEND_FAILED;
    }
    if (e == cudaErrorInvalidValue) {
        return NW_INVALID_ARGUMENT;
    }
    return NW_BACKEND_FAILED;
}

static nw_status map_cublas(cublasStatus_t e) {
    if (e == CUBLAS_STATUS_SUCCESS) {
        return NW_OK;
    }
    if (e == CUBLAS_STATUS_NOT_SUPPORTED) {
        return NW_UNSUPPORTED;
    }
    if (e == CUBLAS_STATUS_INVALID_VALUE) {
        return NW_INVALID_ARGUMENT;
    }
    return NW_BACKEND_FAILED;
}

static nw_status map_cusolver(cusolverStatus_t e) {
    if (e == CUSOLVER_STATUS_SUCCESS) {
        return NW_OK;
    }
    if (e == CUSOLVER_STATUS_INVALID_VALUE) {
        return NW_INVALID_ARGUMENT;
    }
    if (e == CUSOLVER_STATUS_NOT_SUPPORTED) {
        return NW_UNSUPPORTED;
    }
    return NW_BACKEND_FAILED;
}

static int size_to_int(size_t n, int *out) {
    if (!out || n > (size_t)INT_MAX) {
        return 0;
    }
    *out = (int)n;
    return 1;
}

static int stride_to_int(ptrdiff_t s, int *out) {
    if (s <= 0 || s > (ptrdiff_t)INT_MAX) {
        return 0;
    }
    return size_to_int((size_t)s, out);
}

/* 1 = col-major, 2 = row-major, 0 = neither / overflow. */
static int mat_layout(size_t rows, size_t cols, ptrdiff_t rs, ptrdiff_t cs, int *ld) {
    size_t need;
    (void)cols;
    if (rs == (ptrdiff_t)1) {
        need = rows < (size_t)1 ? (size_t)1 : rows;
        if (cs >= (ptrdiff_t)need && cs <= (ptrdiff_t)INT_MAX) {
            *ld = cs < (ptrdiff_t)1 ? 1 : (int)cs;
            return 1;
        }
    }
    if (cs == (ptrdiff_t)1) {
        need = cols < (size_t)1 ? (size_t)1 : cols;
        if (rs >= (ptrdiff_t)need && rs <= (ptrdiff_t)INT_MAX) {
            *ld = rs < (ptrdiff_t)1 ? 1 : (int)rs;
            return 2;
        }
    }
    return 0;
}

static cublasOperation_t to_op(nw_trans t) {
    if (t == NW_NO_TRANS) {
        return CUBLAS_OP_N;
    }
    if (t == NW_CONJ_TRANS) {
        return CUBLAS_OP_C;
    }
    return CUBLAS_OP_T;
}

static cublasOperation_t flip_op_real(cublasOperation_t op) {
    return (op == CUBLAS_OP_N) ? CUBLAS_OP_T : CUBLAS_OP_N;
}

static cublasFillMode_t to_fill(nw_uplo uplo) {
    return (uplo == NW_UPLO_UPPER) ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
}

static void ctx_teardown(nw_cuda_ctx *ctx) {
    if (!ctx) {
        return;
    }
    if (ctx->solver) {
        (void)cusolverDnDestroy(ctx->solver);
    }
    if (ctx->blas) {
        (void)cublasDestroy(ctx->blas);
    }
    if (ctx->owns_stream && ctx->stream) {
        (void)cudaStreamDestroy(ctx->stream);
    }
    std::free(ctx);
}

static cudaMemcpyKind to_kind(nw_cuda_copy_kind kind, int *ok) {
    *ok = 1;
    if (kind == NW_CUDA_H2D) {
        return cudaMemcpyHostToDevice;
    }
    if (kind == NW_CUDA_D2H) {
        return cudaMemcpyDeviceToHost;
    }
    if (kind == NW_CUDA_D2D) {
        return cudaMemcpyDeviceToDevice;
    }
    *ok = 0;
    return cudaMemcpyDefault;
}

template <typename T>
struct BlasOps;

template <>
struct BlasOps<float> {
    static cublasStatus_t axpy(cublasHandle_t h, int n, const float *a,
                               const float *x, int ix, float *y, int iy) {
        return cublasSaxpy(h, n, a, x, ix, y, iy);
    }
    static cublasStatus_t scal(cublasHandle_t h, int n, const float *a,
                               float *x, int ix) {
        return cublasSscal(h, n, a, x, ix);
    }
    static cublasStatus_t gemv(cublasHandle_t h, cublasOperation_t t,
                               int m, int n, const float *alpha, const float *A,
                               int lda, const float *x, int ix, const float *beta,
                               float *y, int iy) {
        return cublasSgemv(h, t, m, n, alpha, A, lda, x, ix, beta, y, iy);
    }
    static cublasStatus_t gemm(cublasHandle_t h, cublasOperation_t ta,
                               cublasOperation_t tb, int m, int n, int k,
                               const float *alpha, const float *A, int lda,
                               const float *B, int ldb, const float *beta,
                               float *C, int ldc) {
        return cublasSgemm(h, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    }
    static cusolverStatus_t potrf_buf(cusolverDnHandle_t h, cublasFillMode_t uplo,
                                      int n, float *A, int lda, int *lwork) {
        return cusolverDnSpotrf_bufferSize(h, uplo, n, A, lda, lwork);
    }
    static cusolverStatus_t potrf(cusolverDnHandle_t h, cublasFillMode_t uplo,
                                  int n, float *A, int lda, float *work, int lwork,
                                  int *info) {
        return cusolverDnSpotrf(h, uplo, n, A, lda, work, lwork, info);
    }
};

template <>
struct BlasOps<double> {
    static cublasStatus_t axpy(cublasHandle_t h, int n, const double *a,
                               const double *x, int ix, double *y, int iy) {
        return cublasDaxpy(h, n, a, x, ix, y, iy);
    }
    static cublasStatus_t scal(cublasHandle_t h, int n, const double *a,
                               double *x, int ix) {
        return cublasDscal(h, n, a, x, ix);
    }
    static cublasStatus_t gemv(cublasHandle_t h, cublasOperation_t t,
                               int m, int n, const double *alpha, const double *A,
                               int lda, const double *x, int ix, const double *beta,
                               double *y, int iy) {
        return cublasDgemv(h, t, m, n, alpha, A, lda, x, ix, beta, y, iy);
    }
    static cublasStatus_t gemm(cublasHandle_t h, cublasOperation_t ta,
                               cublasOperation_t tb, int m, int n, int k,
                               const double *alpha, const double *A, int lda,
                               const double *B, int ldb, const double *beta,
                               double *C, int ldc) {
        return cublasDgemm(h, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    }
    static cusolverStatus_t potrf_buf(cusolverDnHandle_t h, cublasFillMode_t uplo,
                                      int n, double *A, int lda, int *lwork) {
        return cusolverDnDpotrf_bufferSize(h, uplo, n, A, lda, lwork);
    }
    static cusolverStatus_t potrf(cusolverDnHandle_t h, cublasFillMode_t uplo,
                                  int n, double *A, int lda, double *work, int lwork,
                                  int *info) {
        return cusolverDnDpotrf(h, uplo, n, A, lda, work, lwork, info);
    }
};

template <typename T, typename CVec, typename Vec>
static nw_status axpy_t(nw_cuda_ctx *ctx, T alpha, CVec x, Vec y) {
    nw_status st;
    int n, ix, iy;
    if (!ctx) {
        return NW_INVALID_ARGUMENT;
    }
    if (x.stride < 0 || y.stride < 0) {
        return NW_UNSUPPORTED;
    }
    if ((x.n > 0 && x.data == NULL) || (y.n > 0 && y.data == NULL)) {
        return NW_INVALID_ARGUMENT;
    }
    st = nw_writable_vec_ok(y.n, y.stride);
    if (st != NW_OK) {
        return st;
    }
    if (x.n != y.n) {
        return NW_INVALID_SHAPE;
    }
    if (x.n == 0) {
        return NW_OK;
    }
    if (x.data != y.data || x.stride != y.stride) {
        if (nw_strided_overlap(x.data, x.n, x.stride, y.data, y.n, y.stride, sizeof(T))) {
            return NW_INVALID_ARGUMENT;
        }
    }
    if (!size_to_int(x.n, &n) || !stride_to_int(x.stride, &ix) ||
        !stride_to_int(y.stride, &iy)) {
        return NW_OVERFLOW;
    }
    return map_cublas(BlasOps<T>::axpy(ctx->blas, n, &alpha, x.data, ix, y.data, iy));
}

template <typename T, typename Vec>
static nw_status scal_t(nw_cuda_ctx *ctx, T alpha, Vec x) {
    nw_status st;
    int n, ix;
    if (!ctx) {
        return NW_INVALID_ARGUMENT;
    }
    st = nw_writable_vec_ok(x.n, x.stride);
    if (st != NW_OK) {
        return st;
    }
    if (x.n > 0 && x.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    if (x.n == 0) {
        return NW_OK;
    }
    if (!size_to_int(x.n, &n) || !stride_to_int(x.stride, &ix)) {
        return NW_OVERFLOW;
    }
    return map_cublas(BlasOps<T>::scal(ctx->blas, n, &alpha, x.data, ix));
}

template <typename T, typename CMat, typename CVec, typename Vec>
static nw_status gemv_t(nw_cuda_ctx *ctx, nw_trans t, T alpha, CMat a, CVec x,
                        T beta, Vec y) {
    nw_status st;
    int ld, ix, iy, am, an, layout;
    cublasOperation_t op;
    size_t xneed, yneed;
    if (!ctx) {
        return NW_INVALID_ARGUMENT;
    }
    if (!nw_trans_valid(t)) {
        return NW_INVALID_ARGUMENT;
    }
    if (a.rs < 0 || a.cs < 0 || x.stride < 0 || y.stride < 0) {
        return NW_UNSUPPORTED;
    }
    st = nw_writable_vec_ok(y.n, y.stride);
    if (st != NW_OK) {
        return st;
    }
    if ((a.rows > 0 && a.cols > 0 && a.data == NULL) ||
        (x.n > 0 && x.data == NULL) || (y.n > 0 && y.data == NULL)) {
        return NW_INVALID_ARGUMENT;
    }
    if (t == NW_NO_TRANS) {
        xneed = a.cols;
        yneed = a.rows;
    } else {
        xneed = a.rows;
        yneed = a.cols;
    }
    if (x.n != xneed || y.n != yneed) {
        return NW_INVALID_SHAPE;
    }
    if (yneed == 0) {
        return NW_OK;
    }
    if (nw_rect_span_overlap(a.data, a.rows, a.cols, a.rs, a.cs,
                             y.data, y.n, (size_t)1, y.stride, (ptrdiff_t)0,
                             sizeof(T))) {
        return NW_INVALID_ARGUMENT;
    }
    if (x.data != y.data || x.stride != y.stride) {
        if (nw_strided_overlap(x.data, x.n, x.stride, y.data, y.n, y.stride, sizeof(T))) {
            return NW_INVALID_ARGUMENT;
        }
    }
    layout = mat_layout(a.rows, a.cols, a.rs, a.cs, &ld);
    if (layout == 0) {
        return NW_UNSUPPORTED;
    }
    if (!stride_to_int(x.stride, &ix) || !stride_to_int(y.stride, &iy)) {
        return NW_OVERFLOW;
    }
    if (!size_to_int(a.rows, &am) || !size_to_int(a.cols, &an)) {
        return NW_OVERFLOW;
    }
    op = to_op(t);
    if (layout == 2) {
        op = flip_op_real(op);
        return map_cublas(BlasOps<T>::gemv(ctx->blas, op, an, am, &alpha, a.data, ld,
                                           x.data, ix, &beta, y.data, iy));
    }
    return map_cublas(BlasOps<T>::gemv(ctx->blas, op, am, an, &alpha, a.data, ld,
                                       x.data, ix, &beta, y.data, iy));
}

template <typename T, typename CMat, typename Mat>
static nw_status gemm_t(nw_cuda_ctx *ctx, nw_trans ta, nw_trans tb, T alpha,
                        CMat a, CMat b, T beta, Mat c) {
    nw_status st;
    int lda, ldb, ldc, layout_a, layout_b, layout_c;
    int m, n, k;
    size_t km, kn, kk;
    CMat cc;
    if (!ctx) {
        return NW_INVALID_ARGUMENT;
    }
    if (!nw_trans_valid(ta) || !nw_trans_valid(tb)) {
        return NW_INVALID_ARGUMENT;
    }
    if (a.rs < 0 || a.cs < 0 || b.rs < 0 || b.cs < 0 || c.rs < 0 || c.cs < 0) {
        return NW_UNSUPPORTED;
    }
    st = nw_writable_mat_ok(c.rows, c.cols, c.rs, c.cs);
    if (st != NW_OK) {
        return st;
    }
    if ((a.rows > 0 && a.cols > 0 && a.data == NULL) ||
        (b.rows > 0 && b.cols > 0 && b.data == NULL) ||
        (c.rows > 0 && c.cols > 0 && c.data == NULL)) {
        return NW_INVALID_ARGUMENT;
    }
    km = c.rows;
    kn = c.cols;
    if (ta == NW_NO_TRANS) {
        if (a.rows != km) {
            return NW_INVALID_SHAPE;
        }
        kk = a.cols;
    } else {
        if (a.cols != km) {
            return NW_INVALID_SHAPE;
        }
        kk = a.rows;
    }
    if (tb == NW_NO_TRANS) {
        if (b.rows != kk || b.cols != kn) {
            return NW_INVALID_SHAPE;
        }
    } else {
        if (b.cols != kk || b.rows != kn) {
            return NW_INVALID_SHAPE;
        }
    }
    if (km == 0 || kn == 0) {
        return NW_OK;
    }
    cc.data = c.data;
    cc.rows = c.rows;
    cc.cols = c.cols;
    cc.rs = c.rs;
    cc.cs = c.cs;
    if (nw_rect_span_overlap(a.data, a.rows, a.cols, a.rs, a.cs,
                             cc.data, cc.rows, cc.cols, cc.rs, cc.cs, sizeof(T)) ||
        nw_rect_span_overlap(b.data, b.rows, b.cols, b.rs, b.cs,
                             cc.data, cc.rows, cc.cols, cc.rs, cc.cs, sizeof(T))) {
        return NW_INVALID_ARGUMENT;
    }
    layout_a = mat_layout(a.rows, a.cols, a.rs, a.cs, &lda);
    layout_b = mat_layout(b.rows, b.cols, b.rs, b.cs, &ldb);
    layout_c = mat_layout(c.rows, c.cols, c.rs, c.cs, &ldc);
    if (layout_a == 0 || layout_b == 0 || layout_c == 0) {
        return NW_UNSUPPORTED;
    }
    if (layout_a != layout_b || layout_a != layout_c) {
        return NW_UNSUPPORTED;
    }
    if (!size_to_int(km, &m) || !size_to_int(kn, &n) || !size_to_int(kk, &k)) {
        return NW_OVERFLOW;
    }
    if (layout_a == 2) {
        return map_cublas(BlasOps<T>::gemm(ctx->blas, to_op(tb), to_op(ta), n, m, k,
                                           &alpha, b.data, ldb, a.data, lda, &beta,
                                           c.data, ldc));
    }
    return map_cublas(BlasOps<T>::gemm(ctx->blas, to_op(ta), to_op(tb), m, n, k,
                                       &alpha, a.data, lda, b.data, ldb, &beta,
                                       c.data, ldc));
}

template <typename T, typename Mat>
static nw_status chol_layout(Mat a, nw_uplo uplo, int *n, int *ld) {
    int layout;
    if (!nw_uplo_valid(uplo)) {
        return NW_INVALID_ARGUMENT;
    }
    if (a.rows != a.cols) {
        return NW_INVALID_SHAPE;
    }
    if (a.rs < 0 || a.cs < 0) {
        return NW_UNSUPPORTED;
    }
    if (a.rows > 0 && a.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    if (a.rows == 0) {
        *n = 0;
        *ld = 1;
        return NW_OK;
    }
    layout = mat_layout(a.rows, a.cols, a.rs, a.cs, ld);
    if (layout != 1) {
        return NW_UNSUPPORTED;
    }
    if (!size_to_int(a.rows, n)) {
        return NW_OVERFLOW;
    }
    return NW_OK;
}

template <typename T, typename Mat>
static nw_status chol_work_t(nw_cuda_ctx *ctx, nw_uplo uplo, Mat a, size_t *bytes) {
    nw_status st;
    int n, ld, lwork;
    cusolverStatus_t cs;
    if (!ctx || !bytes) {
        return NW_INVALID_ARGUMENT;
    }
    st = chol_layout<T>(a, uplo, &n, &ld);
    if (st != NW_OK) {
        return st;
    }
    if (n == 0) {
        *bytes = 0;
        return NW_OK;
    }
    cs = BlasOps<T>::potrf_buf(ctx->solver, to_fill(uplo), n, a.data, ld, &lwork);
    if (cs != CUSOLVER_STATUS_SUCCESS) {
        return map_cusolver(cs);
    }
    if (lwork < 0) {
        return NW_BACKEND_FAILED;
    }
    if ((size_t)lwork > SIZE_MAX / sizeof(T)) {
        return NW_OVERFLOW;
    }
    *bytes = (size_t)lwork * sizeof(T);
    return NW_OK;
}

template <typename T, typename Mat>
static nw_status chol_factor_t(nw_cuda_ctx *ctx, nw_uplo uplo, Mat a,
                               void *dev_work, size_t work_bytes, int *dev_info) {
    nw_status st;
    int n, ld, lwork, need;
    size_t need_bytes;
    cusolverStatus_t cs;
    if (!ctx || !dev_info) {
        return NW_INVALID_ARGUMENT;
    }
    st = chol_layout<T>(a, uplo, &n, &ld);
    if (st != NW_OK) {
        return st;
    }
    if (n == 0) {
        return NW_OK;
    }
    cs = BlasOps<T>::potrf_buf(ctx->solver, to_fill(uplo), n, a.data, ld, &need);
    if (cs != CUSOLVER_STATUS_SUCCESS) {
        return map_cusolver(cs);
    }
    if (need < 0) {
        return NW_BACKEND_FAILED;
    }
    if ((size_t)need > SIZE_MAX / sizeof(T)) {
        return NW_OVERFLOW;
    }
    need_bytes = (size_t)need * sizeof(T);
    if (need > 0 && (dev_work == NULL || work_bytes < need_bytes)) {
        return NW_INSUFFICIENT_WORKSPACE;
    }
    if (!size_to_int(work_bytes / sizeof(T), &lwork)) {
        lwork = need;
    }
    if (lwork < need) {
        return NW_INSUFFICIENT_WORKSPACE;
    }
    return map_cusolver(BlasOps<T>::potrf(ctx->solver, to_fill(uplo), n, a.data, ld,
                                          static_cast<T *>(dev_work), need, dev_info));
}

extern "C" {

int nw_cuda_available(void) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        return 0;
    }
    return count > 0;
}

nw_status nw_cuda_query_device(nw_cuda_device_info *out) {
    cudaDeviceProp prop;
    int dev = 0;
    cudaError_t e;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    std::memset(out, 0, sizeof(*out));
    e = cudaGetDevice(&dev);
    if (e != cudaSuccess) {
        return map_cuda(e);
    }
    e = cudaGetDeviceProperties(&prop, dev);
    if (e != cudaSuccess) {
        return map_cuda(e);
    }
    out->device = dev;
    out->compute_major = prop.major;
    out->compute_minor = prop.minor;
    out->clock_khz = prop.clockRate;
    out->total_mem = prop.totalGlobalMem;
    std::strncpy(out->name, prop.name, sizeof(out->name) - 1u);
    out->name[sizeof(out->name) - 1u] = '\0';
    return NW_OK;
}

nw_status nw_cuda_ctx_init(nw_cuda_ctx **out, void *cuda_stream) {
    nw_cuda_ctx *ctx;
    cudaError_t ce;
    cublasStatus_t be;
    cusolverStatus_t se;
    int dev = 0;
    if (!out) {
        return NW_INVALID_ARGUMENT;
    }
    *out = NULL;
    ctx = static_cast<nw_cuda_ctx *>(std::calloc(1, sizeof(*ctx)));
    if (!ctx) {
        return NW_BACKEND_FAILED;
    }
    ce = cudaGetDevice(&dev);
    if (ce != cudaSuccess) {
        ctx_teardown(ctx);
        return map_cuda(ce);
    }
    ctx->device = dev;
    if (cuda_stream) {
        ctx->stream = static_cast<cudaStream_t>(cuda_stream);
        ctx->owns_stream = 0;
    } else {
        ce = cudaStreamCreate(&ctx->stream);
        if (ce != cudaSuccess) {
            ctx_teardown(ctx);
            return map_cuda(ce);
        }
        ctx->owns_stream = 1;
    }
    be = cublasCreate(&ctx->blas);
    if (be != CUBLAS_STATUS_SUCCESS) {
        ctx_teardown(ctx);
        return map_cublas(be);
    }
    be = cublasSetStream(ctx->blas, ctx->stream);
    if (be != CUBLAS_STATUS_SUCCESS) {
        ctx_teardown(ctx);
        return map_cublas(be);
    }
    be = cublasSetMathMode(ctx->blas, CUBLAS_PEDANTIC_MATH);
    if (be != CUBLAS_STATUS_SUCCESS) {
        ctx_teardown(ctx);
        return map_cublas(be);
    }
    se = cusolverDnCreate(&ctx->solver);
    if (se != CUSOLVER_STATUS_SUCCESS) {
        ctx_teardown(ctx);
        return map_cusolver(se);
    }
    se = cusolverDnSetStream(ctx->solver, ctx->stream);
    if (se != CUSOLVER_STATUS_SUCCESS) {
        ctx_teardown(ctx);
        return map_cusolver(se);
    }
    *out = ctx;
    return NW_OK;
}

nw_status nw_cuda_ctx_destroy(nw_cuda_ctx *ctx) {
    ctx_teardown(ctx);
    return NW_OK;
}

nw_status nw_cuda_malloc(void **ptr, size_t bytes) {
    cudaError_t e;
    if (!ptr) {
        return NW_INVALID_ARGUMENT;
    }
    *ptr = NULL;
    if (bytes == 0) {
        return NW_OK;
    }
    e = cudaMalloc(ptr, bytes);
    if (e != cudaSuccess) {
        *ptr = NULL;
        return map_cuda(e);
    }
    return NW_OK;
}

nw_status nw_cuda_malloc_managed(void **ptr, size_t bytes) {
    cudaError_t e;
    if (!ptr) {
        return NW_INVALID_ARGUMENT;
    }
    *ptr = NULL;
    if (bytes == 0) {
        return NW_OK;
    }
    e = cudaMallocManaged(ptr, bytes);
    if (e != cudaSuccess) {
        *ptr = NULL;
        return map_cuda(e);
    }
    return NW_OK;
}

nw_status nw_cuda_malloc_host(void **ptr, size_t bytes) {
    cudaError_t e;
    if (!ptr) {
        return NW_INVALID_ARGUMENT;
    }
    *ptr = NULL;
    if (bytes == 0) {
        return NW_OK;
    }
    e = cudaMallocHost(ptr, bytes);
    if (e != cudaSuccess) {
        *ptr = NULL;
        return map_cuda(e);
    }
    return NW_OK;
}

nw_status nw_cuda_free(void *ptr) {
    return map_cuda(cudaFree(ptr));
}

nw_status nw_cuda_free_host(void *ptr) {
    return map_cuda(cudaFreeHost(ptr));
}

nw_status nw_cuda_memcpy_async(void *dst, const void *src, size_t bytes,
                               nw_cuda_copy_kind kind, nw_cuda_ctx *ctx) {
    cudaMemcpyKind ck;
    int ok = 0;
    if (!ctx) {
        return NW_INVALID_ARGUMENT;
    }
    if (bytes == 0) {
        return NW_OK;
    }
    if (!dst || !src) {
        return NW_INVALID_ARGUMENT;
    }
    ck = to_kind(kind, &ok);
    if (!ok) {
        return NW_INVALID_ARGUMENT;
    }
    return map_cuda(cudaMemcpyAsync(dst, src, bytes, ck, ctx->stream));
}

nw_status nw_cuda_stream_sync(nw_cuda_ctx *ctx) {
    if (!ctx) {
        return NW_INVALID_ARGUMENT;
    }
    return map_cuda(cudaStreamSynchronize(ctx->stream));
}

nw_status nw_cuda_event_create(void **event) {
    cudaEvent_t ev;
    cudaError_t e;
    if (!event) {
        return NW_INVALID_ARGUMENT;
    }
    *event = NULL;
    e = cudaEventCreate(&ev);
    if (e != cudaSuccess) {
        return map_cuda(e);
    }
    *event = static_cast<void *>(ev);
    return NW_OK;
}

nw_status nw_cuda_event_record(nw_cuda_ctx *ctx, void *event) {
    if (!ctx || !event) {
        return NW_INVALID_ARGUMENT;
    }
    return map_cuda(cudaEventRecord(static_cast<cudaEvent_t>(event), ctx->stream));
}

nw_status nw_cuda_event_query(void *event, int *done) {
    cudaError_t e;
    if (!event || !done) {
        return NW_INVALID_ARGUMENT;
    }
    *done = 0;
    e = cudaEventQuery(static_cast<cudaEvent_t>(event));
    if (e == cudaSuccess) {
        *done = 1;
        return NW_OK;
    }
    if (e == cudaErrorNotReady) {
        *done = 0;
        return NW_OK;
    }
    return map_cuda(e);
}

nw_status nw_cuda_event_destroy(void *event) {
    if (!event) {
        return NW_OK;
    }
    return map_cuda(cudaEventDestroy(static_cast<cudaEvent_t>(event)));
}

nw_status nw_cuda_axpy_f32(nw_cuda_ctx *ctx, float alpha, nw_cvec_f32 x, nw_vec_f32 y) {
    return axpy_t<float>(ctx, alpha, x, y);
}

nw_status nw_cuda_axpy_f64(nw_cuda_ctx *ctx, double alpha, nw_cvec_f64 x, nw_vec_f64 y) {
    return axpy_t<double>(ctx, alpha, x, y);
}

nw_status nw_cuda_scal_f32(nw_cuda_ctx *ctx, float alpha, nw_vec_f32 x) {
    return scal_t<float>(ctx, alpha, x);
}

nw_status nw_cuda_scal_f64(nw_cuda_ctx *ctx, double alpha, nw_vec_f64 x) {
    return scal_t<double>(ctx, alpha, x);
}

nw_status nw_cuda_gemv_f32(nw_cuda_ctx *ctx, nw_trans t, float alpha,
                           nw_cmat_f32 a, nw_cvec_f32 x, float beta, nw_vec_f32 y) {
    return gemv_t<float>(ctx, t, alpha, a, x, beta, y);
}

nw_status nw_cuda_gemv_f64(nw_cuda_ctx *ctx, nw_trans t, double alpha,
                           nw_cmat_f64 a, nw_cvec_f64 x, double beta, nw_vec_f64 y) {
    return gemv_t<double>(ctx, t, alpha, a, x, beta, y);
}

nw_status nw_cuda_gemm_f32(nw_cuda_ctx *ctx, nw_trans ta, nw_trans tb,
                           float alpha, nw_cmat_f32 a, nw_cmat_f32 b,
                           float beta, nw_mat_f32 c) {
    return gemm_t<float>(ctx, ta, tb, alpha, a, b, beta, c);
}

nw_status nw_cuda_gemm_f64(nw_cuda_ctx *ctx, nw_trans ta, nw_trans tb,
                           double alpha, nw_cmat_f64 a, nw_cmat_f64 b,
                           double beta, nw_mat_f64 c) {
    return gemm_t<double>(ctx, ta, tb, alpha, a, b, beta, c);
}

nw_status nw_cuda_chol_work_f32(nw_cuda_ctx *ctx, nw_uplo uplo,
                                nw_mat_f32 a, size_t *bytes) {
    return chol_work_t<float>(ctx, uplo, a, bytes);
}

nw_status nw_cuda_chol_work_f64(nw_cuda_ctx *ctx, nw_uplo uplo,
                                nw_mat_f64 a, size_t *bytes) {
    return chol_work_t<double>(ctx, uplo, a, bytes);
}

nw_status nw_cuda_chol_factor_f32(nw_cuda_ctx *ctx, nw_uplo uplo,
                                  nw_mat_f32 a, void *dev_work,
                                  size_t work_bytes, int *dev_info) {
    return chol_factor_t<float>(ctx, uplo, a, dev_work, work_bytes, dev_info);
}

nw_status nw_cuda_chol_factor_f64(nw_cuda_ctx *ctx, nw_uplo uplo,
                                  nw_mat_f64 a, void *dev_work,
                                  size_t work_bytes, int *dev_info) {
    return chol_factor_t<double>(ctx, uplo, a, dev_work, work_bytes, dev_info);
}

} /* extern "C" */
