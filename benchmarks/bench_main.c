#define _POSIX_C_SOURCE 200809L
#define NW_IMPLEMENTATION
#include "numberwang/numberwang.h"
#ifdef NW_HAVE_CUDA
#include "numberwang/cuda.h"
#endif
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <sys/utsname.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static const char *kind_name(uint32_t kind) {
    switch (kind) {
    case NW_BACKEND_SCALAR: return "scalar";
    case NW_BACKEND_ISA:    return "isa";
    case NW_BACKEND_CBLAS:  return "cblas";
    case NW_BACKEND_LAPACK: return "lapack";
    case NW_BACKEND_CUDA:   return "cuda";
    default:                return "unknown";
    }
}

static const char *blas_backend_name(void) {
#if NW_BLAS_BACKEND == NW_BLAS_SCALAR
    return "SCALAR";
#elif NW_BLAS_BACKEND == NW_BLAS_ISA
    return "ISA";
#elif NW_BLAS_BACKEND == NW_BLAS_CBLAS
    return "CBLAS";
#else
    return "AUTO";
#endif
}

static const char *lapack_backend_name(void) {
#if NW_LAPACK_BACKEND == NW_LAPACK_SCALAR
    return "SCALAR";
#elif NW_LAPACK_BACKEND == NW_LAPACK_LAPACK
    return "LAPACK";
#else
    return "AUTO";
#endif
}

static void report(const char *name, int reps, double seconds, double flop) {
    printf("wangbench %-22s %7d  %8.3f ms", name, reps, seconds * 1e3);
    if (flop > 0.0 && seconds > 0.0) {
        printf("  %7.2f Gflop/s", flop / seconds / 1e9);
    }
    printf("\n");
}

static void banner(void) {
    struct utsname u;
    nw_backend_info info = nw_backend_active_info();
    memset(&u, 0, sizeof(u));
    (void)uname(&u);
    printf("wangbench %s\n", NW_VERSION_STRING);
    printf("host %s %s %s\n", u.machine, u.sysname, u.release);
    printf("arch arm=%d x86=%d neon=%d avx2=%d avx512=%d fma=%d simd_f32=%d simd_f64=%d\n",
           NW_ARCH_ARM, NW_ARCH_X86, NW_HAS_NEON, NW_HAS_AVX2, NW_HAS_AVX512,
           NW_HAS_FMA, NW_SIMD_WIDTH_F32, NW_SIMD_WIDTH_F64);
    printf("backend kind=%s (%u) caps=0x%x\n",
           kind_name(info.kind), info.kind, info.caps);
    printf("compile cblas=%d lapack=%d cuda=%d blas=%s lapack_dispatch=%s\n",
#ifdef NW_HAVE_CBLAS
           1,
#else
           0,
#endif
#ifdef NW_HAVE_LAPACK
           1,
#else
           0,
#endif
#ifdef NW_HAVE_CUDA
           1,
#else
           0,
#endif
           blas_backend_name(), lapack_backend_name());
}

static void bench_workspace(void) {
    unsigned char storage[1 << 16];
    nw_workspace ws;
    void *p;
    static void *volatile sink;
    int i;
    double t0, t1;
    const int reps = 100000;

    if (nw_workspace_init(&ws, storage, sizeof(storage), 32) != NW_OK) {
        fprintf(stderr, "workspace init failed\n");
        return;
    }
    t0 = now_s();
    for (i = 0; i < reps; ++i) {
        nw_workspace_reset(&ws);
        (void)nw_workspace_alloc(&ws, 64, 32, &p);
        sink = p;
        (void)nw_workspace_alloc(&ws, 128, 16, &p);
        sink = p;
    }
    t1 = now_s();
    if (sink == NULL) {
        t1 = t0;
    }
    report("workspace bump", reps, t1 - t0, 0.0);
}

static void bench_axpy(void) {
    enum { N = 1 << 16 };
    static float x[N];
    static float y[N];
    nw_vec_f32 vx, vy;
    const int reps = 400;
    int k;
    double t0, t1;

    for (k = 0; k < N; ++k) {
        x[k] = 1.0f;
        y[k] = 0.5f;
    }
    if (nw_vec_f32_from_span(&vx, x, (size_t)N) != NW_OK ||
        nw_vec_f32_from_span(&vy, y, (size_t)N) != NW_OK) {
        fprintf(stderr, "axpy view failed\n");
        return;
    }
    (void)nw_axpy_f32(1.0001f, nw_vec_f32_as_const(vx), vy);
    t0 = now_s();
    for (k = 0; k < reps; ++k) {
        (void)nw_axpy_f32(1.0001f, nw_vec_f32_as_const(vx), vy);
    }
    t1 = now_s();
    report("axpy 64k f32", reps, t1 - t0,
           (double)reps * (double)N);
}

static void bench_gemv(void) {
    enum { N = 256 };
    static float A[N * N];
    static float x[N];
    static float y[N];
    nw_mat_f32 a;
    nw_vec_f32 vy;
    nw_cvec_f32 vx;
    const int reps = 400;
    int k;
    double t0, t1;

    for (k = 0; k < N * N; ++k) {
        A[k] = (float)(k % 17);
    }
    for (k = 0; k < N; ++k) {
        x[k] = 1.0f;
        y[k] = 0.0f;
    }
    if (nw_mat_f32_from_rowmajor(&a, A, N, N) != NW_OK ||
        nw_vec_f32_from_span(&vy, y, (size_t)N) != NW_OK ||
        nw_cvec_f32_from_span(&vx, x, (size_t)N) != NW_OK) {
        fprintf(stderr, "gemv view failed\n");
        return;
    }
    (void)nw_gemv_f32(NW_NO_TRANS, 1.0f, nw_mat_f32_as_const(a), vx, 0.0f, vy);
    t0 = now_s();
    for (k = 0; k < reps; ++k) {
        (void)nw_gemv_f32(NW_NO_TRANS, 1.0f, nw_mat_f32_as_const(a), vx, 0.0f, vy);
    }
    t1 = now_s();
    report("gemv 256 f32", reps, t1 - t0,
           2.0 * (double)reps * (double)N * (double)N);
}

static void bench_gemm(int n, int reps, const char *label) {
    float *A, *B, *C;
    nw_mat_f32 a, b, c;
    int k;
    double t0, t1;
    size_t nn = (size_t)n * (size_t)n;

    A = (float *)malloc(nn * sizeof(float));
    B = (float *)malloc(nn * sizeof(float));
    C = (float *)malloc(nn * sizeof(float));
    if (!A || !B || !C) {
        fprintf(stderr, "gemm alloc failed\n");
        free(A);
        free(B);
        free(C);
        return;
    }
    for (k = 0; k < n * n; ++k) {
        A[k] = (float)(k % 17);
        B[k] = (float)((k * 3) % 13);
        C[k] = 0.0f;
    }
    if (nw_mat_f32_from_rowmajor(&a, A, (size_t)n, (size_t)n) != NW_OK ||
        nw_mat_f32_from_rowmajor(&b, B, (size_t)n, (size_t)n) != NW_OK ||
        nw_mat_f32_from_rowmajor(&c, C, (size_t)n, (size_t)n) != NW_OK) {
        fprintf(stderr, "gemm view failed\n");
        free(A);
        free(B);
        free(C);
        return;
    }
    (void)nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                      nw_mat_f32_as_const(a), nw_mat_f32_as_const(b),
                      0.0f, c);
    t0 = now_s();
    for (k = 0; k < reps; ++k) {
        (void)nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                          nw_mat_f32_as_const(a), nw_mat_f32_as_const(b),
                          0.0f, c);
    }
    t1 = now_s();
    report(label, reps, t1 - t0,
           2.0 * (double)reps * (double)n * (double)n * (double)n);
    free(A);
    free(B);
    free(C);
}

static void bench_chol(void) {
    enum { N = 64 };
    float A[N * N];
    float L[N * N];
    nw_mat_f32 a, l;
    const int reps = 200;
    int i, j, k;
    double t0, t1;

    for (i = 0; i < N; ++i) {
        for (j = 0; j < N; ++j) {
            A[i * N + j] = (i == j) ? (float)(N + 1) : 1.0f;
        }
    }
    if (nw_mat_f32_from_rowmajor(&a, A, N, N) != NW_OK ||
        nw_mat_f32_from_rowmajor(&l, L, N, N) != NW_OK) {
        fprintf(stderr, "chol view failed\n");
        return;
    }
    memcpy(L, A, sizeof(A));
    if (nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(a), l) != NW_OK) {
        fprintf(stderr, "chol warmup failed\n");
        return;
    }
    t0 = now_s();
    for (k = 0; k < reps; ++k) {
        memcpy(L, A, sizeof(A));
        (void)nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(a), l);
    }
    t1 = now_s();
    report("chol 64 f32", reps, t1 - t0,
           (1.0 / 3.0) * (double)reps * (double)N * (double)N * (double)N);
}

#ifdef NW_HAVE_CUDA
static void bench_cuda(void) {
    nw_cuda_ctx *ctx = NULL;
    nw_cuda_device_info dev;
    enum { N = 256, AXN = 1 << 16 };
    float *hA = NULL, *hB = NULL, *hC = NULL, *hx = NULL, *hy = NULL;
    float *dA = NULL, *dB = NULL, *dC = NULL, *dx = NULL, *dy = NULL;
    nw_mat_f32 da, db, dc;
    nw_vec_f32 vy;
    nw_cvec_f32 vx;
    const int gemm_reps = 200;
    const int axpy_reps = 400;
    int k;
    double t0, t1;
    size_t nn = (size_t)N * (size_t)N;

    if (!nw_cuda_available() || nw_cuda_query_device(&dev) != NW_OK) {
        printf("wangbench cuda                skip (no device)\n");
        return;
    }
    printf("cuda device %d %s sm_%d%d mem=%zu\n",
           dev.device, dev.name, dev.compute_major, dev.compute_minor,
           dev.total_mem);
    if (nw_cuda_ctx_init(&ctx, NULL) != NW_OK) {
        printf("wangbench cuda                skip (ctx init)\n");
        return;
    }

    hA = (float *)malloc(nn * sizeof(float));
    hB = (float *)malloc(nn * sizeof(float));
    hC = (float *)malloc(nn * sizeof(float));
    hx = (float *)malloc((size_t)AXN * sizeof(float));
    hy = (float *)malloc((size_t)AXN * sizeof(float));
    if (!hA || !hB || !hC || !hx || !hy ||
        nw_cuda_malloc((void **)&dA, nn * sizeof(float)) != NW_OK ||
        nw_cuda_malloc((void **)&dB, nn * sizeof(float)) != NW_OK ||
        nw_cuda_malloc((void **)&dC, nn * sizeof(float)) != NW_OK ||
        nw_cuda_malloc((void **)&dx, (size_t)AXN * sizeof(float)) != NW_OK ||
        nw_cuda_malloc((void **)&dy, (size_t)AXN * sizeof(float)) != NW_OK) {
        fprintf(stderr, "cuda alloc failed\n");
        goto cuda_done;
    }
    for (k = 0; k < N * N; ++k) {
        hA[k] = (float)(k % 17);
        hB[k] = (float)((k * 3) % 13);
        hC[k] = 0.0f;
    }
    for (k = 0; k < AXN; ++k) {
        hx[k] = 1.0f;
        hy[k] = 0.5f;
    }
    if (nw_cuda_memcpy_async(dA, hA, nn * sizeof(float), NW_CUDA_H2D, ctx) != NW_OK ||
        nw_cuda_memcpy_async(dB, hB, nn * sizeof(float), NW_CUDA_H2D, ctx) != NW_OK ||
        nw_cuda_memcpy_async(dC, hC, nn * sizeof(float), NW_CUDA_H2D, ctx) != NW_OK ||
        nw_cuda_memcpy_async(dx, hx, (size_t)AXN * sizeof(float), NW_CUDA_H2D, ctx) != NW_OK ||
        nw_cuda_memcpy_async(dy, hy, (size_t)AXN * sizeof(float), NW_CUDA_H2D, ctx) != NW_OK ||
        nw_mat_f32_from_rowmajor(&da, dA, N, N) != NW_OK ||
        nw_mat_f32_from_rowmajor(&db, dB, N, N) != NW_OK ||
        nw_mat_f32_from_rowmajor(&dc, dC, N, N) != NW_OK ||
        nw_vec_f32_from_span(&vy, dy, (size_t)AXN) != NW_OK ||
        nw_cvec_f32_from_span(&vx, dx, (size_t)AXN) != NW_OK) {
        fprintf(stderr, "cuda setup failed\n");
        goto cuda_done;
    }
    (void)nw_cuda_gemm_f32(ctx, NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                           nw_mat_f32_as_const(da), nw_mat_f32_as_const(db),
                           0.0f, dc);
    (void)nw_cuda_stream_sync(ctx);

    t0 = now_s();
    for (k = 0; k < gemm_reps; ++k) {
        (void)nw_cuda_gemm_f32(ctx, NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                               nw_mat_f32_as_const(da), nw_mat_f32_as_const(db),
                               0.0f, dc);
    }
    (void)nw_cuda_stream_sync(ctx);
    t1 = now_s();
    report("cuda gemm 256 f32", gemm_reps, t1 - t0,
           2.0 * (double)gemm_reps * (double)N * (double)N * (double)N);

    (void)nw_cuda_axpy_f32(ctx, 1.0001f, vx, vy);
    (void)nw_cuda_stream_sync(ctx);
    t0 = now_s();
    for (k = 0; k < axpy_reps; ++k) {
        (void)nw_cuda_axpy_f32(ctx, 1.0001f, vx, vy);
    }
    (void)nw_cuda_stream_sync(ctx);
    t1 = now_s();
    report("cuda axpy 64k f32", axpy_reps, t1 - t0,
           (double)axpy_reps * (double)AXN);

cuda_done:
    (void)nw_cuda_free(dA);
    (void)nw_cuda_free(dB);
    (void)nw_cuda_free(dC);
    (void)nw_cuda_free(dx);
    (void)nw_cuda_free(dy);
    (void)nw_cuda_ctx_destroy(ctx);
    free(hA);
    free(hB);
    free(hC);
    free(hx);
    free(hy);
}
#endif

int main(void) {
    banner();
    bench_workspace();
    bench_axpy();
    bench_gemv();
    bench_gemm(8, 20000, "gemm 8x8 f32");
    bench_gemm(64, 200, "gemm 64x64 f32");
    bench_chol();
#ifdef NW_HAVE_CUDA
    bench_cuda();
#endif
    return 0;
}
