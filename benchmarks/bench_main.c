#define _GNU_SOURCE
#define NW_IMPLEMENTATION
#include "numberwang/numberwang.h"
#ifdef NW_HAVE_CUDA
#include "numberwang/cuda.h"
#endif
#include "bench_check.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/utsname.h>
#if defined(__linux__)
#include <sched.h>
#endif

#define BENCH_SAMPLES 21
#define BENCH_MAX_ROWS 64

static const char *g_json_path;
static const char *g_csv_path;
static int g_failed;

typedef struct {
    char name[64];
    int inner;
    int samples;
    double total_s;
    double min_s;
    double med_s;
    double p95_s;
    double flop_per;
    double gflops;
    double checksum;
    uint32_t backend;
    nw_status status;
    int ok;
} bench_row;

static bench_row g_rows[BENCH_MAX_ROWS];
static int g_nrows;
static double g_volatile_sink;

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
    default:                return "none";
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

static int cmp_d(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static void sample_stats(double *s, int n, double *minv, double *med, double *p95) {
    int i95;
    qsort(s, (size_t)n, sizeof(double), cmp_d);
    *minv = s[0];
    *med = s[n / 2];
    i95 = (int)(0.95 * (double)(n - 1) + 0.5);
    if (i95 < 0) {
        i95 = 0;
    }
    if (i95 >= n) {
        i95 = n - 1;
    }
    *p95 = s[i95];
}

static int cpu_affinity_count(void) {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0) {
        return -1;
    }
    return CPU_COUNT(&set);
#else
    return -1;
#endif
}

static long cpu0_khz(void) {
    FILE *f = fopen("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", "r");
    long khz = -1;
    if (!f) {
        return -1;
    }
    if (fscanf(f, "%ld", &khz) != 1) {
        khz = -1;
    }
    fclose(f);
    return khz;
}

static void nvpmodel_line(char *buf, size_t n) {
    FILE *p;
    buf[0] = '\0';
    p = popen("nvpmodel -q 2>/dev/null", "r");
    if (!p) {
        return;
    }
    if (fgets(buf, (int)n, p)) {
        size_t L = strlen(buf);
        while (L > 0 && (buf[L - 1] == '\n' || buf[L - 1] == '\r')) {
            buf[--L] = '\0';
        }
    }
    (void)pclose(p);
}

static void fail_setup(const char *msg) {
    fprintf(stderr, "wangbench FAIL %s\n", msg);
    g_failed = 1;
}

static int verify_f32(const char *name, const float *got, const float *ref,
                      size_t n, float scale) {
    size_t i = 0;
    float bg = 0.0f, br = 0.0f;
    if (nw_bench_allclose_f32(got, ref, n, scale, &i, &bg, &br)) {
        return 1;
    }
    fprintf(stderr, "wangbench FAIL %s: [%zu] got %.9g ref %.9g scale %.9g\n",
            name, i, (double)bg, (double)br, (double)scale);
    g_failed = 1;
    return 0;
}

static double checksum3(const float *p, size_t n) {
    if (n == 0) {
        return 0.0;
    }
    return (double)p[0] + (double)p[n / 2] + (double)p[n - 1];
}

static void banner(void) {
    struct utsname u;
    nw_backend_info info = nw_backend_active_info();
    const char *ob = getenv("OPENBLAS_NUM_THREADS");
    const char *omp = getenv("OMP_NUM_THREADS");
    char nvpm[128];
    int aff = cpu_affinity_count();
    long khz = cpu0_khz();

    memset(&u, 0, sizeof(u));
    (void)uname(&u);
    nvpmodel_line(nvpm, sizeof(nvpm));
    printf("wangbench %s\n", NW_VERSION_STRING);
    printf("host %s %s %s\n", u.machine, u.sysname, u.release);
    printf("arch arm=%d x86=%d neon=%d avx2=%d avx512=%d fma=%d simd_f32=%d simd_f64=%d\n",
           NW_ARCH_ARM, NW_ARCH_X86, NW_HAS_NEON, NW_HAS_AVX2, NW_HAS_AVX512,
           NW_HAS_FMA, NW_SIMD_WIDTH_F32, NW_SIMD_WIDTH_F64);
    printf("backend kind=%s (%u) caps=0x%x last=%s\n",
           kind_name(info.kind), info.kind, info.caps, kind_name((uint32_t)nw_last_dispatch()));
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
#ifdef NW_HAVE_CBLAS
    printf("crossover axpy=%u scal=%u copy=%u dot=%u gemv=%u gemm=%u skinny=%u\n",
           (unsigned)NW_CBLAS_AXPY_MIN, (unsigned)NW_CBLAS_SCAL_MIN,
           (unsigned)NW_CBLAS_COPY_MIN, (unsigned)NW_CBLAS_DOT_MIN,
           (unsigned)NW_CBLAS_GEMV_MIN, (unsigned)NW_CBLAS_GEMM_MIN,
           (unsigned)NW_CBLAS_GEMM_SKINNY);
#endif
    printf("threads OPENBLAS_NUM_THREADS=%s OMP_NUM_THREADS=%s affinity_cpus=%d cpu0_khz=%ld\n",
           ob ? ob : "-", omp ? omp : "-", aff, khz);
    if (nvpm[0]) {
        printf("nvpmodel %s\n", nvpm);
    }
    printf("%-22s %8s %6s %10s %10s %10s %8s %8s %8s %s\n",
           "kernel", "inner", "n", "min us", "med us", "p95 us", "Gflop/s", "check", "ok", "backend");
}

static void emit_row(bench_row *r) {
    if (r->status != NW_OK) {
        r->ok = 0;
        g_failed = 1;
    }
    printf("%-22s %8d %6d %10.2f %10.2f %10.2f %8.2f %8.3g %8s %s\n",
           r->name, r->inner, r->samples,
           r->min_s * 1e6, r->med_s * 1e6, r->p95_s * 1e6,
           r->gflops, r->checksum, r->ok ? "ok" : "FAIL", kind_name(r->backend));
    if (r->status != NW_OK) {
        printf("  status %s\n", nw_status_string(r->status));
    }
}

static void record(const char *name, int inner, double *samples, int ns,
                   double flop_per, double checksum, uint32_t backend,
                   nw_status st, int ok) {
    bench_row *r;
    double minv, med, p95;
    int i;
    if (g_nrows >= BENCH_MAX_ROWS || ns <= 0) {
        return;
    }
    sample_stats(samples, ns, &minv, &med, &p95);
    r = &g_rows[g_nrows++];
    memset(r, 0, sizeof(*r));
    strncpy(r->name, name, sizeof(r->name) - 1);
    r->inner = inner;
    r->samples = ns;
    r->min_s = minv;
    r->med_s = med;
    r->p95_s = p95;
    r->flop_per = flop_per;
    r->checksum = checksum;
    r->backend = backend;
    r->status = st;
    r->ok = ok;
    r->total_s = 0.0;
    for (i = 0; i < ns; ++i) {
        r->total_s += samples[i];
    }
    r->gflops = (med > 0.0 && flop_per > 0.0) ? (flop_per / med / 1e9) : 0.0;
    g_volatile_sink += checksum;
}

static void record_fail(const char *name, nw_status st) {
    double z = 0.0;
    record(name, 0, &z, 1, 0.0, 0.0, (uint32_t)nw_last_dispatch(), st, 0);
    emit_row(&g_rows[g_nrows - 1]);
}

typedef nw_status (*bench_fn)(void *);

static void run_kernel(const char *name, double flop_per, bench_fn fn, void *ctx,
                       double checksum) {
    double samples[BENCH_SAMPLES];
    nw_status st = NW_OK;
    nw_status w;
    int inner = 1;
    int s;
    int i;
    double t0, t1, elapsed;

    w = fn(ctx);
    if (w != NW_OK) {
        st = w;
    }
    for (;;) {
        t0 = now_s();
        for (i = 0; i < inner; ++i) {
            w = fn(ctx);
            if (w != NW_OK) {
                st = w;
            }
        }
        t1 = now_s();
        elapsed = t1 - t0;
        if (elapsed >= 5e-4 || inner >= 16384) {
            break;
        }
        inner *= 2;
    }
    for (s = 0; s < BENCH_SAMPLES; ++s) {
        t0 = now_s();
        for (i = 0; i < inner; ++i) {
            w = fn(ctx);
            if (w != NW_OK) {
                st = w;
            }
        }
        t1 = now_s();
        samples[s] = (t1 - t0) / (double)inner;
    }
    record(name, inner, samples, BENCH_SAMPLES, flop_per, checksum,
           (uint32_t)nw_last_dispatch(), st, st == NW_OK);
}

NW_NOINLINE static nw_status call_axpy(void *p) {
    nw_vec_f32 *v = (nw_vec_f32 *)p;
    return nw_axpy_f32(1.0001f, nw_vec_f32_as_const(v[0]), v[1]);
}

static void bench_axpy(size_t n, const char *name) {
    float *x = (float *)malloc(n * sizeof(float));
    float *y = (float *)malloc(n * sizeof(float));
    float *yref = (float *)malloc(n * sizeof(float));
    nw_vec_f32 v[2];
    size_t i;
    nw_status st;
    if (!x || !y || !yref) {
        fail_setup("axpy alloc failed");
        free(x);
        free(y);
        free(yref);
        return;
    }
    for (i = 0; i < n; ++i) {
        x[i] = 1.0f;
        y[i] = 0.5f;
    }
    if (nw_vec_f32_from_span(&v[0], x, n) != NW_OK ||
        nw_vec_f32_from_span(&v[1], y, n) != NW_OK) {
        fail_setup("axpy view failed");
        free(x);
        free(y);
        free(yref);
        return;
    }
    nw_bench_ref_axpy_f32(1.0001f, x, y, yref, n);
    st = call_axpy(v);
    if (st != NW_OK) {
        fprintf(stderr, "wangbench FAIL %s: status %s\n", name, nw_status_string(st));
        g_failed = 1;
        record_fail(name, st);
        free(x);
        free(y);
        free(yref);
        return;
    }
    if (!verify_f32(name, y, yref, n, 1.0001f)) {
        record_fail(name, st);
        free(x);
        free(y);
        free(yref);
        return;
    }
    for (i = 0; i < n; ++i) {
        y[i] = 0.5f;
    }
    run_kernel(name, (double)n, call_axpy, v, checksum3(yref, n));
    g_rows[g_nrows - 1].checksum = checksum3(yref, n);
    emit_row(&g_rows[g_nrows - 1]);
    free(x);
    free(y);
    free(yref);
}

typedef struct {
    nw_mat_f32 a;
    nw_cvec_f32 x;
    nw_vec_f32 y;
} gemv_ctx;

NW_NOINLINE static nw_status call_gemv(void *p) {
    gemv_ctx *c = (gemv_ctx *)p;
    return nw_gemv_f32(NW_NO_TRANS, 1.0f, nw_mat_f32_as_const(c->a), c->x, 0.0f, c->y);
}

static void bench_gemv(size_t m, size_t n, const char *name) {
    float *A = (float *)malloc(m * n * sizeof(float));
    float *x = (float *)malloc(n * sizeof(float));
    float *y = (float *)malloc(m * sizeof(float));
    float *yref = (float *)malloc(m * sizeof(float));
    gemv_ctx ctx;
    size_t i;
    nw_status st;
    float scale;
    if (!A || !x || !y || !yref) {
        fail_setup("gemv alloc failed");
        free(A);
        free(x);
        free(y);
        free(yref);
        return;
    }
    for (i = 0; i < m * n; ++i) {
        A[i] = (float)(i % 17);
    }
    for (i = 0; i < n; ++i) {
        x[i] = 1.0f;
    }
    for (i = 0; i < m; ++i) {
        y[i] = 0.0f;
    }
    if (nw_mat_f32_from_rowmajor(&ctx.a, A, m, n) != NW_OK ||
        nw_cvec_f32_from_span(&ctx.x, x, n) != NW_OK ||
        nw_vec_f32_from_span(&ctx.y, y, m) != NW_OK) {
        fail_setup("gemv view failed");
        free(A);
        free(x);
        free(y);
        free(yref);
        return;
    }
    nw_bench_ref_gemv_nn_f32(A, x, yref, m, n);
    st = call_gemv(&ctx);
    if (st != NW_OK) {
        fprintf(stderr, "wangbench FAIL %s: status %s\n", name, nw_status_string(st));
        g_failed = 1;
        record_fail(name, st);
        free(A);
        free(x);
        free(y);
        free(yref);
        return;
    }
    scale = (float)n * 16.0f;
    if (!verify_f32(name, y, yref, m, scale)) {
        record_fail(name, st);
        free(A);
        free(x);
        free(y);
        free(yref);
        return;
    }
    for (i = 0; i < m; ++i) {
        y[i] = 0.0f;
    }
    run_kernel(name, 2.0 * (double)m * (double)n, call_gemv, &ctx, checksum3(yref, m));
    g_rows[g_nrows - 1].checksum = checksum3(yref, m);
    emit_row(&g_rows[g_nrows - 1]);
    free(A);
    free(x);
    free(y);
    free(yref);
}

typedef struct {
    nw_mat_f32 a, b, c;
} gemm_ctx;

NW_NOINLINE static nw_status call_gemm(void *p) {
    gemm_ctx *c = (gemm_ctx *)p;
    return nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                       nw_mat_f32_as_const(c->a), nw_mat_f32_as_const(c->b),
                       0.0f, c->c);
}

static void bench_gemm(size_t m, size_t n, size_t k, const char *name) {
    float *A = (float *)malloc(m * k * sizeof(float));
    float *B = (float *)malloc(k * n * sizeof(float));
    float *C = (float *)malloc(m * n * sizeof(float));
    float *Cref = (float *)malloc(m * n * sizeof(float));
    gemm_ctx ctx;
    size_t i;
    nw_status st;
    float scale;
    if (!A || !B || !C || !Cref) {
        fail_setup("gemm alloc failed");
        free(A);
        free(B);
        free(C);
        free(Cref);
        return;
    }
    for (i = 0; i < m * k; ++i) {
        A[i] = (float)(i % 17);
    }
    for (i = 0; i < k * n; ++i) {
        B[i] = (float)((i * 3) % 13);
    }
    for (i = 0; i < m * n; ++i) {
        C[i] = 0.0f;
    }
    if (nw_mat_f32_from_rowmajor(&ctx.a, A, m, k) != NW_OK ||
        nw_mat_f32_from_rowmajor(&ctx.b, B, k, n) != NW_OK ||
        nw_mat_f32_from_rowmajor(&ctx.c, C, m, n) != NW_OK) {
        fail_setup("gemm view failed");
        free(A);
        free(B);
        free(C);
        free(Cref);
        return;
    }
    nw_bench_ref_gemm_nn_f32(A, B, Cref, m, n, k);
    st = call_gemm(&ctx);
    if (st != NW_OK) {
        fprintf(stderr, "wangbench FAIL %s: status %s\n", name, nw_status_string(st));
        g_failed = 1;
        record_fail(name, st);
        free(A);
        free(B);
        free(C);
        free(Cref);
        return;
    }
    scale = (float)k * 16.0f * 12.0f;
    if (!verify_f32(name, C, Cref, m * n, scale)) {
        record_fail(name, st);
        free(A);
        free(B);
        free(C);
        free(Cref);
        return;
    }
    for (i = 0; i < m * n; ++i) {
        C[i] = 0.0f;
    }
    run_kernel(name, 2.0 * (double)m * (double)n * (double)k, call_gemm, &ctx,
               checksum3(Cref, m * n));
    g_rows[g_nrows - 1].checksum = checksum3(Cref, m * n);
    emit_row(&g_rows[g_nrows - 1]);
    free(A);
    free(B);
    free(C);
    free(Cref);
}

typedef struct {
    nw_mat_f32 a, l;
    float *L;
    const float *A;
    size_t bytes;
} chol_ctx;

NW_NOINLINE static nw_status call_chol(void *p) {
    chol_ctx *c = (chol_ctx *)p;
    memcpy(c->L, c->A, c->bytes);
    return nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(c->a), c->l);
}

static void bench_chol(size_t n, const char *name) {
    float *A = (float *)malloc(n * n * sizeof(float));
    float *L = (float *)malloc(n * n * sizeof(float));
    chol_ctx ctx;
    size_t i, j;
    nw_status st;
    size_t bi = 0, bj = 0;
    if (!A || !L) {
        fail_setup("chol alloc failed");
        free(A);
        free(L);
        return;
    }
    for (i = 0; i < n; ++i) {
        for (j = 0; j < n; ++j) {
            A[i * n + j] = (i == j) ? (float)(n + 1) : 1.0f;
        }
    }
    if (nw_mat_f32_from_rowmajor(&ctx.a, A, n, n) != NW_OK ||
        nw_mat_f32_from_rowmajor(&ctx.l, L, n, n) != NW_OK) {
        fail_setup("chol view failed");
        free(A);
        free(L);
        return;
    }
    ctx.L = L;
    ctx.A = A;
    ctx.bytes = n * n * sizeof(float);
    st = call_chol(&ctx);
    if (st != NW_OK) {
        fprintf(stderr, "wangbench FAIL %s: status %s\n", name, nw_status_string(st));
        g_failed = 1;
        record_fail(name, st);
        free(A);
        free(L);
        return;
    }
    if (!nw_bench_chol_recons_f32(A, L, n, (float)(n + 1), &bi, &bj)) {
        fprintf(stderr, "wangbench FAIL %s: LL^T mismatch at (%zu,%zu)\n", name, bi, bj);
        g_failed = 1;
        record_fail(name, st);
        free(A);
        free(L);
        return;
    }
    run_kernel(name, (1.0 / 3.0) * (double)n * (double)n * (double)n, call_chol, &ctx,
               (double)L[0]);
    g_rows[g_nrows - 1].checksum = (double)L[0];
    emit_row(&g_rows[g_nrows - 1]);
    free(A);
    free(L);
}

static void bench_workspace(void) {
    unsigned char storage[1 << 16];
    nw_workspace ws;
    void *p;
    static void *volatile sink;
    double samples[BENCH_SAMPLES];
    const int inner = 4096;
    int s, i;
    double t0, t1;

    if (nw_workspace_init(&ws, storage, sizeof(storage), 32) != NW_OK) {
        fail_setup("workspace init failed");
        return;
    }
    for (s = 0; s < BENCH_SAMPLES; ++s) {
        t0 = now_s();
        for (i = 0; i < inner; ++i) {
            nw_workspace_reset(&ws);
            (void)nw_workspace_alloc(&ws, 64, 32, &p);
            sink = p;
            (void)nw_workspace_alloc(&ws, 128, 16, &p);
            sink = p;
        }
        t1 = now_s();
        samples[s] = (t1 - t0) / (double)inner;
    }
    if (sink == NULL) {
        samples[0] = 0.0;
    }
    record("workspace bump", inner, samples, BENCH_SAMPLES, 0.0,
           (double)(uintptr_t)sink, 0, NW_OK, 1);
    emit_row(&g_rows[g_nrows - 1]);
}

#ifdef NW_HAVE_CUDA
typedef struct {
    nw_cuda_ctx *ctx;
    nw_mat_f32 a, b, c;
} cuda_gemm_ctx;

typedef struct {
    nw_cuda_ctx *ctx;
    nw_cvec_f32 x;
    nw_vec_f32 y;
} cuda_axpy_ctx;

NW_NOINLINE static nw_status call_cuda_gemm(void *p) {
    cuda_gemm_ctx *c = (cuda_gemm_ctx *)p;
    nw_status st = nw_cuda_gemm_f32(c->ctx, NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                                    nw_mat_f32_as_const(c->a), nw_mat_f32_as_const(c->b),
                                    0.0f, c->c);
    if (st != NW_OK) {
        return st;
    }
    return nw_cuda_stream_sync(c->ctx);
}

NW_NOINLINE static nw_status call_cuda_axpy(void *p) {
    cuda_axpy_ctx *c = (cuda_axpy_ctx *)p;
    nw_status st = nw_cuda_axpy_f32(c->ctx, 1.0001f, c->x, c->y);
    if (st != NW_OK) {
        return st;
    }
    return nw_cuda_stream_sync(c->ctx);
}

static int cuda_pull_check(const char *name, nw_cuda_ctx *ctx, float *dC,
                           float *hGot, const float *hRef, size_t nelem,
                           float scale) {
    size_t bytes = nelem * sizeof(float);
    if (nw_cuda_memcpy_async(hGot, dC, bytes, NW_CUDA_D2H, ctx) != NW_OK ||
        nw_cuda_stream_sync(ctx) != NW_OK) {
        fprintf(stderr, "wangbench FAIL %s: D2H\n", name);
        g_failed = 1;
        return 0;
    }
    if (!verify_f32(name, hGot, hRef, nelem, scale)) {
        return 0;
    }
    memset(hGot, 0, bytes);
    if (nw_cuda_memcpy_async(dC, hGot, bytes, NW_CUDA_H2D, ctx) != NW_OK ||
        nw_cuda_stream_sync(ctx) != NW_OK) {
        fprintf(stderr, "wangbench FAIL %s: restore\n", name);
        g_failed = 1;
        return 0;
    }
    return 1;
}

static void bench_cuda(void) {
    nw_cuda_ctx *ctx = NULL;
    nw_cuda_device_info dev;
    enum { N = 256, N64 = 64, AXN = 1 << 16 };
    float *hA = NULL, *hB = NULL, *hC = NULL, *hx = NULL, *hy = NULL;
    float *hCref256 = NULL, *hCref64 = NULL, *hYref = NULL;
    float *dA = NULL, *dB = NULL, *dC = NULL, *dx = NULL, *dy = NULL;
    float *dA64 = NULL, *dB64 = NULL, *dC64 = NULL;
    cuda_gemm_ctx g256, g64;
    cuda_axpy_ctx ax;
    size_t i;
    size_t nn = (size_t)N * (size_t)N;
    size_t n64 = (size_t)N64 * (size_t)N64;
    nw_status st;
    float scale;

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
    hCref256 = (float *)malloc(nn * sizeof(float));
    hCref64 = (float *)malloc(n64 * sizeof(float));
    hYref = (float *)malloc((size_t)AXN * sizeof(float));
    if (!hA || !hB || !hC || !hx || !hy || !hCref256 || !hCref64 || !hYref ||
        nw_cuda_malloc((void **)&dA, nn * sizeof(float)) != NW_OK ||
        nw_cuda_malloc((void **)&dB, nn * sizeof(float)) != NW_OK ||
        nw_cuda_malloc((void **)&dC, nn * sizeof(float)) != NW_OK ||
        nw_cuda_malloc((void **)&dA64, n64 * sizeof(float)) != NW_OK ||
        nw_cuda_malloc((void **)&dB64, n64 * sizeof(float)) != NW_OK ||
        nw_cuda_malloc((void **)&dC64, n64 * sizeof(float)) != NW_OK ||
        nw_cuda_malloc((void **)&dx, (size_t)AXN * sizeof(float)) != NW_OK ||
        nw_cuda_malloc((void **)&dy, (size_t)AXN * sizeof(float)) != NW_OK) {
        fail_setup("cuda alloc failed");
        goto cuda_done;
    }
    for (i = 0; i < nn; ++i) {
        hA[i] = (float)(i % 17);
        hB[i] = (float)((i * 3) % 13);
        hC[i] = 0.0f;
    }
    for (i = 0; i < (size_t)AXN; ++i) {
        hx[i] = 1.0f;
        hy[i] = 0.5f;
    }
    nw_bench_ref_gemm_nn_f32(hA, hB, hCref256, N, N, N);
    nw_bench_ref_gemm_nn_f32(hA, hB, hCref64, N64, N64, N64);
    nw_bench_ref_axpy_f32(1.0001f, hx, hy, hYref, (size_t)AXN);
    if (nw_cuda_memcpy_async(dA, hA, nn * sizeof(float), NW_CUDA_H2D, ctx) != NW_OK ||
        nw_cuda_memcpy_async(dB, hB, nn * sizeof(float), NW_CUDA_H2D, ctx) != NW_OK ||
        nw_cuda_memcpy_async(dC, hC, nn * sizeof(float), NW_CUDA_H2D, ctx) != NW_OK ||
        nw_cuda_memcpy_async(dA64, hA, n64 * sizeof(float), NW_CUDA_H2D, ctx) != NW_OK ||
        nw_cuda_memcpy_async(dB64, hB, n64 * sizeof(float), NW_CUDA_H2D, ctx) != NW_OK ||
        nw_cuda_memcpy_async(dC64, hC, n64 * sizeof(float), NW_CUDA_H2D, ctx) != NW_OK ||
        nw_cuda_memcpy_async(dx, hx, (size_t)AXN * sizeof(float), NW_CUDA_H2D, ctx) != NW_OK ||
        nw_cuda_memcpy_async(dy, hy, (size_t)AXN * sizeof(float), NW_CUDA_H2D, ctx) != NW_OK ||
        nw_cuda_stream_sync(ctx) != NW_OK ||
        nw_mat_f32_from_rowmajor(&g256.a, dA, N, N) != NW_OK ||
        nw_mat_f32_from_rowmajor(&g256.b, dB, N, N) != NW_OK ||
        nw_mat_f32_from_rowmajor(&g256.c, dC, N, N) != NW_OK ||
        nw_mat_f32_from_rowmajor(&g64.a, dA64, N64, N64) != NW_OK ||
        nw_mat_f32_from_rowmajor(&g64.b, dB64, N64, N64) != NW_OK ||
        nw_mat_f32_from_rowmajor(&g64.c, dC64, N64, N64) != NW_OK ||
        nw_vec_f32_from_span(&ax.y, dy, (size_t)AXN) != NW_OK ||
        nw_cvec_f32_from_span(&ax.x, dx, (size_t)AXN) != NW_OK) {
        fail_setup("cuda setup failed");
        goto cuda_done;
    }
    g256.ctx = ctx;
    g64.ctx = ctx;
    ax.ctx = ctx;

    scale = (float)N64 * 16.0f * 12.0f;
    st = call_cuda_gemm(&g64);
    if (st != NW_OK) {
        fprintf(stderr, "wangbench FAIL cuda gemm 64 f32: status %s\n",
                nw_status_string(st));
        g_failed = 1;
        record_fail("cuda gemm 64 f32", st);
    } else if (cuda_pull_check("cuda gemm 64 f32", ctx, dC64, hC, hCref64, n64, scale)) {
        run_kernel("cuda gemm 64 f32", 2.0 * (double)N64 * N64 * N64,
                   call_cuda_gemm, &g64, checksum3(hCref64, n64));
        g_rows[g_nrows - 1].backend = (uint32_t)NW_BACKEND_CUDA;
        g_rows[g_nrows - 1].checksum = checksum3(hCref64, n64);
        emit_row(&g_rows[g_nrows - 1]);
    } else {
        record_fail("cuda gemm 64 f32", NW_OK);
    }

    scale = (float)N * 16.0f * 12.0f;
    st = call_cuda_gemm(&g256);
    if (st != NW_OK) {
        fprintf(stderr, "wangbench FAIL cuda gemm 256 f32: status %s\n",
                nw_status_string(st));
        g_failed = 1;
        record_fail("cuda gemm 256 f32", st);
    } else if (cuda_pull_check("cuda gemm 256 f32", ctx, dC, hC, hCref256, nn, scale)) {
        run_kernel("cuda gemm 256 f32", 2.0 * (double)N * N * N,
                   call_cuda_gemm, &g256, checksum3(hCref256, nn));
        g_rows[g_nrows - 1].backend = (uint32_t)NW_BACKEND_CUDA;
        g_rows[g_nrows - 1].checksum = checksum3(hCref256, nn);
        emit_row(&g_rows[g_nrows - 1]);
    } else {
        record_fail("cuda gemm 256 f32", NW_OK);
    }

    st = call_cuda_axpy(&ax);
    if (st != NW_OK) {
        fprintf(stderr, "wangbench FAIL cuda axpy 64k f32: status %s\n",
                nw_status_string(st));
        g_failed = 1;
        record_fail("cuda axpy 64k f32", st);
    } else if (cuda_pull_check("cuda axpy 64k f32", ctx, dy, hy, hYref,
                               (size_t)AXN, 1.0001f)) {
        for (i = 0; i < (size_t)AXN; ++i) {
            hy[i] = 0.5f;
        }
        if (nw_cuda_memcpy_async(dy, hy, (size_t)AXN * sizeof(float),
                                 NW_CUDA_H2D, ctx) != NW_OK ||
            nw_cuda_stream_sync(ctx) != NW_OK) {
            fail_setup("cuda axpy restore failed");
        } else {
            run_kernel("cuda axpy 64k f32", (double)AXN, call_cuda_axpy, &ax,
                       checksum3(hYref, (size_t)AXN));
            g_rows[g_nrows - 1].backend = (uint32_t)NW_BACKEND_CUDA;
            g_rows[g_nrows - 1].checksum = checksum3(hYref, (size_t)AXN);
            emit_row(&g_rows[g_nrows - 1]);
        }
    } else {
        record_fail("cuda axpy 64k f32", NW_OK);
    }

cuda_done:
    (void)nw_cuda_free(dA);
    (void)nw_cuda_free(dB);
    (void)nw_cuda_free(dC);
    (void)nw_cuda_free(dA64);
    (void)nw_cuda_free(dB64);
    (void)nw_cuda_free(dC64);
    (void)nw_cuda_free(dx);
    (void)nw_cuda_free(dy);
    (void)nw_cuda_ctx_destroy(ctx);
    free(hA);
    free(hB);
    free(hC);
    free(hx);
    free(hy);
    free(hCref256);
    free(hCref64);
    free(hYref);
}
#endif

static void write_json(FILE *f) {
    int i;
    fprintf(f, "{\n  \"version\": \"%s\",\n  \"blas\": \"%s\",\n  \"ok\": %s,\n  \"rows\": [\n",
            NW_VERSION_STRING, blas_backend_name(), g_failed ? "false" : "true");
    for (i = 0; i < g_nrows; ++i) {
        bench_row *r = &g_rows[i];
        fprintf(f,
                "    {\"name\":\"%s\",\"inner\":%d,\"samples\":%d,"
                "\"min_s\":%.9g,\"med_s\":%.9g,\"p95_s\":%.9g,"
                "\"gflops\":%.6g,\"checksum\":%.9g,\"backend\":\"%s\","
                "\"status\":\"%s\",\"ok\":%s}%s\n",
                r->name, r->inner, r->samples, r->min_s, r->med_s, r->p95_s,
                r->gflops, r->checksum, kind_name(r->backend),
                nw_status_string(r->status),
                r->ok ? "true" : "false",
                (i + 1 < g_nrows) ? "," : "");
    }
    fprintf(f, "  ]\n}\n");
}

static void write_csv(FILE *f) {
    int i;
    fprintf(f, "name,inner,samples,min_s,med_s,p95_s,gflops,checksum,backend,status,ok\n");
    for (i = 0; i < g_nrows; ++i) {
        bench_row *r = &g_rows[i];
        fprintf(f, "%s,%d,%d,%.9g,%.9g,%.9g,%.6g,%.9g,%s,%s,%d\n",
                r->name, r->inner, r->samples, r->min_s, r->med_s, r->p95_s,
                r->gflops, r->checksum, kind_name(r->backend),
                nw_status_string(r->status), r->ok);
    }
}

static int parse_args(int argc, char **argv) {
    int i;
    for (i = 1; i < argc; ++i) {
        if (strncmp(argv[i], "--json=", 7) == 0) {
            g_json_path = argv[i] + 7;
        } else if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
            g_json_path = argv[++i];
        } else if (strncmp(argv[i], "--csv=", 6) == 0) {
            g_csv_path = argv[i] + 6;
        } else if (strcmp(argv[i], "--csv") == 0 && i + 1 < argc) {
            g_csv_path = argv[++i];
        } else {
            fprintf(stderr, "usage: wangbench [--json FILE] [--csv FILE]\n");
            return 1;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (parse_args(argc, argv) != 0) {
        return 1;
    }
    banner();
    bench_workspace();
    bench_axpy(1u << 16, "axpy 64k f32");
    bench_gemv(256, 256, "gemv 256 f32");
    bench_gemv(1024, 1024, "gemv 1024 f32");
    bench_gemv(4096, 4096, "gemv 4096 f32");
    bench_gemm(8, 8, 8, "gemm 8x8 f32");
    bench_gemm(16, 16, 16, "gemm 16x16 f32");
    bench_gemm(64, 64, 64, "gemm 64x64 f32");
    bench_gemm(256, 256, 256, "gemm 256x256 f32");
    bench_gemm(1, 1024, 1024, "gemm 1x1024 decode");
    bench_gemm(1024, 1, 1024, "gemm 1024x1 gemv");
    bench_gemm(8, 1024, 1024, "gemm 8x1024 prompt");
    bench_gemm(1, 2048, 2048, "gemm 1x2048 decode");
    bench_gemm(1, 4096, 4096, "gemm 1x4096 decode");
    bench_gemm(2, 4096, 4096, "gemm 2x4096 leftover");
    bench_gemm(3, 4096, 4096, "gemm 3x4096 leftover");
    bench_gemm(4, 4096, 4096, "gemm 4x4096 tile");
    bench_gemm(8, 4096, 4096, "gemm 8x4096 prompt");
    bench_gemm(256, 256, 16, "gemm lora r16");
    bench_gemm(128, 128, 64, "gemm attn 128x64");
    bench_chol(64, "chol 64 f32");
#ifdef NW_HAVE_CUDA
    bench_cuda();
#endif
    if (g_json_path) {
        FILE *f = fopen(g_json_path, "w");
        if (!f) {
            fprintf(stderr, "json open %s: %s\n", g_json_path, strerror(errno));
            return 1;
        }
        write_json(f);
        fclose(f);
    }
    if (g_csv_path) {
        FILE *f = fopen(g_csv_path, "w");
        if (!f) {
            fprintf(stderr, "csv open %s: %s\n", g_csv_path, strerror(errno));
            return 1;
        }
        write_csv(f);
        fclose(f);
    }
    if (g_volatile_sink == 1.2345e-300) {
        printf("sink %g\n", g_volatile_sink);
    }
    return g_failed ? 1 : 0;
}
