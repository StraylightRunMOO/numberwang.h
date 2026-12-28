#define _POSIX_C_SOURCE 200809L
#include "numberwang/numberwang.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Build with -DNW_BENCH_INTEGER=0 against D032 for the identical f32
 * activation workload. Timed regions include public API validation;
 * allocation, packing, reference and activation quantization are outside.
 * x = signed code / 128 exactly, so integer activation has no error on
 * this deliberately matched workload. This is not a model-accuracy test. */
#ifndef NW_BENCH_INTEGER
#define NW_BENCH_INTEGER 1
#endif
#define SAMPLES 11

typedef struct {
    size_t n;
    nw_cmat_f32 a32;
    nw_cmat_i8 a8;
    nw_cmat_u8 au;
    nw_cmat_i4 a4;
    nw_cvec_f32 x;
    nw_cvec_i8 xi;
    nw_vec_f32 y;
} bench_ctx;
typedef nw_status (*bench_fn)(bench_ctx *);
static volatile double sink;
static NW_NOINLINE nw_status gemv32(bench_ctx *c) {
    return nw_gemv_f32(NW_NO_TRANS, 1.0f, c->a32, c->x, 0.0f, c->y);
}
static NW_NOINLINE nw_status gemv8(bench_ctx *c) {
    return nw_gemv_i8_f32(NW_NO_TRANS, 1.0f, c->a8, 0.125f, c->x, 0.0f, c->y);
}
static NW_NOINLINE nw_status gemvu(bench_ctx *c) {
    return nw_gemv_u8_f32(NW_NO_TRANS, 1.0f, c->au, 0.125f, 128.375f, c->x, 0.0f, c->y);
}
static NW_NOINLINE nw_status gemv4(bench_ctx *c) {
    return nw_gemv_i4_f32(NW_NO_TRANS, 1.0f, c->a4, c->x, 0.0f, c->y);
}
#if NW_BENCH_INTEGER
static NW_NOINLINE nw_status gemv88(bench_ctx *c) {
    return nw_gemv_i8_i8_f32(NW_NO_TRANS, 1.0f, c->a8, 0.125f,
                             c->xi, 1.0f/128.0f, 0.0f, c->y);
}
#endif
static double now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) exit(EXIT_FAILURE);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
static int cmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static uint32_t rng = 12345u;
static uint32_t next(void) { rng = rng * 1664525u + 1013904223u; return rng; }

static int bench(bench_ctx *c, const char *name, bench_fn f, const double *ref,
                 const double *norm, size_t bytes) {
    double t[SAMPLES];
    int inner = 1;
    if (f(c) != NW_OK) return 1;
    for (size_t i = 0; i < c->n; ++i) {
        double got = (double)c->y.data[i];
        if (!isfinite(got) || fabs(got-ref[i]) > 1e-5*(1.0+norm[i])) {
            fprintf(stderr, "verify %s row %zu: %.9g != %.9g\n", name, i, got, ref[i]);
            return 1;
        }
    }
    for (;;) {
        double t0 = now();
        for (int j = 0; j < inner; ++j) if (f(c) != NW_OK) return 1;
        if (now()-t0 >= 0.005 || inner >= 512) break;
        inner *= 2;
    }
    for (int i = 0; i < SAMPLES; ++i) {
        double t0 = now();
        for (int j = 0; j < inner; ++j) if (f(c) != NW_OK) return 1;
        t[i] = (now()-t0)/(double)inner;
        sink += (double)c->y.data[(size_t)i % c->n];
    }
    qsort(t, SAMPLES, sizeof(double), cmp);
    printf("%zu %-13s %8.3f ms %8.2f Gop/s %8.2f GB/s weights p95 %8.3f ms\n",
           c->n, name, t[SAMPLES/2]*1e3,
           2.0*(double)c->n*(double)c->n/t[SAMPLES/2]/1e9,
           (double)bytes/t[SAMPLES/2]/1e9, t[SAMPLES-1]*1e3);
    return 0;
}
static int run(size_t n) {
    bench_ctx c = {0};
    size_t sz = n*n, nb = n/32u;
    float *f32 = (float *)malloc(sz*sizeof(float)), *sc = (float *)malloc(n*nb*sizeof(float));
    float *x = (float *)malloc(n*sizeof(float)), *y = (float *)malloc(n*sizeof(float));
    nw_i8 *q8 = (nw_i8 *)malloc(sz), *xi = (nw_i8 *)malloc(n);
    nw_u8 *qu = (nw_u8 *)malloc(sz);
    uint8_t *q4 = (uint8_t *)calloc(sz/2u, 1);
    double *ref = (double *)malloc(n*6u*sizeof(double));
    int rc = 1;
    c.n = n;
    if (!f32 || !sc || !x || !y || !q8 || !xi || !qu || !q4 || !ref) goto done;
    double *norm = ref+n, *ref4 = norm+n, *norm4 = ref4+n, *refu = norm4+n, *normu = refu+n;
    for (size_t k = 0; k < n; ++k) {
        xi[k] = (nw_i8)((int)(next()>>24)-128);
        x[k] = (float)xi[k]/128.0f;
    }
    for (size_t r = 0; r < n; ++r) {
        ref[r] = norm[r] = ref4[r] = norm4[r] = refu[r] = normu[r] = 0.0;
        for (size_t b = 0; b < nb; ++b) sc[r*nb+b] = (float)(1u+(next()>>28))/128.0f;
        for (size_t k = 0; k < n; ++k) {
            size_t i = r*n+k;
            int8_t v = (int8_t)((int)(next()>>28)-8);
            q8[i] = (nw_i8)((int)(next()>>24)-128);
            qu[i] = (nw_u8)((int)q8[i]+128);
            f32[i] = (float)q8[i]*0.125f;
            nw_i4_set(q4, i, v);
            double d = (double)f32[i]*(double)x[k];
            double d4 = (double)v*(double)sc[r*nb+k/32u]*(double)x[k];
            double du = ((double)qu[i]-128.375)*0.125*(double)x[k];
            ref[r] += d; norm[r] += fabs(d);
            ref4[r] += d4; norm4[r] += fabs(d4);
            refu[r] += du; normu[r] += fabs(du);
        }
    }
    if (nw_cmat_f32_from_rowmajor(&c.a32, f32, n, n) != NW_OK ||
        nw_cmat_i8_from_rowmajor(&c.a8, q8, n, n) != NW_OK ||
        nw_cmat_u8_from_rowmajor(&c.au, qu, n, n) != NW_OK ||
        nw_cmat_i4_make(&c.a4, q4, sz/2u, sc, n*nb, n, n, 32) != NW_OK ||
        nw_cvec_i8_from_span(&c.xi, xi, n) != NW_OK ||
        nw_cvec_f32_from_span(&c.x, x, n) != NW_OK ||
        nw_vec_f32_from_span(&c.y, y, n) != NW_OK) goto done;
    rc = bench(&c, "FP32", gemv32, ref, norm, sz*sizeof(float)) ||
         bench(&c, "I8 x F32", gemv8, ref, norm, sz) ||
         bench(&c, "U8 x F32", gemvu, refu, normu, sz) ||
         bench(&c, "I4 x F32", gemv4, ref4, norm4, sz/2u+n*nb*sizeof(float));
#if NW_BENCH_INTEGER
    if (!rc) rc = bench(&c, "I8 x I8", gemv88, ref, norm, sz);
#endif
done:
    free(f32); free(sc); free(x); free(y); free(q8); free(xi); free(qu); free(q4); free(ref);
    return rc;
}
int main(void) {
    printf("Quant GEMV: AVX512=%d AVX2=%d NEON=%d; ",
           NW_HAS_AVX512, NW_HAS_AVX2, NW_HAS_NEON);
#if defined(__AVX512VNNI__)
    puts("AVX512VNNI=1");
#elif defined(__ARM_FEATURE_DOTPROD)
    puts("ARM DOTPROD=1");
#else
    puts("VNNI/DOTPROD=0");
#endif
    return run(1024) || run(4096);
}
