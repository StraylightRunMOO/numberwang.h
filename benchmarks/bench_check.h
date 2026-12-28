#ifndef NUMBERWANG_BENCH_CHECK_H
#define NUMBERWANG_BENCH_CHECK_H

#include <float.h>
#include <math.h>
#include <stddef.h>

/*
 * Independent scalar references and two-sided, scale-aware f32 compares
 * for wangbench (D026). Reference kernels accumulate in binary64 and
 * round once to binary32 so a dispatched ISA/CBLAS/CUDA result is
 * checked against something other than itself.
 */

static inline int nw_bench_close_f32(float got, float ref, float scale) {
    float ad;
    float tol;
    if (got == ref) {
        return 1;
    }
    if (isnan(got) || isnan(ref) || isinf(got) || isinf(ref)) {
        return 0;
    }
    ad = fabsf(got - ref);
    tol = 64.0f * FLT_EPSILON * (1.0f + fabsf(ref) + fabsf(scale));
    if (tol < 1e-6f) {
        tol = 1e-6f;
    }
    return ad <= tol;
}

static inline int nw_bench_allclose_f32(const float *got, const float *ref,
                                        size_t n, float scale, size_t *bad_i,
                                        float *bad_got, float *bad_ref) {
    size_t i;
    for (i = 0; i < n; ++i) {
        if (!nw_bench_close_f32(got[i], ref[i], scale)) {
            if (bad_i) {
                *bad_i = i;
            }
            if (bad_got) {
                *bad_got = got[i];
            }
            if (bad_ref) {
                *bad_ref = ref[i];
            }
            return 0;
        }
    }
    return 1;
}

static inline void nw_bench_ref_axpy_f32(float alpha, const float *x,
                                         const float *y_in, float *y_out,
                                         size_t n) {
    size_t i;
    for (i = 0; i < n; ++i) {
        y_out[i] = (float)((double)y_in[i] + (double)alpha * (double)x[i]);
    }
}

/* Row-major y = A x (beta = 0). A is m-by-n. */
static inline void nw_bench_ref_gemv_nn_f32(const float *A, const float *x,
                                            float *y, size_t m, size_t n) {
    size_t i, j;
    for (i = 0; i < m; ++i) {
        double s = 0.0;
        for (j = 0; j < n; ++j) {
            s += (double)A[i * n + j] * (double)x[j];
        }
        y[i] = (float)s;
    }
}

/* Row-major C = A B (beta = 0). A is m-by-k, B is k-by-n. */
static inline void nw_bench_ref_gemm_nn_f32(const float *A, const float *B,
                                            float *C, size_t m, size_t n,
                                            size_t k) {
    size_t i, j, p;
    for (i = 0; i < m; ++i) {
        for (j = 0; j < n; ++j) {
            double s = 0.0;
            for (p = 0; p < k; ++p) {
                s += (double)A[i * k + p] * (double)B[p * n + j];
            }
            C[i * n + j] = (float)s;
        }
    }
}

/*
 * Reconstruct lower(A) from lower(L) via L L^T. Upper of L is ignored
 * (out-of-place chol writes only the requested triangle).
 */
static inline int nw_bench_chol_recons_f32(const float *A, const float *L,
                                           size_t n, float scale,
                                           size_t *bad_i, size_t *bad_j) {
    size_t i, j, p;
    for (i = 0; i < n; ++i) {
        for (j = 0; j <= i; ++j) {
            double s = 0.0;
            float got;
            for (p = 0; p <= j; ++p) {
                s += (double)L[i * n + p] * (double)L[j * n + p];
            }
            got = (float)s;
            if (!nw_bench_close_f32(got, A[i * n + j], scale)) {
                if (bad_i) {
                    *bad_i = i;
                }
                if (bad_j) {
                    *bad_j = j;
                }
                return 0;
            }
        }
    }
    return 1;
}

#endif
