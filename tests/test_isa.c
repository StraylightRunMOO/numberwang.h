#include "numberwang/numberwang.h"
#include "test_common.h"
#include <stdint.h>
#include <float.h>

static uint32_t isa_rng = 0xA5A5A5A5u;

static uint32_t isa_u32(void) {
    isa_rng = isa_rng * 1664525u + 1013904223u;
    return isa_rng;
}

static float isa_f32(void) {
    return (float)((int)(isa_u32() % 17u) - 8) / 4.0f;
}

static double isa_f64(void) {
    return (double)((int)(isa_u32() % 17u) - 8) / 4.0;
}

static int near_f32_local(float a, float b, float scale) {
    float tol = 64.0f * FLT_EPSILON * (1.0f + fabsf(scale) + fabsf(b));
    if (tol < 1e-5f) {
        tol = 1e-5f;
    }
    return fabsf(a - b) <= tol;
}

static int near_f64_local(double a, double b, double scale) {
    double tol = 64.0 * DBL_EPSILON * (1.0 + fabs(scale) + fabs(b));
    if (tol < 1e-12) {
        tol = 1e-12;
    }
    return fabs(a - b) <= tol;
}

static int test_axpy_tail(void) {
    /* 31 = 1 AVX-512 vector + remainder, 3 AVX2, 7 NEON. */
    enum { N = 31 };
    float x[N];
    float y[N];
    float yref[N];
    nw_vec_f32 vx, vy;
    size_t i;

    for (i = 0; i < (size_t)N; ++i) {
        x[i] = isa_f32();
        y[i] = isa_f32();
        yref[i] = y[i] + 2.5f * x[i];
    }
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vx, x, (size_t)N), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vy, y, (size_t)N), NW_OK);
    ASSERT_EQ_STATUS(nw_axpy_f32(2.5f, nw_vec_f32_as_const(vx), vy), NW_OK);
    for (i = 0; i < (size_t)N; ++i) {
        ASSERT(near_f32_local(y[i], yref[i], yref[i]));
    }
    return 0;
}

static int test_axpy_f64_tail(void) {
    enum { N = 19 };
    double x[N];
    double y[N];
    double yref[N];
    nw_vec_f64 vx, vy;
    size_t i;

    for (i = 0; i < (size_t)N; ++i) {
        x[i] = isa_f64();
        y[i] = isa_f64();
        yref[i] = y[i] - 1.5 * x[i];
    }
    ASSERT_EQ_STATUS(nw_vec_f64_from_span(&vx, x, (size_t)N), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f64_from_span(&vy, y, (size_t)N), NW_OK);
    ASSERT_EQ_STATUS(nw_axpy_f64(-1.5, nw_vec_f64_as_const(vx), vy), NW_OK);
    for (i = 0; i < (size_t)N; ++i) {
        ASSERT(near_f64_local(y[i], yref[i], yref[i]));
    }
    return 0;
}

static int test_gemm_rect(void) {
    enum { M = 17, K = 13, N = 19 };
    float A[M * K];
    float B[K * N];
    float C[M * N];
    float Cref[M * N];
    nw_mat_f32 a, b, c;
    size_t i, j, k;

    for (i = 0; i < (size_t)(M * K); ++i) {
        A[i] = isa_f32();
    }
    for (i = 0; i < (size_t)(K * N); ++i) {
        B[i] = isa_f32();
    }
    for (i = 0; i < (size_t)(M * N); ++i) {
        C[i] = NAN; /* beta==0 must overwrite */
        Cref[i] = 0.0f;
    }
    for (i = 0; i < M; ++i) {
        for (j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (k = 0; k < K; ++k) {
                acc += A[i * K + k] * B[k * N + j];
            }
            Cref[i * N + j] = 1.25f * acc;
        }
    }
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, M, K), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&b, B, K, N), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&c, C, M, N), NW_OK);
    ASSERT_EQ_STATUS(nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 1.25f,
                                 nw_mat_f32_as_const(a), nw_mat_f32_as_const(b),
                                 0.0f, c), NW_OK);
    for (i = 0; i < (size_t)(M * N); ++i) {
        ASSERT(isfinite(C[i]));
        ASSERT(near_f32_local(C[i], Cref[i], Cref[i]));
    }
    return 0;
}

static int test_gemm_f64_col(void) {
    enum { N = 8 };
    double A[N * N];
    double B[N * N];
    double C[N * N];
    double Cref[N * N];
    nw_mat_f64 a, b, c;
    size_t i, j, k;

    for (i = 0; i < (size_t)(N * N); ++i) {
        A[i] = isa_f64();
        B[i] = isa_f64();
        C[i] = 1.0;
    }
    for (j = 0; j < N; ++j) {
        for (i = 0; i < N; ++i) {
            double acc = 0.0;
            for (k = 0; k < N; ++k) {
                acc += A[k * N + i] * B[j * N + k]; /* col-major A,B */
            }
            Cref[j * N + i] = 0.5 * acc + 2.0 * 1.0;
        }
    }
    ASSERT_EQ_STATUS(nw_mat_f64_from_colmajor(&a, A, N, N), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f64_from_colmajor(&b, B, N, N), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f64_from_colmajor(&c, C, N, N), NW_OK);
    ASSERT_EQ_STATUS(nw_gemm_f64(NW_NO_TRANS, NW_NO_TRANS, 0.5,
                                 nw_mat_f64_as_const(a), nw_mat_f64_as_const(b),
                                 2.0, c), NW_OK);
    for (i = 0; i < (size_t)(N * N); ++i) {
        ASSERT(near_f64_local(C[i], Cref[i], Cref[i]));
    }
    return 0;
}

static int test_strided_axpy_still_works(void) {
    float buf[16];
    float yref[4];
    nw_vec_f32 vx, vy;
    size_t i;

    for (i = 0; i < 16; ++i) {
        buf[i] = (float)i;
    }
    ASSERT_EQ_STATUS(nw_vec_f32_make(&vx, buf, 16, 0, 4, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_make(&vy, buf, 16, 1, 4, 2), NW_OK);
    for (i = 0; i < 4; ++i) {
        yref[i] = buf[1 + i * 2] + 3.0f * buf[i * 2];
    }
    ASSERT_EQ_STATUS(nw_axpy_f32(3.0f, nw_vec_f32_as_const(vx), vy), NW_OK);
    for (i = 0; i < 4; ++i) {
        ASSERT(near_f32_local(buf[1 + i * 2], yref[i], yref[i]));
    }
    return 0;
}

static int test_gemm_blocked_8(void) {
    enum { N = 8 };
    float A[N * N], B[N * N], C[N * N], Cref[N * N];
    nw_mat_f32 a, b, c;
    size_t i, j, k;

    for (i = 0; i < (size_t)(N * N); ++i) {
        A[i] = isa_f32();
        B[i] = isa_f32();
        C[i] = 3.0f;
    }
    for (i = 0; i < N; ++i) {
        for (j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (k = 0; k < N; ++k) {
                acc += A[i * N + k] * B[k * N + j];
            }
            Cref[i * N + j] = 0.75f * acc + 2.0f * 3.0f;
        }
    }
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, N, N), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&b, B, N, N), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&c, C, N, N), NW_OK);
    ASSERT_EQ_STATUS(nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 0.75f,
                                 nw_mat_f32_as_const(a), nw_mat_f32_as_const(b),
                                 2.0f, c), NW_OK);
#if NW_BLAS_BACKEND != NW_BLAS_CBLAS
#if NW_HAS_NEON || NW_HAS_AVX2 || NW_HAS_AVX512
    ASSERT(nw_last_dispatch() == NW_BACKEND_ISA);
#endif
#endif
    for (i = 0; i < (size_t)(N * N); ++i) {
        ASSERT(near_f32_local(C[i], Cref[i], Cref[i]));
    }
    return 0;
}

static int test_gemm_blocked_odd(void) {
    enum { M = 9, K = 7, N = 11 };
    float A[M * K], B[K * N], C[M * N], Cref[M * N];
    nw_mat_f32 a, b, c;
    size_t i, j, k;

    for (i = 0; i < (size_t)(M * K); ++i) {
        A[i] = isa_f32();
    }
    for (i = 0; i < (size_t)(K * N); ++i) {
        B[i] = isa_f32();
    }
    for (i = 0; i < (size_t)(M * N); ++i) {
        C[i] = NAN;
        Cref[i] = 0.0f;
    }
    for (i = 0; i < M; ++i) {
        for (j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (k = 0; k < K; ++k) {
                acc += A[i * K + k] * B[k * N + j];
            }
            Cref[i * N + j] = acc;
        }
    }
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, M, K), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&b, B, K, N), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&c, C, M, N), NW_OK);
    ASSERT_EQ_STATUS(nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                                 nw_mat_f32_as_const(a), nw_mat_f32_as_const(b),
                                 0.0f, c), NW_OK);
    for (i = 0; i < (size_t)(M * N); ++i) {
        ASSERT(isfinite(C[i]));
        ASSERT(near_f32_local(C[i], Cref[i], Cref[i]));
    }
    return 0;
}

static int test_gemv_multirow(void) {
    enum { M = 5, N = 31 };
    float A[M * N], x[N], y[M], yref[M];
    nw_mat_f32 a;
    nw_vec_f32 vy;
    nw_cvec_f32 vx;
    size_t i, k;

    for (i = 0; i < (size_t)(M * N); ++i) {
        A[i] = isa_f32();
    }
    for (k = 0; k < N; ++k) {
        x[k] = isa_f32();
    }
    for (i = 0; i < M; ++i) {
        y[i] = isa_f32();
        yref[i] = -0.5f * y[i];
        for (k = 0; k < N; ++k) {
            yref[i] += 1.25f * A[i * N + k] * x[k];
        }
    }
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, M, N), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vy, y, M), NW_OK);
    ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&vx, x, N), NW_OK);
    ASSERT_EQ_STATUS(nw_gemv_f32(NW_NO_TRANS, 1.25f, nw_mat_f32_as_const(a), vx,
                                 -0.5f, vy), NW_OK);
    for (i = 0; i < M; ++i) {
        ASSERT(near_f32_local(y[i], yref[i], yref[i]));
    }
    return 0;
}

static int test_gemm_skinny_decode(void) {
    /* m=1 misses 8/4-row tiles; 1-row k-unrolled saxpy streams B (D027). */
    enum { M = 1, K = 31, N = 19 };
    float A[M * K], B[K * N], C[M * N], Cref[M * N];
    nw_mat_f32 a, b, c;
    size_t i, j, k;

    for (i = 0; i < (size_t)(M * K); ++i) {
        A[i] = isa_f32();
    }
    for (i = 0; i < (size_t)(K * N); ++i) {
        B[i] = isa_f32();
    }
    for (i = 0; i < (size_t)(M * N); ++i) {
        C[i] = NAN;
        Cref[i] = 0.0f;
    }
    for (j = 0; j < N; ++j) {
        float acc = 0.0f;
        for (k = 0; k < K; ++k) {
            acc += A[k] * B[k * N + j];
        }
        Cref[j] = 1.5f * acc;
    }
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, M, K), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&b, B, K, N), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&c, C, M, N), NW_OK);
    ASSERT_EQ_STATUS(nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 1.5f,
                                 nw_mat_f32_as_const(a), nw_mat_f32_as_const(b),
                                 0.0f, c), NW_OK);
    for (i = 0; i < (size_t)(M * N); ++i) {
        ASSERT(isfinite(C[i]));
        ASSERT(near_f32_local(C[i], Cref[i], Cref[i]));
    }

    /* leftover m=2,3 and beta != 0 */
    {
        enum { M2 = 3, K2 = 11, N2 = 17 };
        float A2[M2 * K2], B2[K2 * N2], C2[M2 * N2], R2[M2 * N2];
        nw_mat_f32 aa, bb, cc;
        for (i = 0; i < (size_t)(M2 * K2); ++i) {
            A2[i] = isa_f32();
        }
        for (i = 0; i < (size_t)(K2 * N2); ++i) {
            B2[i] = isa_f32();
        }
        for (i = 0; i < (size_t)(M2 * N2); ++i) {
            C2[i] = isa_f32();
            R2[i] = -0.5f * C2[i];
        }
        for (i = 0; i < M2; ++i) {
            for (j = 0; j < N2; ++j) {
                float acc = 0.0f;
                for (k = 0; k < K2; ++k) {
                    acc += A2[i * K2 + k] * B2[k * N2 + j];
                }
                R2[i * N2 + j] += 0.75f * acc;
            }
        }
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&aa, A2, M2, K2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&bb, B2, K2, N2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&cc, C2, M2, N2), NW_OK);
        ASSERT_EQ_STATUS(nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 0.75f,
                                     nw_mat_f32_as_const(aa), nw_mat_f32_as_const(bb),
                                     -0.5f, cc), NW_OK);
        for (i = 0; i < (size_t)(M2 * N2); ++i) {
            ASSERT(near_f32_local(C2[i], R2[i], R2[i]));
        }
    }
    return 0;
}

static int test_gemm_n1_as_gemv(void) {
    /* n=1 reduces to ISA GEMV (4-row kernel), not rank-1 GEMM. */
    enum { M = 17, K = 13, N = 1 };
    float A[M * K], B[K * N], C[M * N], Cref[M * N];
    nw_mat_f32 a, b, c;
    size_t i, k;

    for (i = 0; i < (size_t)(M * K); ++i) {
        A[i] = isa_f32();
    }
    for (i = 0; i < (size_t)(K * N); ++i) {
        B[i] = isa_f32();
    }
    for (i = 0; i < (size_t)(M * N); ++i) {
        C[i] = isa_f32();
        Cref[i] = 2.0f * C[i];
    }
    for (i = 0; i < M; ++i) {
        float acc = 0.0f;
        for (k = 0; k < K; ++k) {
            acc += A[i * K + k] * B[k];
        }
        Cref[i] += -1.25f * acc;
    }
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, M, K), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&b, B, K, N), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&c, C, M, N), NW_OK);
    ASSERT_EQ_STATUS(nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, -1.25f,
                                 nw_mat_f32_as_const(a), nw_mat_f32_as_const(b),
                                 2.0f, c), NW_OK);
    for (i = 0; i < M; ++i) {
        ASSERT(near_f32_local(C[i], Cref[i], Cref[i]));
    }

    /* A^T: A is K×M, C is M×1. */
    {
        float At[K * M], Bt[K], Ct[M], Rt[M];
        nw_mat_f32 at, bt, ct;
        size_t j;
        for (i = 0; i < (size_t)(K * M); ++i) {
            At[i] = isa_f32();
        }
        for (k = 0; k < K; ++k) {
            Bt[k] = isa_f32();
        }
        for (i = 0; i < M; ++i) {
            Ct[i] = NAN;
            Rt[i] = 0.0f;
            for (k = 0; k < K; ++k) {
                Rt[i] += At[k * M + i] * Bt[k];
            }
        }
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&at, At, K, M), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&bt, Bt, K, N), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&ct, Ct, M, N), NW_OK);
        ASSERT_EQ_STATUS(nw_gemm_f32(NW_TRANS, NW_NO_TRANS, 1.0f,
                                     nw_mat_f32_as_const(at), nw_mat_f32_as_const(bt),
                                     0.0f, ct), NW_OK);
        for (j = 0; j < M; ++j) {
            ASSERT(isfinite(Ct[j]));
            ASSERT(near_f32_local(Ct[j], Rt[j], Rt[j]));
        }
    }
    return 0;
}

int test_isa(void) {
#if NW_HAS_AVX512
    ASSERT(NW_SIMD_WIDTH_F32 == 16);
    ASSERT(NW_SIMD_WIDTH_F64 == 8);
#endif
    if (test_axpy_tail() != 0) {
        return 1;
    }
    if (test_axpy_f64_tail() != 0) {
        return 1;
    }
    if (test_gemm_rect() != 0) {
        return 1;
    }
    if (test_gemm_blocked_8() != 0) {
        return 1;
    }
    if (test_gemm_blocked_odd() != 0) {
        return 1;
    }
    if (test_gemv_multirow() != 0) {
        return 1;
    }
    if (test_gemm_skinny_decode() != 0) {
        return 1;
    }
    if (test_gemm_n1_as_gemv() != 0) {
        return 1;
    }
    if (test_gemm_f64_col() != 0) {
        return 1;
    }
    if (test_strided_axpy_still_works() != 0) {
        return 1;
    }
    printf("PASS test_isa\n");
    return 0;
}
