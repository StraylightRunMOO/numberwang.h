#define NW_IMPLEMENTATION
#include "numberwang/numberwang.h"
#include "test_common.h"
#include <stdlib.h>

#ifndef NW_HAVE_CBLAS
#  error "test_cblas_only.c is built only with NUMBERWANG_CBLAS"
#endif

int main(void) {
    float A[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float B[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    float C[4] = {NAN, NAN, NAN, NAN};
    nw_mat_f32 a, b, c;
    nw_backend_info info = nw_backend_active_info();
    nw_status st;

    ASSERT((info.caps & NW_CAP_CBLAS) != 0);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&b, B, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&c, C, 2, 2), NW_OK);
    st = nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                     nw_mat_f32_as_const(a), nw_mat_f32_as_const(b),
                     0.0f, c);
    ASSERT_EQ_STATUS(st, NW_OK);
    ASSERT(isfinite(C[0]));
    ASSERT_NEAR(C[0], 1.0f * 5.0f + 2.0f * 7.0f, 1e-5);
    ASSERT_NEAR(C[1], 1.0f * 6.0f + 2.0f * 8.0f, 1e-5);
    ASSERT_NEAR(C[2], 3.0f * 5.0f + 4.0f * 7.0f, 1e-5);
    ASSERT_NEAR(C[3], 3.0f * 6.0f + 4.0f * 8.0f, 1e-5);
    /* 2×2 is below AUTO GEMM cutoff; must not take CBLAS. */
    ASSERT(nw_last_dispatch() != NW_BACKEND_CBLAS);

    {
        enum { N = 128 };
        float *A = (float *)malloc((size_t)N * N * sizeof(float));
        float *B = (float *)malloc((size_t)N * N * sizeof(float));
        float *Cbig = (float *)malloc((size_t)N * N * sizeof(float));
        nw_mat_f32 aa, bb, cc;
        size_t i;
        ASSERT(A && B && Cbig);
        for (i = 0; i < (size_t)N * N; ++i) {
            A[i] = 1.0f;
            B[i] = 1.0f;
            Cbig[i] = 0.0f;
        }
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&aa, A, N, N), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&bb, B, N, N), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&cc, Cbig, N, N), NW_OK);
        st = nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                         nw_mat_f32_as_const(aa), nw_mat_f32_as_const(bb),
                         0.0f, cc);
        ASSERT_EQ_STATUS(st, NW_OK);
        ASSERT(nw_last_dispatch() == NW_BACKEND_CBLAS);
        ASSERT_NEAR(Cbig[0], (float)N, 1e-3);
        free(A);
        free(B);
        free(Cbig);
    }

    {
        enum { N = 256 };
        float *A = (float *)malloc((size_t)N * N * sizeof(float));
        float *x = (float *)malloc((size_t)N * sizeof(float));
        float *y = (float *)malloc((size_t)N * sizeof(float));
        nw_mat_f32 a;
        nw_vec_f32 vy;
        nw_cvec_f32 vx;
        size_t i;
        ASSERT(A && x && y);
        for (i = 0; i < (size_t)N * N; ++i) {
            A[i] = 0.0f;
        }
        for (i = 0; i < (size_t)N; ++i) {
            A[i * N + i] = 1.0f;
            x[i] = 2.0f;
            y[i] = 9.0f;
        }
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, N, N), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vy, y, N), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&vx, x, N), NW_OK);
        st = nw_gemv_f32(NW_NO_TRANS, 1.0f, nw_mat_f32_as_const(a), vx, 0.0f, vy);
        ASSERT_EQ_STATUS(st, NW_OK);
        /* 256×256 is below AUTO GEMV cutoff (D025). */
        ASSERT(nw_last_dispatch() != NW_BACKEND_CBLAS);
        ASSERT_NEAR(y[0], 2.0f, 1e-5);
        free(A);
        free(x);
        free(y);
    }

    /* AUTO skips CBLAS for skinny GEMM only when ISA can take the call
     * (D028). f32 decode is ISA on NEON/AVX hosts; c32 has no ISA. */
    {
        enum { K = 1024 };
        float *A = (float *)malloc((size_t)K * sizeof(float));
        float *B = (float *)malloc((size_t)K * (size_t)K * sizeof(float));
        float *C = (float *)malloc((size_t)K * sizeof(float));
        nw_mat_f32 aa, bb, cc;
        size_t i;
        ASSERT(A && B && C);
        for (i = 0; i < (size_t)K; ++i) {
            A[i] = 1.0f;
            C[i] = 0.0f;
        }
        for (i = 0; i < (size_t)K * (size_t)K; ++i) {
            B[i] = 1.0f;
        }
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&aa, A, 1, K), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&bb, B, K, K), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&cc, C, 1, K), NW_OK);
        st = nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                         nw_mat_f32_as_const(aa), nw_mat_f32_as_const(bb),
                         0.0f, cc);
        ASSERT_EQ_STATUS(st, NW_OK);
#if NW_HAS_ISA_F32
        ASSERT(nw_last_dispatch() != NW_BACKEND_CBLAS);
#else
        ASSERT(nw_last_dispatch() == NW_BACKEND_CBLAS);
#endif
        ASSERT_NEAR(C[0], (float)K, 1e-2);
        ASSERT_NEAR(C[K - 1], (float)K, 1e-2);
        free(A);
        free(B);
        free(C);
    }

    {
        enum { K = 1024 };
        nw_c32 *A = (nw_c32 *)malloc((size_t)K * sizeof(nw_c32));
        nw_c32 *B = (nw_c32 *)malloc((size_t)K * (size_t)K * sizeof(nw_c32));
        nw_c32 *C = (nw_c32 *)malloc((size_t)K * sizeof(nw_c32));
        nw_mat_c32 aa, bb, cc;
        size_t i;
        ASSERT(A && B && C);
        for (i = 0; i < (size_t)K; ++i) {
            A[i] = nw_c32_one();
            C[i] = nw_c32_zero();
        }
        for (i = 0; i < (size_t)K * (size_t)K; ++i) {
            B[i] = nw_c32_one();
        }
        ASSERT_EQ_STATUS(nw_mat_c32_from_rowmajor(&aa, A, 1, K), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_c32_from_rowmajor(&bb, B, K, K), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_c32_from_rowmajor(&cc, C, 1, K), NW_OK);
        st = nw_gemm_c32(NW_NO_TRANS, NW_NO_TRANS, nw_c32_one(),
                         nw_mat_c32_as_const(aa), nw_mat_c32_as_const(bb),
                         nw_c32_zero(), cc);
        ASSERT_EQ_STATUS(st, NW_OK);
        ASSERT(nw_last_dispatch() == NW_BACKEND_CBLAS);
        ASSERT_NEAR(C[0].re, (float)K, 1e-1f);
        ASSERT_NEAR(C[0].im, 0.0f, 1e-3f);
        free(A);
        free(B);
        free(C);
    }

    printf("PASS test_cblas_only\n");
    return 0;
}
