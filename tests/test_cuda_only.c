#define NW_IMPLEMENTATION
#include "numberwang/numberwang.h"
#include "numberwang/cuda.h"
#include "test_common.h"
#include <float.h>

#ifndef NW_HAVE_CUDA
#  error "test_cuda_only.c is built only with NUMBERWANG_CUDA"
#endif

static int near_f32(float a, float b, float scale) {
    float tol = 64.0f * FLT_EPSILON * (1.0f + fabsf(scale) + fabsf(b));
    if (tol < 1e-5f) {
        tol = 1e-5f;
    }
    return fabsf(a - b) <= tol;
}

static int near_f64(double a, double b, double scale) {
    double tol = 64.0 * DBL_EPSILON * (1.0 + fabs(scale) + fabs(b));
    if (tol < 1e-12) {
        tol = 1e-12;
    }
    return fabs(a - b) <= tol;
}

int main(void) {
    nw_cuda_ctx *ctx = NULL;
    nw_cuda_device_info dev;
    nw_backend_info info;
    void *ev = NULL;
    int done = 0;
    size_t i;

    ASSERT(nw_cuda_available() == 1);
    info = nw_cuda_backend_info();
    ASSERT(info.kind == (uint32_t)NW_BACKEND_CUDA);
    ASSERT((info.caps & NW_CAP_CUDA) != 0);
    ASSERT_EQ_STATUS(nw_cuda_query_device(&dev), NW_OK);
    ASSERT(dev.name[0] != '\0');
    printf("cuda device %d %s sm_%d%d\n",
           dev.device, dev.name, dev.compute_major, dev.compute_minor);

    ASSERT_EQ_STATUS(nw_cuda_ctx_init(&ctx, NULL), NW_OK);
    ASSERT(ctx != NULL);
    ASSERT_EQ_STATUS(nw_cuda_axpy_f32(NULL, 1.0f,
                                      (nw_cvec_f32){NULL, 0, 1},
                                      (nw_vec_f32){NULL, 0, 1}),
                     NW_INVALID_ARGUMENT);

    /* Empty axpy is a no-op. */
    {
        nw_vec_f32 y0;
        nw_cvec_f32 x0;
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y0, NULL, 0), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&x0, NULL, 0), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_axpy_f32(ctx, 2.0f, x0, y0), NW_OK);
    }

    /* axpy / scal f32 vs CPU, explicit H2D / D2H. */
    {
        float hx[8], hy[8], href[8], hscal[8];
        float *dx = NULL, *dy = NULL;
        nw_vec_f32 vy;
        nw_cvec_f32 vx;
        for (i = 0; i < 8; ++i) {
            hx[i] = (float)i + 0.25f;
            hy[i] = 10.0f - (float)i;
            href[i] = hy[i] + 2.5f * hx[i];
            hscal[i] = 3.0f * href[i];
        }
        ASSERT_EQ_STATUS(nw_cuda_malloc((void **)&dx, 8 * sizeof(float)), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_malloc((void **)&dy, 8 * sizeof(float)), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(dx, hx, 8 * sizeof(float),
                                              NW_CUDA_H2D, ctx), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(dy, hy, 8 * sizeof(float),
                                              NW_CUDA_H2D, ctx), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vy, dy, 8), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&vx, dx, 8), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_axpy_f32(ctx, 2.5f, vx, vy), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_scal_f32(ctx, 3.0f, vy), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(hy, dy, 8 * sizeof(float),
                                              NW_CUDA_D2H, ctx), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_stream_sync(ctx), NW_OK);
        for (i = 0; i < 8; ++i) {
            ASSERT(near_f32(hy[i], hscal[i], hscal[i]));
        }
        ASSERT_EQ_STATUS(nw_cuda_free(dx), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_free(dy), NW_OK);
    }

    /* Row-major gemv / gemm f32 vs CPU. */
    {
        enum { M = 5, K = 4, N = 3 };
        float A[M * K], B[K * N], C[M * N], Cref[M * N], x[K], y[M], yref[M];
        float *dA = NULL, *dB = NULL, *dC = NULL, *dx = NULL, *dy = NULL;
        nw_mat_f32 a, b, c, da, db, dc;
        nw_vec_f32 vy;
        nw_cvec_f32 vx;
        for (i = 0; i < (size_t)(M * K); ++i) {
            A[i] = (float)((int)i % 7) - 3.0f;
        }
        for (i = 0; i < (size_t)(K * N); ++i) {
            B[i] = (float)((int)i % 5) - 2.0f;
        }
        for (i = 0; i < (size_t)(M * N); ++i) {
            C[i] = NAN;
            Cref[i] = 0.0f;
        }
        for (i = 0; i < K; ++i) {
            x[i] = (float)i - 1.5f;
        }
        for (i = 0; i < M; ++i) {
            y[i] = NAN;
            yref[i] = 0.0f;
        }
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, M, K), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&b, B, K, N), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&c, Cref, M, N), NW_OK);
        ASSERT_EQ_STATUS(nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                                     nw_mat_f32_as_const(a), nw_mat_f32_as_const(b),
                                     0.0f, c), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vy, yref, M), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&vx, x, K), NW_OK);
        ASSERT_EQ_STATUS(nw_gemv_f32(NW_NO_TRANS, 1.0f, nw_mat_f32_as_const(a),
                                     vx, 0.0f, vy), NW_OK);

        ASSERT_EQ_STATUS(nw_cuda_malloc((void **)&dA, sizeof(A)), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_malloc((void **)&dB, sizeof(B)), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_malloc((void **)&dC, sizeof(C)), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_malloc((void **)&dx, sizeof(x)), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_malloc((void **)&dy, sizeof(y)), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(dA, A, sizeof(A), NW_CUDA_H2D, ctx), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(dB, B, sizeof(B), NW_CUDA_H2D, ctx), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(dC, C, sizeof(C), NW_CUDA_H2D, ctx), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(dx, x, sizeof(x), NW_CUDA_H2D, ctx), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(dy, y, sizeof(y), NW_CUDA_H2D, ctx), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&da, dA, M, K), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&db, dB, K, N), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&dc, dC, M, N), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_gemm_f32(ctx, NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                                          nw_mat_f32_as_const(da),
                                          nw_mat_f32_as_const(db),
                                          0.0f, dc), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vy, dy, M), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&vx, dx, K), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_gemv_f32(ctx, NW_NO_TRANS, 1.0f,
                                          nw_mat_f32_as_const(da), vx, 0.0f, vy),
                         NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(C, dC, sizeof(C), NW_CUDA_D2H, ctx), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(y, dy, sizeof(y), NW_CUDA_D2H, ctx), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_stream_sync(ctx), NW_OK);
        for (i = 0; i < (size_t)(M * N); ++i) {
            ASSERT(near_f32(C[i], Cref[i], Cref[i]));
        }
        for (i = 0; i < M; ++i) {
            ASSERT(near_f32(y[i], yref[i], yref[i]));
        }
        ASSERT_EQ_STATUS(nw_cuda_free(dA), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_free(dB), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_free(dC), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_free(dx), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_free(dy), NW_OK);
    }

    /* Col-major gemm f32, mixed layout rejected. */
    {
        float A[4] = {1.0f, 3.0f, 2.0f, 4.0f}; /* col-major [[1,2],[3,4]] */
        float B[4] = {5.0f, 7.0f, 6.0f, 8.0f};
        float C[4] = {0, 0, 0, 0};
        float Cref[4];
        float *dA = NULL, *dB = NULL, *dC = NULL;
        nw_mat_f32 a, b, c, da, db, dc, ar;
        ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&a, A, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&b, B, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&c, Cref, 2, 2), NW_OK);
        Cref[0] = Cref[1] = Cref[2] = Cref[3] = 0.0f;
        ASSERT_EQ_STATUS(nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                                     nw_mat_f32_as_const(a), nw_mat_f32_as_const(b),
                                     0.0f, c), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_malloc((void **)&dA, sizeof(A)), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_malloc((void **)&dB, sizeof(B)), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_malloc((void **)&dC, sizeof(C)), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(dA, A, sizeof(A), NW_CUDA_H2D, ctx), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(dB, B, sizeof(B), NW_CUDA_H2D, ctx), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(dC, C, sizeof(C), NW_CUDA_H2D, ctx), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&da, dA, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&db, dB, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&dc, dC, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_gemm_f32(ctx, NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                                          nw_mat_f32_as_const(da),
                                          nw_mat_f32_as_const(db),
                                          0.0f, dc), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&ar, dA, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_gemm_f32(ctx, NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                                          nw_mat_f32_as_const(ar),
                                          nw_mat_f32_as_const(db),
                                          0.0f, dc), NW_UNSUPPORTED);
        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(C, dC, sizeof(C), NW_CUDA_D2H, ctx), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_stream_sync(ctx), NW_OK);
        for (i = 0; i < 4; ++i) {
            ASSERT(near_f32(C[i], Cref[i], Cref[i]));
        }
        ASSERT_EQ_STATUS(nw_cuda_free(dA), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_free(dB), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_free(dC), NW_OK);
    }

    /* f64 gemm (small; Orin FP64 is rate-limited). */
    {
        double A[4] = {1.0, 2.0, 3.0, 4.0};
        double B[4] = {5.0, 6.0, 7.0, 8.0};
        double C[4] = {0, 0, 0, 0};
        double Cref[4];
        double *dA = NULL, *dB = NULL, *dC = NULL;
        nw_mat_f64 a, b, c, da, db, dc;
        ASSERT_EQ_STATUS(nw_mat_f64_from_rowmajor(&a, A, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f64_from_rowmajor(&b, B, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f64_from_rowmajor(&c, Cref, 2, 2), NW_OK);
        Cref[0] = Cref[1] = Cref[2] = Cref[3] = 0.0;
        ASSERT_EQ_STATUS(nw_gemm_f64(NW_NO_TRANS, NW_NO_TRANS, 1.0,
                                     nw_mat_f64_as_const(a), nw_mat_f64_as_const(b),
                                     0.0, c), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_malloc((void **)&dA, sizeof(A)), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_malloc((void **)&dB, sizeof(B)), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_malloc((void **)&dC, sizeof(C)), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(dA, A, sizeof(A), NW_CUDA_H2D, ctx), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(dB, B, sizeof(B), NW_CUDA_H2D, ctx), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(dC, C, sizeof(C), NW_CUDA_H2D, ctx), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f64_from_rowmajor(&da, dA, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f64_from_rowmajor(&db, dB, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f64_from_rowmajor(&dc, dC, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_gemm_f64(ctx, NW_NO_TRANS, NW_NO_TRANS, 1.0,
                                          nw_mat_f64_as_const(da),
                                          nw_mat_f64_as_const(db),
                                          0.0, dc), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(C, dC, sizeof(C), NW_CUDA_D2H, ctx), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_stream_sync(ctx), NW_OK);
        for (i = 0; i < 4; ++i) {
            ASSERT(near_f64(C[i], Cref[i], Cref[i]));
        }
        ASSERT_EQ_STATUS(nw_cuda_free(dA), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_free(dB), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_free(dC), NW_OK);
    }

    /* Col-major Cholesky vs CPU. Row-major is unsupported.
     * Non-PD reports via device info after sync, not the launch status. */
    {
        float Acm[4] = {4.0f, 1.0f, 1.0f, 3.0f}; /* col-major SPD [[4,1],[1,3]] */
        float Lcpu[4];
        float Lgpu[4];
        float Bad[4] = {1.0f, 0.0f, 0.0f, -1.0f};
        float *dA = NULL, *dWork = NULL;
        int *dInfo = NULL;
        int hInfo = -99;
        size_t work_bytes = 0;
        nw_mat_f32 a, lcpu, da, drow;
        ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&a, Acm, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&lcpu, Lcpu, 2, 2), NW_OK);
        Lcpu[0] = Lcpu[1] = Lcpu[2] = Lcpu[3] = 0.0f;
        ASSERT_EQ_STATUS(nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(a), lcpu),
                         NW_OK);

        ASSERT_EQ_STATUS(nw_cuda_malloc((void **)&dA, sizeof(Acm)), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_malloc((void **)&dInfo, sizeof(int)), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(dA, Acm, sizeof(Acm), NW_CUDA_H2D, ctx),
                         NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&da, dA, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_chol_work_f32(ctx, NW_UPLO_LOWER, da, &work_bytes),
                         NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_chol_factor_f32(ctx, NW_UPLO_LOWER, da, NULL, 0, dInfo),
                         work_bytes == 0 ? NW_OK : NW_INSUFFICIENT_WORKSPACE);
        if (work_bytes > 0) {
            ASSERT_EQ_STATUS(nw_cuda_malloc((void **)&dWork, work_bytes), NW_OK);
        }
        ASSERT_EQ_STATUS(nw_cuda_chol_factor_f32(ctx, NW_UPLO_LOWER, da, dWork,
                                                 work_bytes, dInfo), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(Lgpu, dA, sizeof(Lgpu), NW_CUDA_D2H, ctx),
                         NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(&hInfo, dInfo, sizeof(hInfo),
                                              NW_CUDA_D2H, ctx), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_stream_sync(ctx), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_potrf_status(hInfo), NW_OK);
        ASSERT(near_f32(Lgpu[0], Lcpu[0], Lcpu[0]));
        ASSERT(near_f32(Lgpu[1], Lcpu[1], Lcpu[1]));
        ASSERT(near_f32(Lgpu[3], Lcpu[3], Lcpu[3]));

        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&drow, dA, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_chol_factor_f32(ctx, NW_UPLO_LOWER, drow, dWork,
                                                 work_bytes, dInfo), NW_UNSUPPORTED);

        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(dA, Bad, sizeof(Bad), NW_CUDA_H2D, ctx),
                         NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_chol_factor_f32(ctx, NW_UPLO_LOWER, da, dWork,
                                                 work_bytes, dInfo), NW_OK);
        hInfo = -99;
        ASSERT_EQ_STATUS(nw_cuda_memcpy_async(&hInfo, dInfo, sizeof(hInfo),
                                              NW_CUDA_D2H, ctx), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_stream_sync(ctx), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_potrf_status(hInfo), NW_NOT_POSITIVE_DEFINITE);

        ASSERT_EQ_STATUS(nw_cuda_free(dA), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_free(dInfo), NW_OK);
        ASSERT_EQ_STATUS(nw_cuda_free(dWork), NW_OK);
    }

    ASSERT_EQ_STATUS(nw_cuda_event_create(&ev), NW_OK);
    ASSERT_EQ_STATUS(nw_cuda_event_record(ctx, ev), NW_OK);
    ASSERT_EQ_STATUS(nw_cuda_stream_sync(ctx), NW_OK);
    ASSERT_EQ_STATUS(nw_cuda_event_query(ev, &done), NW_OK);
    ASSERT(done == 1);
    ASSERT_EQ_STATUS(nw_cuda_event_destroy(ev), NW_OK);
    ASSERT_EQ_STATUS(nw_cuda_ctx_destroy(ctx), NW_OK);

    printf("PASS test_cuda_only\n");
    return 0;
}
