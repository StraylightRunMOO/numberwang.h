#define NW_IMPLEMENTATION
#include "numberwang/numberwang.h"
#include "test_common.h"

#ifndef NW_HAVE_CBLAS
#  error "test_cblas_strict.c is built only with NUMBERWANG_CBLAS"
#endif

int main(void) {
    nw_backend_info info = nw_backend_active_info();
    float x[8];
    float y[8];
    nw_vec_f32 vx, vy;
    size_t i;
    nw_status st;

    ASSERT(info.kind == (uint32_t)NW_BACKEND_CBLAS);
    ASSERT((info.caps & NW_CAP_CBLAS) != 0);

    for (i = 0; i < 8; ++i) {
        x[i] = (float)i;
        y[i] = 1.0f;
    }
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vx, x, 8), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vy, y, 8), NW_OK);
    st = nw_axpy_f32(2.0f, nw_vec_f32_as_const(vx), vy);
    ASSERT_EQ_STATUS(st, NW_OK);
    ASSERT(nw_last_dispatch() == NW_BACKEND_CBLAS);
    for (i = 0; i < 8; ++i) {
        ASSERT_NEAR(y[i], 1.0f + 2.0f * (float)i, 1e-5);
    }

    {
        float A[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        float B[4] = {5.0f, 6.0f, 7.0f, 8.0f};
        float C[4] = {NAN, NAN, NAN, NAN};
        nw_mat_f32 a, b, c;
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&b, B, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&c, C, 2, 2), NW_OK);
        st = nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                         nw_mat_f32_as_const(a), nw_mat_f32_as_const(b),
                         0.0f, c);
        ASSERT_EQ_STATUS(st, NW_OK);
        ASSERT(nw_last_dispatch() == NW_BACKEND_CBLAS);
        ASSERT_NEAR(C[0], 19.0f, 1e-5);
        ASSERT_NEAR(C[1], 22.0f, 1e-5);
        ASSERT_NEAR(C[2], 43.0f, 1e-5);
        ASSERT_NEAR(C[3], 50.0f, 1e-5);
    }

    {
        float Abuf[8];
        float Bbuf[4] = {1.0f, 0.0f, 0.0f, 1.0f};
        float Cbuf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        nw_mat_f32 a, b, c;
        for (i = 0; i < 8; ++i) {
            Abuf[i] = 1.0f;
        }
        ASSERT_EQ_STATUS(nw_mat_f32_make(&a, Abuf, 8, 0, 2, 2, 3, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&b, Bbuf, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&c, Cbuf, 2, 2), NW_OK);
        st = nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                         nw_mat_f32_as_const(a), nw_mat_f32_as_const(b),
                         0.0f, c);
        ASSERT_EQ_STATUS(st, NW_UNSUPPORTED);
    }

    printf("PASS test_cblas_strict\n");
    return 0;
}
