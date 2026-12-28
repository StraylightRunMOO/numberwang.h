#define NW_IMPLEMENTATION
#include "numberwang/numberwang.h"
#include "test_common.h"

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
    printf("PASS test_cblas_only\n");
    return 0;
}
