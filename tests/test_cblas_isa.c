#define NW_IMPLEMENTATION
#include "numberwang/numberwang.h"
#include "test_common.h"

#ifndef NW_HAVE_CBLAS
#  error "test_cblas_isa.c is built only with NUMBERWANG_CBLAS"
#endif

int main(void) {
    nw_backend_info info = nw_backend_active_info();
    enum { N = 128 };
    float x[N];
    float y[N];
    nw_vec_f32 vx, vy;
    size_t i;
    nw_status st;

    ASSERT(info.kind == (uint32_t)NW_BACKEND_ISA);
    ASSERT((info.caps & NW_CAP_CBLAS) != 0);

    for (i = 0; i < (size_t)N; ++i) {
        x[i] = 1.0f;
        y[i] = 2.0f;
    }
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vx, x, (size_t)N), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&vy, y, (size_t)N), NW_OK);
    st = nw_axpy_f32(3.0f, nw_vec_f32_as_const(vx), vy);
    ASSERT_EQ_STATUS(st, NW_OK);
    ASSERT(nw_last_dispatch() != NW_BACKEND_CBLAS);
#if NW_HAS_NEON || NW_HAS_AVX2 || NW_HAS_AVX512
    ASSERT(nw_last_dispatch() == NW_BACKEND_ISA);
#endif
    ASSERT_NEAR(y[0], 5.0f, 1e-5);
    ASSERT_NEAR(y[N - 1], 5.0f, 1e-5);

    {
        enum { G = 32 };
        float A[G * G];
        float B[G * G];
        float C[G * G];
        nw_mat_f32 a, b, c;
        for (i = 0; i < (size_t)(G * G); ++i) {
            A[i] = 1.0f;
            B[i] = 1.0f;
            C[i] = 0.0f;
        }
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, G, G), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&b, B, G, G), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&c, C, G, G), NW_OK);
        st = nw_gemm_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f,
                         nw_mat_f32_as_const(a), nw_mat_f32_as_const(b),
                         0.0f, c);
        ASSERT_EQ_STATUS(st, NW_OK);
        ASSERT(nw_last_dispatch() != NW_BACKEND_CBLAS);
#if NW_HAS_NEON || NW_HAS_AVX2 || NW_HAS_AVX512
        ASSERT(nw_last_dispatch() == NW_BACKEND_ISA);
#endif
        ASSERT_NEAR(C[0], (float)G, 1e-3);
    }

    printf("PASS test_cblas_isa\n");
    return 0;
}
