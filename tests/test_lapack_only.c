#define NW_IMPLEMENTATION
#include "numberwang/numberwang.h"
#include "test_common.h"

#ifndef NW_HAVE_LAPACK
#  error "test_lapack_only.c is built only with NUMBERWANG_LAPACK"
#endif

int main(void) {
    nw_backend_info info = nw_backend_active_info();
    float A[4] = {4.0f, 1.0f, 1.0f, 3.0f};
    float Lbuf[4];
    float b[2] = {1.0f, 2.0f};
    float bad[4] = {1.0f, 0.0f, 0.0f, -1.0f};
    nw_mat_f32 a, l, bm;
    nw_status st;

    ASSERT((info.caps & NW_CAP_LAPACK) != 0);
    ASSERT((info.caps & NW_CAP_LAPACK) == NW_CAP_LAPACK);

    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(a), a), NW_OK);
    ASSERT(nw_last_dispatch() == NW_BACKEND_LAPACK);
    ASSERT_NEAR(A[0], 2.0f, 1e-5);
    ASSERT_NEAR(A[2], 0.5f, 1e-5);

    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&bm, b, 2, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_chol_solve_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(a), bm), NW_OK);
    ASSERT_NEAR(b[0], 1.0f / 11.0f, 1e-5);
    ASSERT_NEAR(b[1], 7.0f / 11.0f, 1e-5);

    {
        float A2[4] = {4.0f, 1.0f, 1.0f, 3.0f};
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, A2, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&l, Lbuf, 2, 2), NW_OK);
        Lbuf[0] = Lbuf[1] = Lbuf[2] = Lbuf[3] = 99.0f;
        ASSERT_EQ_STATUS(nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(a), l),
                         NW_OK);
        ASSERT_NEAR(Lbuf[0], 2.0f, 1e-5);
        ASSERT_NEAR(Lbuf[2], 0.5f, 1e-5);
        ASSERT_NEAR(Lbuf[1], 99.0f, 0);
    }

    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, bad, 2, 2), NW_OK);
    st = nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(a), a);
    ASSERT_EQ_STATUS(st, NW_NOT_POSITIVE_DEFINITE);

    {
        float U[4] = {4.0f, 1.0f, 1.0f, 3.0f};
        float rhs[2] = {1.0f, 2.0f};
        float Ubuf[4];
        nw_mat_f32 um, rb, uout;
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&um, U, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_factor_f32(NW_UPLO_UPPER, nw_mat_f32_as_const(um), um),
                         NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&rb, rhs, 2, 1), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_solve_f32(NW_UPLO_UPPER, nw_mat_f32_as_const(um), rb),
                         NW_OK);
        ASSERT_NEAR(rhs[0], 1.0f / 11.0f, 1e-5);
        ASSERT_NEAR(rhs[1], 7.0f / 11.0f, 1e-5);

        U[0] = 4.0f;
        U[1] = 1.0f;
        U[2] = 1.0f;
        U[3] = 3.0f;
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&um, U, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&uout, Ubuf, 2, 2), NW_OK);
        Ubuf[0] = Ubuf[1] = Ubuf[2] = Ubuf[3] = 99.0f;
        ASSERT_EQ_STATUS(nw_chol_factor_f32(NW_UPLO_UPPER, nw_mat_f32_as_const(um), uout),
                         NW_OK);
        ASSERT_NEAR(Ubuf[0], 2.0f, 1e-5);
        ASSERT_NEAR(Ubuf[1], 0.5f, 1e-5);
        ASSERT_NEAR(Ubuf[2], 99.0f, 0);
    }

    {
        double Ad[4] = {4.0, 1.0, 1.0, 3.0};
        double bd[2] = {1.0, 2.0};
        nw_mat_f64 ad, bdm;
        ASSERT_EQ_STATUS(nw_mat_f64_from_colmajor(&ad, Ad, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_factor_f64(NW_UPLO_LOWER, nw_mat_f64_as_const(ad), ad),
                         NW_OK);
        ASSERT_NEAR(Ad[0], 2.0, 1e-12);
        ASSERT_EQ_STATUS(nw_mat_f64_from_colmajor(&bdm, bd, 2, 1), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_solve_f64(NW_UPLO_LOWER, nw_mat_f64_as_const(ad), bdm),
                         NW_OK);
        ASSERT_NEAR(bd[0], 1.0 / 11.0, 1e-12);
        ASSERT_NEAR(bd[1], 7.0 / 11.0, 1e-12);
    }

    {
        nw_c32 Ac[4];
        nw_c32 bc[2];
        nw_c32 orig[4];
        nw_mat_c32 ac, bcm;
        size_t k;
        Ac[0] = nw_c32_make(2.0f, 0.0f);
        Ac[1] = nw_c32_make(1.0f, -1.0f);
        Ac[2] = nw_c32_make(1.0f, 1.0f);
        Ac[3] = nw_c32_make(2.0f, 0.0f);
        orig[0] = Ac[0];
        orig[1] = Ac[1];
        orig[2] = Ac[2];
        orig[3] = Ac[3];
        bc[0] = nw_c32_make(1.0f, 0.0f);
        bc[1] = nw_c32_make(0.0f, 1.0f);
        ASSERT_EQ_STATUS(nw_mat_c32_from_rowmajor(&ac, Ac, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_factor_c32(NW_UPLO_LOWER, nw_mat_c32_as_const(ac), ac),
                         NW_OK);
        ASSERT_EQ_STATUS(nw_mat_c32_from_rowmajor(&bcm, bc, 2, 1), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_solve_c32(NW_UPLO_LOWER, nw_mat_c32_as_const(ac), bcm),
                         NW_OK);
        {
            nw_c32 y0 = nw_c32_zero();
            nw_c32 y1 = nw_c32_zero();
            for (k = 0; k < 2; ++k) {
                y0 = nw_c32_add(y0, nw_c32_mul(orig[k], bc[k]));
                y1 = nw_c32_add(y1, nw_c32_mul(orig[2 + k], bc[k]));
            }
            ASSERT_NEAR(y0.re, 1.0f, 1e-4);
            ASSERT_NEAR(y0.im, 0.0f, 1e-4);
            ASSERT_NEAR(y1.re, 0.0f, 1e-4);
            ASSERT_NEAR(y1.im, 1.0f, 1e-4);
        }
    }

    {
        nw_c64 Az[4];
        nw_c64 bz[2];
        nw_mat_c64 az, bzm;
        Az[0] = nw_c64_make(2.0, 0.0);
        Az[1] = nw_c64_make(1.0, -1.0);
        Az[2] = nw_c64_make(1.0, 1.0);
        Az[3] = nw_c64_make(2.0, 0.0);
        bz[0] = nw_c64_make(1.0, 0.0);
        bz[1] = nw_c64_make(0.0, 1.0);
        ASSERT_EQ_STATUS(nw_mat_c64_from_colmajor(&az, Az, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_factor_c64(NW_UPLO_LOWER, nw_mat_c64_as_const(az), az),
                         NW_OK);
        ASSERT_EQ_STATUS(nw_mat_c64_from_colmajor(&bzm, bz, 2, 1), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_solve_c64(NW_UPLO_LOWER, nw_mat_c64_as_const(az), bzm),
                         NW_OK);
        ASSERT(isfinite(bz[0].re) && isfinite(bz[0].im));
        ASSERT(isfinite(bz[1].re) && isfinite(bz[1].im));
    }

    {
        float M[4] = {4.0f, 1.0f, 1.0f, 3.0f};
        float rhs[2] = {1.0f, 2.0f};
        nw_mat_f32 mm, rhs_cm;
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&mm, M, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(mm), mm),
                         NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&rhs_cm, rhs, 2, 1), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_solve_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(mm), rhs_cm),
                         NW_UNSUPPORTED);
    }

    {
        float buf[8];
        nw_mat_f32 sk;
        size_t i;
        for (i = 0; i < 8; ++i) {
            buf[i] = 0.0f;
        }
        buf[0] = 4.0f;
        buf[2] = 1.0f;
        buf[3] = 1.0f;
        buf[5] = 3.0f;
        ASSERT_EQ_STATUS(nw_mat_f32_make(&sk, buf, 8, 0, 2, 2, 3, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(sk), sk),
                         NW_UNSUPPORTED);
    }

    {
        nw_mat_f32 z;
        nw_mat_f32 zb;
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&z, NULL, 0, 0), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(z), z),
                         NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&zb, NULL, 0, 0), NW_OK);
        ASSERT_EQ_STATUS(nw_chol_solve_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(z), zb),
                         NW_OK);
    }

    printf("PASS test_lapack_only\n");
    return 0;
}
