#include "numberwang/numberwang.h"
#include "test_common.h"

static int test_expm_n0_n1(void) {
    unsigned char storage[4096];
    nw_workspace ws;
    nw_workspace empty;
    nw_mat_f32 a, f;
    nw_cmat_f32 ca;
    float Abuf[1] = {1.0f};
    float Fbuf[1] = {0.0f};
    nw_workspace_need need;

    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&a, NULL, 0, 0), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&f, NULL, 0, 0), NW_OK);
    ca = nw_mat_f32_as_const(a);
    ASSERT_EQ_STATUS(nw_expm_f32(ca, f, NULL), NW_OK);

    ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&a, Abuf, 1, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&f, Fbuf, 1, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_expm_work_f32(1, &need), NW_OK);
    ASSERT(need.bytes > 0);
    ASSERT_EQ_STATUS(nw_expm_f32(nw_mat_f32_as_const(a), f, &ws), NW_OK);
    ASSERT_NEAR(Fbuf[0], expf(1.0f), 1e-5f);

    ASSERT_EQ_STATUS(nw_workspace_init(&empty, NULL, 0, 32), NW_OK);
    Fbuf[0] = 0.0f;
    ASSERT_EQ_STATUS(nw_expm_f32(nw_mat_f32_as_const(a), f, &empty),
                     NW_INSUFFICIENT_WORKSPACE);
    ASSERT_NEAR(Fbuf[0], 0.0f, 0.0f);
    return 0;
}

static int test_expm_nilpotent_and_alias(void) {
    unsigned char storage[4096];
    nw_workspace ws;
    float N[4] = {0.0f, 0.0f, 1.0f, 0.0f}; /* col-major [[0,1],[0,0]] */
    float F[4];
    nw_mat_f32 a, f;
    float wide[6] = {0};

    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&a, N, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&f, F, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_expm_f32(nw_mat_f32_as_const(a), f, &ws), NW_OK);
    ASSERT_NEAR(F[0], 1.0f, 1e-5f);
    ASSERT_NEAR(F[1], 0.0f, 1e-5f);
    ASSERT_NEAR(F[2], 1.0f, 1e-5f);
    ASSERT_NEAR(F[3], 1.0f, 1e-5f);

    ASSERT_EQ_STATUS(nw_expm_f32(nw_mat_f32_as_const(a), a, &ws), NW_OK);
    ASSERT_NEAR(N[0], 1.0f, 1e-5f);
    ASSERT_NEAR(N[1], 0.0f, 1e-5f);
    ASSERT_NEAR(N[2], 1.0f, 1e-5f);
    ASSERT_NEAR(N[3], 1.0f, 1e-5f);

    ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&a, wide, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_make(&f, wide, 6, 1, 2, 2, 1, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_expm_f32(nw_mat_f32_as_const(a), f, &ws), NW_INVALID_ARGUMENT);
    return 0;
}

static int test_expm_rotation_diag_shape(void) {
    unsigned char storage[8192];
    nw_workspace ws;
    float A[4] = {0.0f, 4.0f, -4.0f, 0.0f}; /* [[0,-4],[4,0]] col-major */
    float F[4];
    float D[4] = {1.0f, 0.0f, 0.0f, 2.0f};
    float rect[6] = {0};
    nw_mat_f32 a, f;
    float c, s;

    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&a, A, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&f, F, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_expm_f32(nw_mat_f32_as_const(a), f, &ws), NW_OK);
    c = cosf(4.0f);
    s = sinf(4.0f);
    ASSERT_NEAR(F[0], c, 2e-5f);
    ASSERT_NEAR(F[1], s, 2e-5f);
    ASSERT_NEAR(F[2], -s, 2e-5f);
    ASSERT_NEAR(F[3], c, 2e-5f);

    ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&a, D, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_expm_f32(nw_mat_f32_as_const(a), f, &ws), NW_OK);
    ASSERT_NEAR(F[0], expf(1.0f), 1e-5f);
    ASSERT_NEAR(F[1], 0.0f, 1e-5f);
    ASSERT_NEAR(F[2], 0.0f, 1e-5f);
    ASSERT_NEAR(F[3], expf(2.0f), 2e-5f);

    ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&a, rect, 2, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&f, F, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_expm_f32(nw_mat_f32_as_const(a), f, &ws), NW_INVALID_SHAPE);
    return 0;
}

static int test_expm_f64_c64(void) {
    unsigned char storage[8192];
    nw_workspace ws;
    double A[4] = {0.0, 0.0, 1.0, 0.0};
    double F[4];
    double one[1] = {1.0};
    double fout[1];
    nw_mat_f64 a, f;
    nw_c64 C[1];
    nw_c64 CF[1];
    nw_mat_c64 ca, cf;
    nw_c32 Z[1];
    nw_c32 ZF[1];
    nw_mat_c32 za, zf;

    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f64_from_colmajor(&a, A, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f64_from_colmajor(&f, F, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_expm_f64(nw_mat_f64_as_const(a), f, &ws), NW_OK);
    ASSERT_NEAR(F[0], 1.0, 1e-14);
    ASSERT_NEAR(F[1], 0.0, 1e-14);
    ASSERT_NEAR(F[2], 1.0, 1e-14);
    ASSERT_NEAR(F[3], 1.0, 1e-14);

    ASSERT_EQ_STATUS(nw_mat_f64_from_colmajor(&a, one, 1, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f64_from_colmajor(&f, fout, 1, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_expm_f64(nw_mat_f64_as_const(a), f, &ws), NW_OK);
    ASSERT_NEAR(fout[0], exp(1.0), 1e-14);

    C[0] = nw_c64_make(0.0, NW_PI);
    CF[0] = nw_c64_zero();
    ASSERT_EQ_STATUS(nw_mat_c64_from_colmajor(&ca, C, 1, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_c64_from_colmajor(&cf, CF, 1, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_expm_c64(nw_mat_c64_as_const(ca), cf, &ws), NW_OK);
    ASSERT_NEAR(CF[0].re, -1.0, 1e-12);
    ASSERT_NEAR(CF[0].im, 0.0, 1e-12);

    Z[0] = nw_c32_make(1.0f, 0.0f);
    ZF[0] = nw_c32_zero();
    ASSERT_EQ_STATUS(nw_mat_c32_from_colmajor(&za, Z, 1, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_c32_from_colmajor(&zf, ZF, 1, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_expm_c32(nw_mat_c32_as_const(za), zf, &ws), NW_OK);
    ASSERT_NEAR(ZF[0].re, expf(1.0f), 1e-5f);
    ASSERT_NEAR(ZF[0].im, 0.0f, 1e-5f);
    return 0;
}

int test_funm(void) {
    if (test_expm_n0_n1()) {
        return 1;
    }
    if (test_expm_nilpotent_and_alias()) {
        return 1;
    }
    if (test_expm_rotation_diag_shape()) {
        return 1;
    }
    if (test_expm_f64_c64()) {
        return 1;
    }
    printf("PASS test_funm\n");
    return 0;
}
