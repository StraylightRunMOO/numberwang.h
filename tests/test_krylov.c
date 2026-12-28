#include "numberwang/numberwang.h"
#include "test_common.h"

static nw_status fail_matvec_f32(const float *x, float *y, size_t n, void *ud) {
    (void)x;
    (void)y;
    (void)n;
    (void)ud;
    return NW_CALLBACK_FAILED;
}

static int test_cg_spd(void) {
    unsigned char storage[4096];
    nw_workspace ws;
    nw_workspace empty;
    float S[4] = {4.0f, 1.0f, 1.0f, 3.0f};
    float b[2] = {1.0f, 2.0f};
    float x[2] = {0.0f, 0.0f};
    nw_mat_f32 a;
    nw_krylov_stats stats;
    nw_workspace_need need;

    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, S, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_cg_work_f32(2, &need), NW_OK);
    ASSERT(need.bytes >= 2u * 3u * sizeof(float));
    ASSERT_EQ_STATUS(nw_cg_mat_f32(nw_mat_f32_as_const(a), b, x, 2, 1e-6f, 8, &ws, &stats),
                     NW_OK);
    ASSERT_NEAR(x[0], 1.0f / 11.0f, 1e-5f);
    ASSERT_NEAR(x[1], 7.0f / 11.0f, 1e-5f);
    ASSERT(stats.n_iter >= 1);
    ASSERT(stats.n_matvec >= 1);
    ASSERT(stats.residual <= 1e-5);

    ASSERT_EQ_STATUS(nw_cg_f32(NULL, b, x, 0, 1e-6f, 1, NULL, NULL, NULL), NW_OK);

    x[0] = x[1] = 0.0f;
    ASSERT_EQ_STATUS(nw_workspace_init(&empty, NULL, 0, 32), NW_OK);
    ASSERT_EQ_STATUS(nw_cg_mat_f32(nw_mat_f32_as_const(a), b, x, 2, 1e-6f, 8, &empty, NULL),
                     NW_INSUFFICIENT_WORKSPACE);
    ASSERT_NEAR(x[0], 0.0f, 0.0f);

    ASSERT_EQ_STATUS(nw_cg_f32(fail_matvec_f32, b, x, 2, 1e-6f, 8, NULL, &ws, NULL),
                     NW_CALLBACK_FAILED);
    return 0;
}

static int test_cg_not_spd(void) {
    unsigned char storage[4096];
    nw_workspace ws;
    float S[4] = {1.0f, 0.0f, 0.0f, -1.0f};
    float b[2] = {1.0f, 1.0f};
    float x[2] = {0.0f, 0.0f};
    nw_mat_f32 a;

    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, S, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_cg_mat_f32(nw_mat_f32_as_const(a), b, x, 2, 1e-8f, 8, &ws, NULL),
                     NW_NOT_POSITIVE_DEFINITE);
    return 0;
}

static int test_gmres_nonsym(void) {
    unsigned char storage[8192];
    nw_workspace ws;
    float S[4] = {1.0f, 0.0f, 2.0f, 3.0f}; /* [[1,2],[0,3]] col-major */
    float b[2] = {1.0f, 1.0f};
    float x[2] = {0.0f, 0.0f};
    nw_mat_f32 a;
    nw_krylov_stats stats;

    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&a, S, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_gmres_mat_f32(nw_mat_f32_as_const(a), b, x, 2, 2, 1e-6f, 8, &ws, &stats),
                     NW_OK);
    ASSERT_NEAR(x[0], 1.0f / 3.0f, 1e-5f);
    ASSERT_NEAR(x[1], 1.0f / 3.0f, 1e-5f);
    ASSERT(stats.residual <= 1e-5);

    x[0] = x[1] = 0.0f;
    ASSERT_EQ_STATUS(nw_gmres_mat_f32(nw_mat_f32_as_const(a), b, x, 2, 0, 1e-6f, 8, &ws, NULL),
                     NW_INVALID_ARGUMENT);
    return 0;
}

static int test_expmv_rotation(void) {
    unsigned char storage[8192];
    nw_workspace ws;
    float S[4] = {0.0f, (float)NW_PI_2, -(float)NW_PI_2, 0.0f}; /* [[0,-pi/2],[pi/2,0]] */
    float v[2] = {1.0f, 0.0f};
    float y[2] = {99.0f, 99.0f};
    nw_mat_f32 a;

    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&a, S, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_expmv_mat_f32(nw_mat_f32_as_const(a), 1.0f, v, y, 2, 2, &ws), NW_OK);
    ASSERT_NEAR(y[0], 0.0f, 2e-5f);
    ASSERT_NEAR(y[1], 1.0f, 2e-5f);

    y[0] = 99.0f;
    y[1] = 99.0f;
    ASSERT_EQ_STATUS(nw_expmv_mat_f32(nw_mat_f32_as_const(a), 0.0f, v, y, 2, 2, &ws), NW_OK);
    ASSERT_NEAR(y[0], 1.0f, 0.0f);
    ASSERT_NEAR(y[1], 0.0f, 0.0f);
    return 0;
}

static int test_krylov_f64(void) {
    unsigned char storage[8192];
    nw_workspace ws;
    double S[4] = {4.0, 1.0, 1.0, 3.0};
    double b[2] = {1.0, 2.0};
    double x[2] = {0.0, 0.0};
    double G[4] = {1.0, 0.0, 2.0, 3.0};
    double gb[2] = {1.0, 1.0};
    double gx[2] = {0.0, 0.0};
    double R[4] = {0.0, NW_PI_2, -NW_PI_2, 0.0};
    double v[2] = {1.0, 0.0};
    double y[2];
    nw_mat_f64 a;
    nw_krylov_stats stats;

    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f64_from_rowmajor(&a, S, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_cg_mat_f64(nw_mat_f64_as_const(a), b, x, 2, 1e-12, 8, &ws, &stats),
                     NW_OK);
    ASSERT_NEAR(x[0], 1.0 / 11.0, 1e-12);
    ASSERT_NEAR(x[1], 7.0 / 11.0, 1e-12);

    ASSERT_EQ_STATUS(nw_mat_f64_from_colmajor(&a, G, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_gmres_mat_f64(nw_mat_f64_as_const(a), gb, gx, 2, 2, 1e-12, 8, &ws, NULL),
                     NW_OK);
    ASSERT_NEAR(gx[0], 1.0 / 3.0, 1e-12);
    ASSERT_NEAR(gx[1], 1.0 / 3.0, 1e-12);

    ASSERT_EQ_STATUS(nw_mat_f64_from_colmajor(&a, R, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_expmv_mat_f64(nw_mat_f64_as_const(a), 1.0, v, y, 2, 2, &ws), NW_OK);
    ASSERT_NEAR(y[0], 0.0, 1e-12);
    ASSERT_NEAR(y[1], 1.0, 1e-12);
    return 0;
}

int test_krylov(void) {
    if (test_cg_spd()) {
        return 1;
    }
    if (test_cg_not_spd()) {
        return 1;
    }
    if (test_gmres_nonsym()) {
        return 1;
    }
    if (test_expmv_rotation()) {
        return 1;
    }
    if (test_krylov_f64()) {
        return 1;
    }
    printf("PASS test_krylov\n");
    return 0;
}
