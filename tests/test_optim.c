#include "numberwang/numberwang.h"
#include "test_common.h"

static nw_status quad_fg_f32(const float *theta, size_t n, float *f, float *g, void *ud) {
    (void)ud;
    if (n != 2 || !theta || !f || !g) {
        return NW_INVALID_ARGUMENT;
    }
    g[0] = theta[0] - 1.0f;
    g[1] = theta[1] + 2.0f;
    *f = 0.5f * g[0] * g[0] + 0.5f * g[1] * g[1];
    return NW_OK;
}

static nw_status fail_fg_f32(const float *theta, size_t n, float *f, float *g, void *ud) {
    (void)theta;
    (void)n;
    (void)f;
    (void)g;
    (void)ud;
    return NW_CALLBACK_FAILED;
}

static nw_status rosen_fg_f32(const float *theta, size_t n, float *f, float *g, void *ud) {
    float x, y, a, b;
    (void)ud;
    if (n != 2 || !theta || !f || !g) {
        return NW_INVALID_ARGUMENT;
    }
    x = theta[0];
    y = theta[1];
    a = 1.0f - x;
    b = y - x * x;
    *f = a * a + 100.0f * b * b;
    g[0] = -2.0f * a - 400.0f * x * b;
    g[1] = 200.0f * b;
    return NW_OK;
}

static nw_status quad_res_f32(const float *theta, size_t n, float *r, size_t m, void *ud) {
    (void)ud;
    if (n != 2 || m != 2 || !theta || !r) {
        return NW_INVALID_ARGUMENT;
    }
    r[0] = theta[0] - 1.0f;
    r[1] = theta[1] + 2.0f;
    return NW_OK;
}

static nw_status quad_jac_f32(const float *theta, size_t n, float *J, size_t m, void *ud) {
    (void)theta;
    (void)ud;
    if (n != 2 || m != 2 || !J) {
        return NW_INVALID_ARGUMENT;
    }
    J[0] = 1.0f;
    J[1] = 0.0f;
    J[2] = 0.0f;
    J[3] = 1.0f;
    return NW_OK;
}

static nw_status rosen_res_f32(const float *theta, size_t n, float *r, size_t m, void *ud) {
    (void)ud;
    if (n != 2 || m != 2 || !theta || !r) {
        return NW_INVALID_ARGUMENT;
    }
    r[0] = 1.0f - theta[0];
    r[1] = 10.0f * (theta[1] - theta[0] * theta[0]);
    return NW_OK;
}

static nw_status rosen_jac_f32(const float *theta, size_t n, float *J, size_t m, void *ud) {
    (void)ud;
    if (n != 2 || m != 2 || !theta || !J) {
        return NW_INVALID_ARGUMENT;
    }
    J[0] = -1.0f;
    J[1] = 0.0f;
    J[2] = -20.0f * theta[0];
    J[3] = 10.0f;
    return NW_OK;
}

static nw_status quad_fg_f64(const double *theta, size_t n, double *f, double *g, void *ud) {
    (void)ud;
    if (n != 2 || !theta || !f || !g) {
        return NW_INVALID_ARGUMENT;
    }
    g[0] = theta[0] - 1.0;
    g[1] = theta[1] + 2.0;
    *f = 0.5 * g[0] * g[0] + 0.5 * g[1] * g[1];
    return NW_OK;
}

static nw_status quad_res_f64(const double *theta, size_t n, double *r, size_t m, void *ud) {
    (void)ud;
    if (n != 2 || m != 2 || !theta || !r) {
        return NW_INVALID_ARGUMENT;
    }
    r[0] = theta[0] - 1.0;
    r[1] = theta[1] + 2.0;
    return NW_OK;
}

static nw_status quad_jac_f64(const double *theta, size_t n, double *J, size_t m, void *ud) {
    (void)theta;
    (void)ud;
    if (n != 2 || m != 2 || !J) {
        return NW_INVALID_ARGUMENT;
    }
    J[0] = 1.0;
    J[1] = 0.0;
    J[2] = 0.0;
    J[3] = 1.0;
    return NW_OK;
}

static int test_gd_quadratic(void) {
    unsigned char storage[1024];
    nw_workspace ws;
    nw_workspace empty;
    nw_optim_gd_cfg_f32 cfg;
    nw_optim_stats stats;
    nw_workspace_need need;
    float theta[2] = {0.0f, 0.0f};

    cfg.lr = 0.2f;
    cfg.tol = 1e-5f;
    cfg.max_iter = 80;
    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT_EQ_STATUS(nw_optim_gd_work_f32(2, &need), NW_OK);
    ASSERT(need.bytes >= 2u * 2u * sizeof(float));
    ASSERT_EQ_STATUS(nw_optim_gd_f32(quad_fg_f32, theta, 2, &cfg, NULL, &ws, &stats), NW_OK);
    ASSERT_NEAR(theta[0], 1.0f, 1e-3);
    ASSERT_NEAR(theta[1], -2.0f, 1e-3);
    ASSERT(stats.n_iter >= 1);
    ASSERT(stats.grad_norm <= 1e-5);

    ASSERT_EQ_STATUS(nw_optim_gd_f32(quad_fg_f32, theta, 0, &cfg, NULL, NULL, NULL), NW_OK);

    theta[0] = theta[1] = 0.0f;
    ASSERT_EQ_STATUS(nw_workspace_init(&empty, NULL, 0, 32), NW_OK);
    ASSERT_EQ_STATUS(nw_optim_gd_f32(quad_fg_f32, theta, 2, &cfg, NULL, &empty, NULL),
                     NW_INSUFFICIENT_WORKSPACE);
    ASSERT_NEAR(theta[0], 0.0f, 0.0f);
    ASSERT_EQ_STATUS(nw_optim_gd_f32(fail_fg_f32, theta, 2, &cfg, NULL, &ws, NULL),
                     NW_CALLBACK_FAILED);
    ASSERT_NEAR(theta[0], 0.0f, 0.0f);

    cfg.lr = 0.0f;
    ASSERT_EQ_STATUS(nw_optim_gd_f32(quad_fg_f32, theta, 2, &cfg, NULL, &ws, NULL),
                     NW_INVALID_ARGUMENT);
    cfg.lr = 0.2f;
    cfg.max_iter = 0;
    ASSERT_EQ_STATUS(nw_optim_gd_f32(quad_fg_f32, theta, 2, &cfg, NULL, &ws, NULL),
                     NW_NO_CONVERGENCE);
    return 0;
}

static int test_lbfgs_quad_rosen(void) {
    unsigned char storage[8192];
    nw_workspace ws;
    nw_optim_lbfgs_cfg_f32 cfg;
    nw_optim_stats stats;
    float theta[2] = {0.0f, 0.0f};

    cfg.lr = 1.0f;
    cfg.tol = 1e-6f;
    cfg.c1 = 1e-4f;
    cfg.max_iter = 40;
    cfg.m = 5;
    cfg.max_ls = 8;
    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT_EQ_STATUS(nw_optim_lbfgs_f32(quad_fg_f32, theta, 2, &cfg, NULL, &ws, &stats), NW_OK);
    ASSERT_NEAR(theta[0], 1.0f, 1e-4);
    ASSERT_NEAR(theta[1], -2.0f, 1e-4);

    theta[0] = -1.2f;
    theta[1] = 1.0f;
    cfg.max_iter = 200;
    cfg.m = 8;
    cfg.max_ls = 16;
    cfg.tol = 1e-5f;
    ASSERT_EQ_STATUS(nw_optim_lbfgs_f32(rosen_fg_f32, theta, 2, &cfg, NULL, &ws, &stats), NW_OK);
    ASSERT_NEAR(theta[0], 1.0f, 2e-3);
    ASSERT_NEAR(theta[1], 1.0f, 2e-3);
    return 0;
}

static int test_lm_linear_rosen(void) {
    unsigned char storage[8192];
    nw_workspace ws;
    nw_optim_lm_cfg_f32 cfg;
    nw_optim_stats stats;
    float theta[2] = {0.0f, 0.0f};

    cfg.tol = 1e-6f;
    cfg.lambda = 1e-3f;
    cfg.lambda_up = 10.0f;
    cfg.lambda_down = 10.0f;
    cfg.max_iter = 20;
    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT_EQ_STATUS(nw_optim_lm_f32(quad_res_f32, quad_jac_f32, theta, 2, 2, &cfg, NULL, &ws, &stats),
                     NW_OK);
    ASSERT_NEAR(theta[0], 1.0f, 1e-5);
    ASSERT_NEAR(theta[1], -2.0f, 1e-5);

    theta[0] = -1.2f;
    theta[1] = 1.0f;
    cfg.max_iter = 50;
    cfg.lambda = 1e-2f;
    ASSERT_EQ_STATUS(nw_optim_lm_f32(rosen_res_f32, rosen_jac_f32, theta, 2, 2, &cfg, NULL, &ws, &stats),
                     NW_OK);
    ASSERT_NEAR(theta[0], 1.0f, 2e-3);
    ASSERT_NEAR(theta[1], 1.0f, 2e-3);

    ASSERT_EQ_STATUS(nw_optim_lm_f32(quad_res_f32, quad_jac_f32, theta, 0, 2, &cfg, NULL, NULL, NULL),
                     NW_OK);
    return 0;
}

static int test_optim_f64(void) {
    unsigned char storage[8192];
    nw_workspace ws;
    nw_optim_gd_cfg_f64 gd;
    nw_optim_lbfgs_cfg_f64 lb;
    nw_optim_lm_cfg_f64 lm;
    double theta[2];

    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    theta[0] = 0.0;
    theta[1] = 0.0;
    gd.lr = 0.2;
    gd.tol = 1e-10;
    gd.max_iter = 200;
    ASSERT_EQ_STATUS(nw_optim_gd_f64(quad_fg_f64, theta, 2, &gd, NULL, &ws, NULL), NW_OK);
    ASSERT_NEAR(theta[0], 1.0, 1e-10);
    ASSERT_NEAR(theta[1], -2.0, 1e-10);

    theta[0] = 0.0;
    theta[1] = 0.0;
    lb.lr = 1.0;
    lb.tol = 1e-12;
    lb.c1 = 1e-4;
    lb.max_iter = 40;
    lb.m = 5;
    lb.max_ls = 8;
    ASSERT_EQ_STATUS(nw_optim_lbfgs_f64(quad_fg_f64, theta, 2, &lb, NULL, &ws, NULL), NW_OK);
    ASSERT_NEAR(theta[0], 1.0, 1e-10);
    ASSERT_NEAR(theta[1], -2.0, 1e-10);

    theta[0] = 0.0;
    theta[1] = 0.0;
    lm.tol = 1e-12;
    lm.lambda = 0.0;
    lm.lambda_up = 10.0;
    lm.lambda_down = 10.0;
    lm.max_iter = 8;
    ASSERT_EQ_STATUS(nw_optim_lm_f64(quad_res_f64, quad_jac_f64, theta, 2, 2, &lm, NULL, &ws, NULL),
                     NW_OK);
    ASSERT_NEAR(theta[0], 1.0, 1e-12);
    ASSERT_NEAR(theta[1], -2.0, 1e-12);
    return 0;
}

int test_optim(void) {
    if (test_gd_quadratic()) {
        return 1;
    }
    if (test_lbfgs_quad_rosen()) {
        return 1;
    }
    if (test_lm_linear_rosen()) {
        return 1;
    }
    if (test_optim_f64()) {
        return 1;
    }
    printf("PASS test_optim\n");
    return 0;
}
