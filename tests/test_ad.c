#include "numberwang/numberwang.h"
#include "test_common.h"

static nw_status map_sq_f32(const nw_dual_f32 *x, size_t n, nw_dual_f32 *y, size_t m, void *ud) {
    (void)ud;
    if (n != 1 || m != 1 || !x || !y) {
        return NW_INVALID_ARGUMENT;
    }
    y[0] = nw_dual_f32_sq(x[0]);
    return NW_OK;
}

static nw_status map_sin_f32(const nw_dual_f32 *x, size_t n, nw_dual_f32 *y, size_t m, void *ud) {
    (void)ud;
    if (n != 1 || m != 1 || !x || !y) {
        return NW_INVALID_ARGUMENT;
    }
    y[0] = nw_dual_f32_sin(x[0]);
    return NW_OK;
}

static nw_status map_sin_sq_f32(const nw_dual_f32 *x, size_t n, nw_dual_f32 *y, size_t m, void *ud) {
    (void)ud;
    if (n != 1 || m != 1 || !x || !y) {
        return NW_INVALID_ARGUMENT;
    }
    y[0] = nw_dual_f32_sin(nw_dual_f32_sq(x[0]));
    return NW_OK;
}

static nw_status map_xy_f32(const nw_dual_f32 *x, size_t n, nw_dual_f32 *y, size_t m, void *ud) {
    (void)ud;
    if (n != 2 || m != 2 || !x || !y) {
        return NW_INVALID_ARGUMENT;
    }
    y[0] = nw_dual_f32_add(nw_dual_f32_sq(x[0]), x[1]);
    y[1] = nw_dual_f32_mul(x[0], x[1]);
    return NW_OK;
}

static nw_status real_xy_f32(const float *x, size_t n, float *y, size_t m, void *ud) {
    (void)ud;
    if (n != 2 || m != 2 || !x || !y) {
        return NW_INVALID_ARGUMENT;
    }
    y[0] = x[0] * x[0] + x[1];
    y[1] = x[0] * x[1];
    return NW_OK;
}

static nw_status h_x2y_f32(const nw_hdual_f32 *x, size_t n, nw_hdual_f32 *y, void *ud) {
    (void)ud;
    if (n != 2 || !x || !y) {
        return NW_INVALID_ARGUMENT;
    }
    *y = nw_hdual_f32_mul(nw_hdual_f32_sq(x[0]), x[1]);
    return NW_OK;
}

static nw_status h_sq_f32(const nw_hdual_f32 *x, size_t n, nw_hdual_f32 *y, void *ud) {
    (void)ud;
    if (n != 1 || !x || !y) {
        return NW_INVALID_ARGUMENT;
    }
    *y = nw_hdual_f32_sq(x[0]);
    return NW_OK;
}

static nw_status map_fail_f32(const nw_dual_f32 *x, size_t n, nw_dual_f32 *y, size_t m, void *ud) {
    (void)x;
    (void)n;
    (void)y;
    (void)m;
    (void)ud;
    return NW_CALLBACK_FAILED;
}

static nw_status map_xy_f64(const nw_dual_f64 *x, size_t n, nw_dual_f64 *y, size_t m, void *ud) {
    (void)ud;
    if (n != 2 || m != 2 || !x || !y) {
        return NW_INVALID_ARGUMENT;
    }
    y[0] = nw_dual_f64_add(nw_dual_f64_sq(x[0]), x[1]);
    y[1] = nw_dual_f64_mul(x[0], x[1]);
    return NW_OK;
}

static nw_status h_x2y_f64(const nw_hdual_f64 *x, size_t n, nw_hdual_f64 *y, void *ud) {
    (void)ud;
    if (n != 2 || !x || !y) {
        return NW_INVALID_ARGUMENT;
    }
    *y = nw_hdual_f64_mul(nw_hdual_f64_sq(x[0]), x[1]);
    return NW_OK;
}

static nw_status cstep_sq(nw_c64 z, nw_c64 *y, void *ud) {
    (void)ud;
    if (!y) {
        return NW_INVALID_ARGUMENT;
    }
    *y = nw_c64_mul(z, z);
    return NW_OK;
}

static nw_status cstep_cubic(nw_c64 z, nw_c64 *y, void *ud) {
    (void)ud;
    if (!y) {
        return NW_INVALID_ARGUMENT;
    }
    *y = nw_c64_mul(nw_c64_mul(z, z), z);
    return NW_OK;
}

static int test_dual_algebra(void) {
    nw_dual_f32 d, s, q, lg, pw, tn, hp;
    d = nw_dual_f32_var(3.0f);
    d = nw_dual_f32_sq(d);
    ASSERT_NEAR(d.r, 9.0f, 1e-6);
    ASSERT_NEAR(d.e, 6.0f, 1e-6);

    d = nw_dual_f32_sin(nw_dual_f32_var(0.0f));
    ASSERT_NEAR(d.r, 0.0f, 1e-6);
    ASSERT_NEAR(d.e, 1.0f, 1e-6);

    d = nw_dual_f32_sin(nw_dual_f32_sq(nw_dual_f32_var(1.0f)));
    ASSERT_NEAR(d.r, sinf(1.0f), 1e-6);
    ASSERT_NEAR(d.e, 2.0f * cosf(1.0f), 1e-5);

    d = nw_dual_f32_mul(nw_dual_f32_var(2.0f), nw_dual_f32_const(5.0f));
    ASSERT_NEAR(d.r, 10.0f, 1e-6);
    ASSERT_NEAR(d.e, 5.0f, 1e-6);

    d = nw_dual_f32_abs(nw_dual_f32_make(-2.0f, 3.0f));
    ASSERT_NEAR(d.r, 2.0f, 1e-6);
    ASSERT_NEAR(d.e, -3.0f, 1e-6);
    d = nw_dual_f32_abs(nw_dual_f32_make(0.0f, 4.0f));
    ASSERT_NEAR(d.r, 0.0f, 0.0f);
    ASSERT_NEAR(d.e, 0.0f, 0.0f);

    ASSERT_EQ_STATUS(nw_dual_f32_sqrt(nw_dual_f32_make(-1.0f, 1.0f), &s), NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_dual_f32_log(nw_dual_f32_make(0.0f, 1.0f), &lg), NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_dual_f32_inv(nw_dual_f32_make(0.0f, 1.0f), &q), NW_NONFINITE);
    ASSERT_EQ_STATUS(nw_dual_f32_div(nw_dual_f32_var(1.0f), nw_dual_f32_zero(), &q),
                     NW_NONFINITE);
    ASSERT_EQ_STATUS(nw_dual_f32_sqrt(nw_dual_f32_zero(), &s), NW_OK);
    ASSERT_NEAR(s.r, 0.0f, 0.0f);
    ASSERT_NEAR(s.e, 0.0f, 0.0f);
    ASSERT_EQ_STATUS(nw_dual_f32_sqrt(nw_dual_f32_make(0.0f, 1.0f), &s), NW_NONFINITE);
    ASSERT_EQ_STATUS(nw_dual_f32_pow(nw_dual_f32_var(4.0f), 0.5f, &pw), NW_OK);
    ASSERT_NEAR(pw.r, 2.0f, 1e-6);
    ASSERT_NEAR(pw.e, 0.25f, 1e-5);
    ASSERT_EQ_STATUS(nw_dual_f32_tan(nw_dual_f32_var(0.0f), &tn), NW_OK);
    ASSERT_NEAR(tn.r, 0.0f, 1e-6);
    ASSERT_NEAR(tn.e, 1.0f, 1e-6);
    ASSERT_EQ_STATUS(nw_dual_f32_hypot(nw_dual_f32_var(3.0f), nw_dual_f32_const(4.0f), &hp),
                     NW_OK);
    ASSERT_NEAR(hp.r, 5.0f, 1e-6);
    ASSERT_NEAR(hp.e, 3.0f / 5.0f, 1e-5);
    return 0;
}

static int test_jacobian_and_fd(void) {
    float x[2] = {2.0f, 3.0f};
    float y[2];
    float J[4];
    float Jfd[4];
    float g[2];
    float ys;
    unsigned char storage[1024];
    nw_workspace ws;
    nw_workspace_need need;
    float dir[2] = {1.0f, -1.0f};

    ASSERT_EQ_STATUS(nw_jacobian_work_f32(2, 2, &need), NW_OK);
    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT(need.bytes <= sizeof(storage));
    ASSERT_EQ_STATUS(nw_jacobian_f32(map_xy_f32, x, 2, y, 2, J, NULL, &ws), NW_OK);
    ASSERT_NEAR(y[0], 7.0f, 1e-6);
    ASSERT_NEAR(y[1], 6.0f, 1e-6);
    ASSERT_NEAR(J[0], 4.0f, 1e-6);
    ASSERT_NEAR(J[1], 1.0f, 1e-6);
    ASSERT_NEAR(J[2], 3.0f, 1e-6);
    ASSERT_NEAR(J[3], 2.0f, 1e-6);

    ASSERT_EQ_STATUS(nw_gradient_f32(map_sq_f32, x, 1, &ys, g, NULL, &ws), NW_OK);
    ASSERT_NEAR(ys, 4.0f, 1e-6);
    ASSERT_NEAR(g[0], 4.0f, 1e-6);

    {
        float y2[2];
        float dy2[2];
        ASSERT_EQ_STATUS(nw_directional_f32(map_xy_f32, x, dir, 2, y2, dy2, 2, NULL, &ws),
                         NW_OK);
        ASSERT_NEAR(y2[0], 7.0f, 1e-6);
        ASSERT_NEAR(dy2[0], 4.0f * 1.0f + 1.0f * (-1.0f), 1e-5);
        ASSERT_NEAR(dy2[1], 3.0f * 1.0f + 2.0f * (-1.0f), 1e-5);
    }

    ASSERT_EQ_STATUS(nw_fd_jacobian_f32(real_xy_f32, x, 2, y, 2, Jfd, 1e-3f, NULL, &ws),
                     NW_OK);
    ASSERT_NEAR(Jfd[0], J[0], 2e-3);
    ASSERT_NEAR(Jfd[1], J[1], 2e-3);
    ASSERT_NEAR(Jfd[2], J[2], 2e-3);
    ASSERT_NEAR(Jfd[3], J[3], 2e-3);

    {
        nw_workspace empty;
        float xv = 3.0f, yv, Jv;
        ASSERT_EQ_STATUS(nw_workspace_init(&empty, NULL, 0, 32), NW_OK);
        ASSERT_EQ_STATUS(nw_jacobian_f32(map_sq_f32, &xv, 1, &yv, 1, &Jv, NULL, &empty),
                         NW_INSUFFICIENT_WORKSPACE);
        ASSERT_EQ_STATUS(nw_jacobian_f32(map_fail_f32, &xv, 1, &yv, 1, &Jv, NULL, &ws),
                         NW_CALLBACK_FAILED);
        ASSERT_EQ_STATUS(nw_jacobian_f32(NULL, NULL, 0, NULL, 0, NULL, NULL, NULL), NW_OK);
    }

    {
        float xv = 1.0f, yv, Jv;
        ASSERT_EQ_STATUS(nw_jacobian_f32(map_sin_f32, &xv, 1, &yv, 1, &Jv, NULL, &ws), NW_OK);
        ASSERT_NEAR(yv, sinf(1.0f), 1e-6);
        ASSERT_NEAR(Jv, cosf(1.0f), 1e-5);
        ASSERT_EQ_STATUS(nw_jacobian_f32(map_sin_sq_f32, &xv, 1, &yv, 1, &Jv, NULL, &ws),
                         NW_OK);
        ASSERT_NEAR(yv, sinf(1.0f), 1e-6);
        ASSERT_NEAR(Jv, 2.0f * cosf(1.0f), 1e-5);
    }
    return 0;
}

static int test_hessian_hdual(void) {
    float x[2] = {2.0f, 3.0f};
    float y;
    float H[4];
    unsigned char storage[1024];
    nw_workspace ws;
    nw_hdual_f32 a, b, p, lg;

    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT_EQ_STATUS(nw_hessian_f32(h_x2y_f32, x, 2, &y, H, NULL, &ws), NW_OK);
    ASSERT_NEAR(y, 12.0f, 1e-6);
    ASSERT_NEAR(H[0], 6.0f, 1e-5);
    ASSERT_NEAR(H[1], 4.0f, 1e-5);
    ASSERT_NEAR(H[2], 4.0f, 1e-5);
    ASSERT_NEAR(H[3], 0.0f, 1e-6);

    {
        float xv = 5.0f, yv, Hv;
        ASSERT_EQ_STATUS(nw_hessian_f32(h_sq_f32, &xv, 1, &yv, &Hv, NULL, &ws), NW_OK);
        ASSERT_NEAR(yv, 25.0f, 1e-6);
        ASSERT_NEAR(Hv, 2.0f, 1e-6);
    }

    a = nw_hdual_f32_var_diag(2.0f);
    b = nw_hdual_f32_exp(a);
    ASSERT_NEAR(b.r, expf(2.0f), 1e-5);
    ASSERT_NEAR(b.e12, expf(2.0f), 1e-4);

    ASSERT_EQ_STATUS(nw_hdual_f32_log(nw_hdual_f32_var_e1(1.0f), &lg), NW_OK);
    ASSERT_NEAR(lg.r, 0.0f, 1e-6);
    ASSERT_NEAR(lg.e1, 1.0f, 1e-6);
    ASSERT_EQ_STATUS(nw_hdual_f32_sqrt(nw_hdual_f32_make(-1.0f, 0, 0, 0), &p),
                     NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_hdual_f32_inv(nw_hdual_f32_zero(), &p), NW_NONFINITE);
    return 0;
}

static int test_dual3_and_cstep(void) {
    nw_dual3_f32 a, b, c;
    nw_dual_f32 n, d;
    double y, dy;
    a = nw_dual3_f32_make(nw_dual_f32_var(1.0f), nw_dual_f32_const(0.0f),
                          nw_dual_f32_const(0.0f));
    b = nw_dual3_f32_make(nw_dual_f32_const(0.0f), nw_dual_f32_const(1.0f),
                          nw_dual_f32_const(0.0f));
    d = nw_dual3_f32_dot(a, a);
    ASSERT_NEAR(d.r, 1.0f, 1e-6);
    ASSERT_NEAR(d.e, 2.0f, 1e-6);
    ASSERT_EQ_STATUS(nw_dual3_f32_norm(a, &n), NW_OK);
    ASSERT_NEAR(n.r, 1.0f, 1e-6);
    ASSERT_NEAR(n.e, 1.0f, 1e-6);
    c = nw_dual3_f32_cross(a, b);
    ASSERT_NEAR(c.z.r, 1.0f, 1e-6);

    ASSERT_EQ_STATUS(nw_cstep_deriv_f64(cstep_sq, 3.0, 1e-20, &y, &dy, NULL), NW_OK);
    ASSERT_NEAR(y, 9.0, 1e-12);
    ASSERT_NEAR(dy, 6.0, 1e-12);
    ASSERT_EQ_STATUS(nw_cstep_deriv_f64(cstep_cubic, 3.0, 1e-20, &y, &dy, NULL), NW_OK);
    ASSERT_NEAR(y, 27.0, 1e-12);
    ASSERT_NEAR(dy, 27.0, 1e-12);
    ASSERT_EQ_STATUS(nw_cstep_deriv_f64(cstep_sq, 3.0, 0.0, &y, &dy, NULL),
                     NW_INVALID_ARGUMENT);
    return 0;
}

static int test_f64_parity(void) {
    double x[2] = {2.0, 3.0};
    double y[2];
    double J[4];
    double H[4];
    double yv;
    unsigned char storage[1024];
    nw_workspace ws;
    nw_dual_f64 d;

    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT_EQ_STATUS(nw_jacobian_f64(map_xy_f64, x, 2, y, 2, J, NULL, &ws), NW_OK);
    ASSERT_NEAR(y[0], 7.0, 1e-12);
    ASSERT_NEAR(J[0], 4.0, 1e-12);
    ASSERT_NEAR(J[3], 2.0, 1e-12);
    ASSERT_EQ_STATUS(nw_hessian_f64(h_x2y_f64, x, 2, &yv, H, NULL, &ws), NW_OK);
    ASSERT_NEAR(yv, 12.0, 1e-12);
    ASSERT_NEAR(H[0], 6.0, 1e-12);
    ASSERT_NEAR(H[1], 4.0, 1e-12);

    d = nw_dual_f64_sin(nw_dual_f64_sq(nw_dual_f64_var(1.0)));
    ASSERT_NEAR(d.r, sin(1.0), 1e-14);
    ASSERT_NEAR(d.e, 2.0 * cos(1.0), 1e-14);
    return 0;
}

int test_ad(void) {
    if (test_dual_algebra()) {
        return 1;
    }
    if (test_jacobian_and_fd()) {
        return 1;
    }
    if (test_hessian_hdual()) {
        return 1;
    }
    if (test_dual3_and_cstep()) {
        return 1;
    }
    if (test_f64_parity()) {
        return 1;
    }
    printf("PASS test_ad\n");
    return 0;
}
