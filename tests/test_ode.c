#include "numberwang/numberwang.h"
#include "test_common.h"

static nw_status exp_rhs_f32(float t, const float *y, size_t n, float *dydt, void *ud) {
    (void)t;
    (void)ud;
    if (n != 1 || !y || !dydt) {
        return NW_INVALID_ARGUMENT;
    }
    dydt[0] = y[0];
    return NW_OK;
}

static nw_status ho_rhs_f32(float t, const float *y, size_t n, float *dydt, void *ud) {
    (void)t;
    (void)ud;
    if (n != 2 || !y || !dydt) {
        return NW_INVALID_ARGUMENT;
    }
    dydt[0] = y[1];
    dydt[1] = -y[0];
    return NW_OK;
}

static nw_status ho_dual_f32(float t, const nw_dual_f32 *y, size_t n, nw_dual_f32 *dydt, void *ud) {
    (void)t;
    (void)ud;
    if (n != 2 || !y || !dydt) {
        return NW_INVALID_ARGUMENT;
    }
    dydt[0] = y[1];
    dydt[1] = nw_dual_f32_neg(y[0]);
    return NW_OK;
}

static nw_status ho_acc_f32(float t, const float *x, const float *v, size_t n, float *a, void *ud) {
    size_t i;
    (void)t;
    (void)v;
    (void)ud;
    if (!x || !a) {
        return NW_INVALID_ARGUMENT;
    }
    for (i = 0; i < n; ++i) {
        a[i] = -x[i];
    }
    return NW_OK;
}

static nw_status fail_rhs_f32(float t, const float *y, size_t n, float *dydt, void *ud) {
    (void)t;
    (void)y;
    (void)n;
    (void)dydt;
    (void)ud;
    return NW_CALLBACK_FAILED;
}

static nw_status exp_rhs_f64(double t, const double *y, size_t n, double *dydt, void *ud) {
    (void)t;
    (void)ud;
    if (n != 1 || !y || !dydt) {
        return NW_INVALID_ARGUMENT;
    }
    dydt[0] = y[0];
    return NW_OK;
}

static nw_status ho_rhs_f64(double t, const double *y, size_t n, double *dydt, void *ud) {
    (void)t;
    (void)ud;
    if (n != 2 || !y || !dydt) {
        return NW_INVALID_ARGUMENT;
    }
    dydt[0] = y[1];
    dydt[1] = -y[0];
    return NW_OK;
}

static nw_status ho_dual_f64(double t, const nw_dual_f64 *y, size_t n, nw_dual_f64 *dydt, void *ud) {
    (void)t;
    (void)ud;
    if (n != 2 || !y || !dydt) {
        return NW_INVALID_ARGUMENT;
    }
    dydt[0] = y[1];
    dydt[1] = nw_dual_f64_neg(y[0]);
    return NW_OK;
}

static int test_rk4_exp(void) {
    float y = 1.0f;
    float y0 = 1.0f;
    unsigned char storage[256];
    nw_workspace ws;
    nw_workspace empty;
    nw_ode_stats stats;
    float t;

    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT_EQ_STATUS(nw_ode_rk4_f32(exp_rhs_f32, 0.0f, &y, 1, 0.1f, NULL, &ws), NW_OK);
    ASSERT_NEAR(y, 1.105170918f, 1e-6);

    y = y0;
    ASSERT_EQ_STATUS(nw_ode_rk4_f32(exp_rhs_f32, 0.0f, &y, 1, 0.0f, NULL, &ws), NW_OK);
    ASSERT_NEAR(y, 1.0f, 0.0f);
    ASSERT_EQ_STATUS(nw_ode_rk4_f32(NULL, 0.0f, &y, 0, 0.1f, NULL, NULL), NW_OK);

    ASSERT_EQ_STATUS(nw_workspace_init(&empty, NULL, 0, 32), NW_OK);
    y = y0;
    ASSERT_EQ_STATUS(nw_ode_rk4_f32(exp_rhs_f32, 0.0f, &y, 1, 0.1f, NULL, &empty),
                     NW_INSUFFICIENT_WORKSPACE);
    ASSERT_NEAR(y, 1.0f, 0.0f);
    ASSERT_EQ_STATUS(nw_ode_rk4_f32(fail_rhs_f32, 0.0f, &y, 1, 0.1f, NULL, &ws),
                     NW_CALLBACK_FAILED);
    ASSERT_NEAR(y, 1.0f, 0.0f);

    y = 1.0f;
    t = 0.0f;
    ASSERT_EQ_STATUS(nw_ode_rk4_n_f32(exp_rhs_f32, &t, &y, 1, 0.1f, 10, NULL, &ws, &stats),
                     NW_OK);
    ASSERT_NEAR(t, 1.0f, 1e-6);
    ASSERT_NEAR(y, expf(1.0f), 1e-5);
    ASSERT(stats.n_steps == 10);
    ASSERT(stats.n_rhs == 40);
    return 0;
}

static int test_ho_rk4_and_stm(void) {
    float y[2] = {1.0f, 0.0f};
    float Phi[4];
    float dt;
    size_t i;
    unsigned char storage[2048];
    nw_workspace ws;
    float t = 0.0f;
    const size_t n_steps = 200;

    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    dt = (float)(NW_PI / (double)n_steps);
    ASSERT_EQ_STATUS(nw_ode_rk4_n_f32(ho_rhs_f32, &t, y, 2, dt, n_steps, NULL, &ws, NULL),
                     NW_OK);
    ASSERT_NEAR(t, (float)NW_PI, 1e-4);
    ASSERT_NEAR(y[0], -1.0f, 1e-4);
    ASSERT_NEAR(y[1], 0.0f, 1e-4);

    y[0] = 1.0f;
    y[1] = 0.0f;
    ASSERT_EQ_STATUS(nw_ode_stm_eye_f32(Phi, 2), NW_OK);
    t = 0.0f;
    dt = (float)(NW_PI_2 / 80.0);
    for (i = 0; i < 80; ++i) {
        ASSERT_EQ_STATUS(nw_ode_stm_rk4_f32(ho_rhs_f32, ho_dual_f32, t, dt, y, 2, Phi, NULL, &ws),
                         NW_OK);
        t += dt;
    }
    ASSERT_NEAR(y[0], 0.0f, 2e-4);
    ASSERT_NEAR(y[1], -1.0f, 2e-4);
    /* Φ(π/2) = [[0, 1], [-1, 0]] for y'' = -y. */
    ASSERT_NEAR(Phi[0], 0.0f, 2e-3);
    ASSERT_NEAR(Phi[1], 1.0f, 2e-3);
    ASSERT_NEAR(Phi[2], -1.0f, 2e-3);
    ASSERT_NEAR(Phi[3], 0.0f, 2e-3);
    return 0;
}

static int test_verlet_energy(void) {
    float x = 1.0f, v = 0.0f, a = -1.0f;
    float xe = 1.0f, ve = 0.0f;
    float dt = 0.05f;
    size_t i;
    unsigned char storage[256];
    nw_workspace ws;
    float e_v, e_e;

    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    for (i = 0; i < 200; ++i) {
        ASSERT_EQ_STATUS(nw_ode_velocity_verlet_f32(ho_acc_f32, (float)i * dt, &x, &v, &a, 1, dt,
                                                    NULL, &ws),
                         NW_OK);
        {
            float xold = xe;
            xe += ve * dt;
            ve += -xold * dt;
        }
    }
    e_v = 0.5f * (x * x + v * v);
    e_e = 0.5f * (xe * xe + ve * ve);
    ASSERT_NEAR(e_v, 0.5f, 5e-3);
    ASSERT(e_e > 0.6f);

    {
        float p = 0.0f, q = 1.0f, acc = 2.0f;
        ASSERT_EQ_STATUS(nw_ode_verlet_f32(&p, &q, &acc, 1, 1.0f), NW_OK);
        ASSERT_NEAR(p, 1.0f + 0.5f * 2.0f, 1e-6);
        ASSERT_NEAR(q, 1.0f + 2.0f, 1e-6);
        p = 0.0f;
        q = 1.0f;
        ASSERT_EQ_STATUS(nw_ode_kick_f32(&q, &acc, 1, 1.0f), NW_OK);
        ASSERT_EQ_STATUS(nw_ode_drift_f32(&p, &q, 1, 1.0f), NW_OK);
        ASSERT_NEAR(q, 3.0f, 1e-6);
        ASSERT_NEAR(p, 3.0f, 1e-6);
    }
    {
        float px = 1.0f, pv = 0.0f;
        ASSERT_EQ_STATUS(nw_ode_symplectic_euler_f32(ho_acc_f32, 0.0f, &px, &pv, 1, 0.1f, NULL, &ws),
                         NW_OK);
        ASSERT_NEAR(pv, -0.1f, 1e-6);
        ASSERT_NEAR(px, 0.99f, 1e-5);
    }
    return 0;
}

static int test_rk2_and_euler(void) {
    float y = 1.0f;
    unsigned char storage[256];
    nw_workspace ws;
    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT_EQ_STATUS(nw_ode_euler_f32(exp_rhs_f32, 0.0f, &y, 1, 0.1f, NULL, &ws), NW_OK);
    ASSERT_NEAR(y, 1.1f, 1e-6);
    y = 1.0f;
    ASSERT_EQ_STATUS(nw_ode_rk2_f32(exp_rhs_f32, 0.0f, &y, 1, 0.1f, NULL, &ws), NW_OK);
    ASSERT_NEAR(y, 1.105f, 1e-5);
    return 0;
}

static int test_f64_parity(void) {
    double y = 1.0;
    double ho[2] = {1.0, 0.0};
    double Phi[4];
    double t = 0.0, dt;
    size_t i;
    unsigned char storage[4096];
    nw_workspace ws;

    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT_EQ_STATUS(nw_ode_rk4_f64(exp_rhs_f64, 0.0, &y, 1, 0.1, NULL, &ws), NW_OK);
    ASSERT_NEAR(y, 1.0 + 0.1 / 6.0 * (1.0 + 2.0 * 1.05 + 2.0 * 1.0525 + 1.10525), 1e-15);

    ASSERT_EQ_STATUS(nw_ode_stm_eye_f64(Phi, 2), NW_OK);
    dt = NW_PI_2 / 80.0;
    for (i = 0; i < 80; ++i) {
        ASSERT_EQ_STATUS(nw_ode_stm_rk4_f64(ho_rhs_f64, ho_dual_f64, t, dt, ho, 2, Phi, NULL, &ws),
                         NW_OK);
        t += dt;
    }
    ASSERT_NEAR(ho[0], 0.0, 1e-8);
    ASSERT_NEAR(ho[1], -1.0, 1e-8);
    ASSERT_NEAR(Phi[1], 1.0, 1e-6);
    ASSERT_NEAR(Phi[2], -1.0, 1e-6);
    return 0;
}

int test_ode(void) {
    if (test_rk4_exp()) {
        return 1;
    }
    if (test_ho_rk4_and_stm()) {
        return 1;
    }
    if (test_verlet_energy()) {
        return 1;
    }
    if (test_rk2_and_euler()) {
        return 1;
    }
    if (test_f64_parity()) {
        return 1;
    }
    printf("PASS test_ode\n");
    return 0;
}
