#define NW_IMPLEMENTATION
#include "numberwang/numberwang.h"
#include <stdio.h>

static nw_status exp_rhs(float t, const float *y, size_t n, float *dydt, void *ud) {
    (void)t;
    (void)ud;
    if (n != 1 || !y || !dydt) {
        return NW_INVALID_ARGUMENT;
    }
    dydt[0] = y[0];
    return NW_OK;
}

static nw_status quad_fg(const float *theta, size_t n, float *f, float *g, void *ud) {
    (void)ud;
    if (n != 2 || !theta || !f || !g) {
        return NW_INVALID_ARGUMENT;
    }
    g[0] = theta[0] - 1.0f;
    g[1] = theta[1] + 2.0f;
    *f = 0.5f * g[0] * g[0] + 0.5f * g[1] * g[1];
    return NW_OK;
}

int main(void) {
    float buf[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    float x[3] = {1.0f, 1.0f, 1.0f};
    float y[2];
    nw_mat_f32 a, at;
    nw_vec_f32 col, vx, vy;
    nw_status st;
    nw_backend_info info = nw_backend_scalar_info();

    st = nw_mat_f32_from_rowmajor(&a, buf, 2, 3);
    if (st != NW_THATS_NUMBERWANG) {
        fprintf(stderr, "view failed: %s\n", nw_status_string(st));
        return 1;
    }
    (void)nw_mat_f32_transpose(&a, &at);
    (void)nw_mat_f32_col(&a, 1, &col);
    (void)nw_vec_f32_from_span(&vx, x, 3);
    (void)nw_vec_f32_from_span(&vy, y, 2);
    st = nw_gemv_f32(NW_NO_TRANS, 1.0f, nw_mat_f32_as_const(a),
                     nw_vec_f32_as_const(vx), 0.0f, vy);
    if (st != NW_OK) {
        fprintf(stderr, "gemv failed: %s\n", nw_status_string(st));
        return 1;
    }
    printf("that's numberwang: A(1,2)=%.1f  A^T rs=%td  col1[0]=%.1f  Ax=[%.1f %.1f]\n",
           (double)nw_mat_f32_get(&a, 1, 2), at.rs, (double)nw_vec_f32_get(&col, 0),
           (double)y[0], (double)y[1]);

    {
        float S[4] = {4.0f, 1.0f, 1.0f, 3.0f};
        float rhs[2] = {1.0f, 2.0f};
        nw_mat_f32 spd, bx;
        st = nw_mat_f32_from_rowmajor(&spd, S, 2, 2);
        if (st == NW_OK) {
            st = nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(spd), spd);
        }
        if (st == NW_OK) {
            st = nw_mat_f32_from_colmajor(&bx, rhs, 2, 1);
        }
        if (st == NW_OK) {
            st = nw_chol_solve_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(spd), bx);
        }
        if (st != NW_OK) {
            fprintf(stderr, "chol failed: %s\n", nw_status_string(st));
            return 1;
        }
        printf("chol solve x=[%.4f %.4f]\n", (double)rhs[0], (double)rhs[1]);
    }
    {
        nw_quat_f32 q;
        nw_vec3_f32 r;
        st = nw_quat_f32_from_axis_angle(nw_vec3_f32_new(0, 1, 0), (float)NW_PI_2, &q);
        if (st != NW_OK) {
            fprintf(stderr, "quat failed: %s\n", nw_status_string(st));
            return 1;
        }
        r = nw_quat_f32_rotate(q, nw_vec3_f32_new(1, 0, 0));
        printf("quat +90 y: (1,0,0)->(%.1f %.1f %.1f)\n",
               (double)r.x, (double)r.y, (double)r.z);
    }
    {
        nw_dual_f32 d = nw_dual_f32_sq(nw_dual_f32_var(3.0f));
        printf("dual x^2 at 3: r=%.1f e=%.1f\n", (double)d.r, (double)d.e);
    }
    {
        float yexp = 1.0f;
        unsigned char storage[256];
        nw_workspace ws;
        st = nw_workspace_init(&ws, storage, sizeof(storage), 32);
        if (st == NW_OK) {
            st = nw_ode_rk4_f32(exp_rhs, 0.0f, &yexp, 1, 0.1f, NULL, &ws);
        }
        if (st != NW_OK) {
            fprintf(stderr, "rk4 failed: %s\n", nw_status_string(st));
            return 1;
        }
        printf("rk4 y'=y dt=0.1: y=%.6f\n", (double)yexp);
    }
    {
        float N[4] = {0.0f, 0.0f, 1.0f, 0.0f};
        float F[4];
        float S[4] = {4.0f, 1.0f, 1.0f, 3.0f};
        float b[2] = {1.0f, 2.0f};
        float xcg[2] = {0.0f, 0.0f};
        unsigned char storage[4096];
        nw_workspace ws;
        nw_mat_f32 nm, fm, sm;
        st = nw_workspace_init(&ws, storage, sizeof(storage), 32);
        if (st == NW_OK) {
            st = nw_mat_f32_from_colmajor(&nm, N, 2, 2);
        }
        if (st == NW_OK) {
            st = nw_mat_f32_from_colmajor(&fm, F, 2, 2);
        }
        if (st == NW_OK) {
            st = nw_expm_f32(nw_mat_f32_as_const(nm), fm, &ws);
        }
        if (st != NW_OK) {
            fprintf(stderr, "expm failed: %s\n", nw_status_string(st));
            return 1;
        }
        printf("expm nilpotent: [[%.1f %.1f] [%.1f %.1f]]\n",
               (double)F[0], (double)F[2], (double)F[1], (double)F[3]);
        st = nw_mat_f32_from_rowmajor(&sm, S, 2, 2);
        if (st == NW_OK) {
            st = nw_cg_mat_f32(nw_mat_f32_as_const(sm), b, xcg, 2, 1e-6f, 8, &ws, NULL);
        }
        if (st != NW_OK) {
            fprintf(stderr, "cg failed: %s\n", nw_status_string(st));
            return 1;
        }
        printf("cg spd x=[%.4f %.4f]\n", (double)xcg[0], (double)xcg[1]);
    }
    {
        float theta[2] = {0.0f, 0.0f};
        unsigned char storage[1024];
        nw_workspace ws;
        nw_optim_gd_cfg_f32 cfg;
        cfg.lr = 0.2f;
        cfg.tol = 1e-5f;
        cfg.max_iter = 80;
        st = nw_workspace_init(&ws, storage, sizeof(storage), 32);
        if (st == NW_OK) {
            st = nw_optim_gd_f32(quad_fg, theta, 2, &cfg, NULL, &ws, NULL);
        }
        if (st != NW_OK) {
            fprintf(stderr, "gd failed: %s\n", nw_status_string(st));
            return 1;
        }
        printf("gd quad theta=[%.4f %.4f]\n", (double)theta[0], (double)theta[1]);
    }
    printf("backend kind=%u caps=0x%x\n", info.kind, info.caps);
    return 0;
}
