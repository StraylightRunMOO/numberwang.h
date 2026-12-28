/* Include only optim.h — no umbrella. */
#include "numberwang/optim.h"
#include <stdio.h>
#include <math.h>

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
    float theta[2] = {0.0f, 0.0f};
    unsigned char storage[1024];
    nw_workspace ws;
    nw_optim_gd_cfg_f32 cfg;
    cfg.lr = 0.2f;
    cfg.tol = 1e-5f;
    cfg.max_iter = 80;
    if (nw_workspace_init(&ws, storage, sizeof(storage), 32) != NW_OK) {
        return 1;
    }
    if (nw_optim_gd_f32(quad_fg, theta, 2, &cfg, NULL, &ws, NULL) != NW_OK) {
        return 1;
    }
    if (fabsf(theta[0] - 1.0f) > 1e-3f || fabsf(theta[1] + 2.0f) > 1e-3f) {
        return 1;
    }
    puts("PASS test_optim_only");
    return 0;
}
