/* Include only ode.h — no umbrella. */
#include "numberwang/ode.h"
#include <stdio.h>
#include <math.h>

static nw_status exp_rhs(float t, const float *y, size_t n, float *dydt, void *ud) {
    (void)t;
    (void)ud;
    if (n != 1 || !y || !dydt) {
        return NW_INVALID_ARGUMENT;
    }
    dydt[0] = y[0];
    return NW_OK;
}

int main(void) {
    float y = 1.0f;
    unsigned char storage[256];
    nw_workspace ws;
    if (nw_workspace_init(&ws, storage, sizeof(storage), 32) != NW_OK) {
        return 1;
    }
    if (nw_ode_rk4_f32(exp_rhs, 0.0f, &y, 1, 0.1f, NULL, &ws) != NW_OK) {
        return 1;
    }
    if (fabsf(y - 1.105170918f) > 1e-5f) {
        return 1;
    }
    puts("PASS test_ode_only");
    return 0;
}
