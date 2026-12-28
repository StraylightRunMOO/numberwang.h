/* Include only funm.h — no umbrella. */
#include "numberwang/funm.h"
#include <stdio.h>
#include <math.h>

int main(void) {
    float A[1] = {1.0f};
    float F[1] = {0.0f};
    unsigned char storage[2048];
    nw_workspace ws;
    nw_mat_f32 a, f;
    if (nw_workspace_init(&ws, storage, sizeof(storage), 32) != NW_OK) {
        return 1;
    }
    if (nw_mat_f32_from_colmajor(&a, A, 1, 1) != NW_OK) {
        return 1;
    }
    if (nw_mat_f32_from_colmajor(&f, F, 1, 1) != NW_OK) {
        return 1;
    }
    if (nw_expm_f32(nw_mat_f32_as_const(a), f, &ws) != NW_OK) {
        return 1;
    }
    if (fabsf(F[0] - expf(1.0f)) > 1e-5f) {
        return 1;
    }
    puts("PASS test_funm_only");
    return 0;
}
