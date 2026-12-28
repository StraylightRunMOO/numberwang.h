/* Include only krylov.h — no umbrella. */
#include "numberwang/krylov.h"
#include <stdio.h>
#include <math.h>

int main(void) {
    float S[4] = {4.0f, 1.0f, 1.0f, 3.0f};
    float b[2] = {1.0f, 2.0f};
    float x[2] = {0.0f, 0.0f};
    unsigned char storage[2048];
    nw_workspace ws;
    nw_mat_f32 a;
    if (nw_workspace_init(&ws, storage, sizeof(storage), 32) != NW_OK) {
        return 1;
    }
    if (nw_mat_f32_from_rowmajor(&a, S, 2, 2) != NW_OK) {
        return 1;
    }
    if (nw_cg_mat_f32(nw_mat_f32_as_const(a), b, x, 2, 1e-6f, 8, &ws, NULL) != NW_OK) {
        return 1;
    }
    if (fabsf(x[0] - (1.0f / 11.0f)) > 1e-5f || fabsf(x[1] - (7.0f / 11.0f)) > 1e-5f) {
        return 1;
    }
    puts("PASS test_krylov_only");
    return 0;
}
