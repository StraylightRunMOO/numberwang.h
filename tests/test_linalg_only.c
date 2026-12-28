/* Include only linalg.h — no umbrella. */
#include "numberwang/linalg.h"
#include <stdio.h>
#include <math.h>

int main(void) {
    float A[4] = {4.0f, 1.0f, 1.0f, 3.0f};
    float b[2] = {1.0f, 2.0f};
    nw_mat_f32 a, bm;
    if (nw_mat_f32_from_rowmajor(&a, A, 2, 2) != NW_OK) {
        return 1;
    }
    if (nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(a), a) != NW_OK) {
        return 1;
    }
    if (fabsf(A[0] - 2.0f) > 1e-5f) {
        return 1;
    }
    if (nw_mat_f32_from_colmajor(&bm, b, 2, 1) != NW_OK) {
        return 1;
    }
    if (nw_chol_solve_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(a), bm) != NW_OK) {
        return 1;
    }
    if (!isfinite(b[0]) || !isfinite(b[1])) {
        return 1;
    }
    puts("PASS test_linalg_only");
    return 0;
}
