/*
 * Remaining catalog regressions (R09 and later owners). Implemented
 * R01–R08 / R10–R14 live in unit tests. This binary is expected to fail
 * (CTest WILL_FAIL) until the leftover items land.
 */
#include "numberwang/numberwang.h"
#include <stdio.h>

static void fixture_r01(void) {
    /* In-place Cholesky must read A before writing L. */
    float A[4] = {4.0f, 1.0f, 1.0f, 3.0f};
    nw_mat_f32 a;
    (void)nw_mat_f32_from_rowmajor(&a, A, 2, 2);
}

static void fixture_r02(void) {
    float A[6] = {1, 2, 3, 4, 5, 6};
    nw_mat_f32 a, at;
    (void)nw_mat_f32_from_rowmajor(&a, A, 2, 3);
    (void)nw_mat_f32_transpose(&a, &at);
}

int main(void) {
    fixture_r01();
    fixture_r02();
    fputs("numberwang pending regressions R01-R14 (see docs/regressions.md)\n", stderr);
    return 1;
}
