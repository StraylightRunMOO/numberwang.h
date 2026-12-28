/* Include only blas.h — no umbrella. */
#include "numberwang/blas.h"
#include <stdio.h>
#include <math.h>

int main(void) {
    float A[6] = {1, 2, 3, 4, 5, 6};
    float x[3] = {1, 1, 1};
    float y[2];
    nw_mat_f32 a;
    nw_vec_f32 vx, vy;
    if (nw_mat_f32_from_rowmajor(&a, A, 2, 3) != NW_OK) {
        return 1;
    }
    if (nw_vec_f32_from_span(&vx, x, 3) != NW_OK) {
        return 1;
    }
    if (nw_vec_f32_from_span(&vy, y, 2) != NW_OK) {
        return 1;
    }
    y[0] = NAN;
    y[1] = NAN;
    if (nw_gemv_f32(NW_NO_TRANS, 1.0f, nw_mat_f32_as_const(a),
                    nw_vec_f32_as_const(vx), 0.0f, vy) != NW_OK) {
        return 1;
    }
    if (y[0] != 6.0f || y[1] != 15.0f) {
        return 1;
    }
    {
        nw_workspace_need need;
        nw_cmat_f32 packed;
        if (nw_pack_mat_work_f32(2, 3, &need) != NW_OK || need.bytes < 6 * sizeof(float)) {
            return 1;
        }
        if (nw_pack_mat_f32(nw_mat_f32_as_const(a), 0, NULL, &packed) != NW_OK) {
            return 1;
        }
        if (packed.data != a.data) {
            return 1;
        }
        if (nw_pack_mat_into_f32(nw_mat_f32_as_const(a), 0, NULL, 0, &packed) != NW_OK) {
            return 1;
        }
        if (packed.data != a.data) {
            return 1;
        }
        if (nw_gemv_packed_f32(NW_NO_TRANS, 1.0f, nw_mat_f32_as_const(a),
                               nw_vec_f32_as_const(vx), 0.0f, vy, NULL) != NW_OK) {
            return 1;
        }
        if (y[0] != 6.0f || y[1] != 15.0f) {
            return 1;
        }
    }
    puts("PASS test_blas_only");
    return 0;
}
