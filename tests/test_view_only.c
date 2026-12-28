/* Include only view.h — no umbrella. */
#include "numberwang/view.h"
#include <stdio.h>

int main(void) {
    float buf[6] = {1, 2, 3, 4, 5, 6};
    nw_mat_f32 a;
    if (nw_mat_f32_from_rowmajor(&a, buf, 2, 3) != NW_OK) {
        return 1;
    }
    if (nw_mat_f32_get(&a, 1, 2) != 6.0f) {
        return 1;
    }
    {
        nw_f16 hbuf[2] = {0x3c00u, 0x4000u};
        nw_vec_f16 v;
        if (nw_vec_f16_from_span(&v, hbuf, 2) != NW_OK) {
            return 1;
        }
        if (nw_vec_f16_get(&v, 1) != 0x4000u) {
            return 1;
        }
    }
    puts("PASS test_view_only");
    return 0;
}
