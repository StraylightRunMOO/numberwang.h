#define NW_IMPLEMENTATION
#include "numberwang/numberwang.h"
#include <stdio.h>

int main(void) {
    float buf[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    nw_mat_f32 a, at;
    nw_vec_f32 col;
    nw_status st;
    nw_backend_info info = nw_backend_scalar_info();

    st = nw_mat_f32_from_rowmajor(&a, buf, 2, 3);
    if (st != NW_THATS_NUMBERWANG) {
        fprintf(stderr, "view failed: %s\n", nw_status_string(st));
        return 1;
    }
    (void)nw_mat_f32_transpose(&a, &at);
    (void)nw_mat_f32_col(&a, 1, &col);
    printf("that's numberwang: A(1,2)=%.1f  A^T rs=%td  col1[0]=%.1f\n",
           (double)nw_mat_f32_get(&a, 1, 2), at.rs, (double)nw_vec_f32_get(&col, 0));
    printf("backend kind=%u caps=0x%x\n", info.kind, info.caps);
    return 0;
}
