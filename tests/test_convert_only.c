/* Include only convert.h — no umbrella. */
#include "numberwang/convert.h"
#include <stdio.h>

int main(void) {
    nw_f16 h[4];
    float f[4];
    nw_cvec_f16 cx;
    nw_vec_f32 y;
    h[0] = nw_f16_from_f32(1.0f);
    h[1] = nw_f16_from_f32(2.0f);
    h[2] = nw_f16_from_f32(3.0f);
    h[3] = nw_f16_from_f32(4.0f);
    if (nw_cvec_f16_from_span(&cx, h, 4) != NW_OK) {
        return 1;
    }
    if (nw_vec_f32_from_span(&y, f, 4) != NW_OK) {
        return 1;
    }
    if (nw_convert_f16_to_f32(cx, y) != NW_OK) {
        return 1;
    }
    if (f[0] != 1.0f || f[3] != 4.0f) {
        return 1;
    }
    if (nw_f32_from_bf16(nw_bf16_from_f32(-0.0f)) != 0.0f) {
        return 1;
    }
    puts("PASS test_convert_only");
    return 0;
}
