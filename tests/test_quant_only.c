/* Include only quant.h — no umbrella. */
#include "numberwang/quant.h"
#include <stdio.h>

int main(void) {
    nw_i8 q[4] = {1, -2, 3, -4};
    float x[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    nw_cvec_i8 cq;
    nw_cvec_f32 cx;
    float out = 99.0f;
    if (nw_cvec_i8_from_span(&cq, q, 4) != NW_OK) {
        return 1;
    }
    if (nw_cvec_f32_from_span(&cx, x, 4) != NW_OK) {
        return 1;
    }
    if (nw_dot_i8_f32(cq, cx, 0.5f, &out) != NW_OK) {
        return 1;
    }
    if (out != 0.5f * (1.0f - 2.0f + 3.0f - 4.0f)) {
        return 1;
    }
    {
        uint8_t nib = 0x07u;
        if (nw_i4_get(&nib, 0) != 7) {
            return 1;
        }
    }
    puts("PASS test_quant_only");
    return 0;
}
