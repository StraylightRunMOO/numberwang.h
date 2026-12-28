/* Include only ad.h — no umbrella. */
#include "numberwang/ad.h"
#include <stdio.h>
#include <math.h>

int main(void) {
    nw_dual_f32 d;
    nw_status st;
    nw_dual_f32 s;
    d = nw_dual_f32_sq(nw_dual_f32_var(3.0f));
    if (fabsf(d.r - 9.0f) > 1e-6f || fabsf(d.e - 6.0f) > 1e-6f) {
        return 1;
    }
    st = nw_dual_f32_sqrt(nw_dual_f32_make(-1.0f, 0.0f), &s);
    if (st != NW_INVALID_ARGUMENT) {
        return 1;
    }
    st = nw_dual_f32_inv(nw_dual_f32_zero(), &s);
    if (st != NW_NONFINITE) {
        return 1;
    }
    puts("PASS test_ad_only");
    return 0;
}
