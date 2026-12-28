/* Include only geom.h — no umbrella. */
#include "numberwang/geom.h"
#include <stdio.h>
#include <math.h>

int main(void) {
    nw_quat_f32 q;
    nw_vec3_f32 r;
    if (nw_quat_f32_from_axis_angle(nw_vec3_f32_new(0, 1, 0), (float)NW_PI_2, &q) != NW_OK) {
        return 1;
    }
    r = nw_quat_f32_rotate(q, nw_vec3_f32_new(1, 0, 0));
    if (fabsf(r.x) > 1e-5f || fabsf(r.y) > 1e-5f || fabsf(r.z + 1.0f) > 1e-5f) {
        return 1;
    }
    if (!nw_quat_f32_same_rotation(q, nw_quat_f32_neg(q), 1e-6f)) {
        return 1;
    }
    puts("PASS test_geom_only");
    return 0;
}
