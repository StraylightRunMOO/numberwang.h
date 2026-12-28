#include "numberwang/view.h"

int nw_multi_tu_touch(void) {
    float x[2] = {1.0f, 2.0f};
    nw_vec_f32 v;
    if (nw_vec_f32_from_span(&v, x, 2) != NW_OK) {
        return 1;
    }
    return nw_vec_f32_get(&v, 1) == 2.0f ? 0 : 1;
}
