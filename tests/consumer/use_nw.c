#include "numberwang/numberwang.h"
#include <stdio.h>

int main(void) {
    float buf[4] = {4.0f, 1.0f, 1.0f, 3.0f};
    nw_mat_f32 a;
    nw_backend_info info = nw_backend_active_info();
    if (info.abi_version != NW_BACKEND_ABI_VERSION) {
        return 1;
    }
    if (nw_mat_f32_from_rowmajor(&a, buf, 2, 2) != NW_OK) {
        return 1;
    }
    if (nw_chol_factor_f32(NW_UPLO_LOWER, nw_mat_f32_as_const(a), a) != NW_OK) {
        return 1;
    }
    puts("PASS consumer find_package");
    return 0;
}
