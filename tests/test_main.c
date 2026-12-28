#define NW_IMPLEMENTATION
#include "numberwang/numberwang.h"
#include "test_common.h"

int main(void) {
    int rc = 0;
    rc |= test_status();
    rc |= test_core();
    rc |= test_view();
    rc |= test_convert();
    rc |= test_quant();
    rc |= test_workspace();
    rc |= test_backend();
    rc |= test_blas();
    rc |= test_linalg();
    rc |= test_geom();
    rc |= test_ad();
    rc |= test_ode();
    rc |= test_funm();
    rc |= test_krylov();
    rc |= test_optim();
    rc |= test_isa();
    rc |= test_cuda();
    if (rc == 0) {
        printf("all tests passed\n");
    }
    return rc;
}
