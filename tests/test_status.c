#include "numberwang/numberwang.h"
#include "test_common.h"

int test_status(void) {
    ASSERT(NW_OK == 0);
    ASSERT(NW_THATS_NUMBERWANG == NW_OK);
    ASSERT(nw_status_is_ok(NW_OK));
    ASSERT(!nw_status_is_ok(NW_INVALID_ARGUMENT));
    ASSERT(strcmp(nw_status_string(NW_OK), "NW_OK") == 0);
    ASSERT(strcmp(nw_status_string(NW_NOT_POSITIVE_DEFINITE),
                  "NW_NOT_POSITIVE_DEFINITE") == 0);
    ASSERT(strcmp(nw_status_string(NW_RANK_DEFICIENT), "NW_RANK_DEFICIENT") == 0);
    ASSERT(strcmp(nw_status_string(NW_NO_CONVERGENCE), "NW_NO_CONVERGENCE") == 0);
    printf("PASS test_status\n");
    return 0;
}
