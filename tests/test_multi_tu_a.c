#define NW_IMPLEMENTATION
#include "numberwang/numberwang.h"
#include <stdio.h>

int nw_multi_tu_touch(void);

int main(void) {
    if (nw_multi_tu_touch() != 0) {
        return 1;
    }
    if (NW_VERSION_MAJOR != 0) {
        return 1;
    }
    puts("PASS test_multi_tu");
    return 0;
}
