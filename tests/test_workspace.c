#include "numberwang/numberwang.h"
#include "test_common.h"

int test_workspace(void) {
    unsigned char storage[256] NW_ALIGNED(32);
    nw_workspace ws;
    size_t bytes;
    size_t need_align;
    size_t mark;
    void *p;
    void *q;
    float *f;

    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT_EQ_STATUS(nw_workspace_alloc(&ws, 16, 8, &p), NW_OK);
    ASSERT(p != NULL);
    ASSERT(((uintptr_t)p % 8) == 0);
    mark = nw_workspace_mark(&ws);
    ASSERT(mark >= 16);
    ASSERT_EQ_STATUS(nw_workspace_alloc(&ws, 24, 16, &q), NW_OK);
    ASSERT(((uintptr_t)q % 16) == 0);
    ASSERT_EQ_STATUS(nw_workspace_rewind(&ws, mark), NW_OK);
    ASSERT(nw_workspace_mark(&ws) == mark);
    ASSERT_EQ_STATUS(nw_workspace_alloc(&ws, 24, 16, &q), NW_OK);

    nw_workspace_reset(&ws);
    ASSERT_EQ_STATUS(nw_workspace_alloc(&ws, sizeof(storage) + 1, 1, &p),
                     NW_INSUFFICIENT_WORKSPACE);

    ASSERT_EQ_STATUS(nw_workspace_init(&ws, NULL, 0, 32), NW_OK);
    ASSERT_EQ_STATUS(nw_workspace_alloc(&ws, 1, 1, &p), NW_INSUFFICIENT_WORKSPACE);

    ASSERT_EQ_STATUS(nw_workspace_init(&ws, NULL, 16, 32), NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, 256, 3), NW_INVALID_ARGUMENT);

    bytes = 0;
    need_align = 1;
    ASSERT_EQ_STATUS(nw_workspace_reserve(&bytes, &need_align, 100, 32), NW_OK);
    ASSERT(bytes == 100);
    ASSERT(need_align == 32);
    ASSERT_EQ_STATUS(nw_workspace_reserve(&bytes, &need_align, 8, 16), NW_OK);
    ASSERT(bytes == 112 + 8); /* 100 aligned up to 16 is 112 */
    ASSERT(need_align == 32);

    bytes = SIZE_MAX - 4;
    need_align = 1;
    ASSERT_EQ_STATUS(nw_workspace_reserve(&bytes, &need_align, 16, 8), NW_OVERFLOW);

    ASSERT_EQ_STATUS(nw_workspace_init(&ws, storage, sizeof(storage), 32), NW_OK);
    ASSERT_EQ_STATUS(nw_workspace_alloc(&ws, 0, 8, &p), NW_OK);
    ASSERT(p == NULL);

    ASSERT_EQ_STATUS(nw_workspace_alloc(&ws, 4 * sizeof(float), 32, (void **)&f), NW_OK);
    ASSERT(f != NULL);
    f[0] = 1.0f;

    printf("PASS test_workspace\n");
    return 0;
}
