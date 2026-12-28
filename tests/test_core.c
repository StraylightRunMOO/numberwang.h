#include "numberwang/numberwang.h"
#include "test_common.h"

int test_core(void) {
    size_t z;
    ptrdiff_t p;

    ASSERT_EQ_STATUS(nw_mul_size(3, 7, &z), NW_OK);
    ASSERT(z == 21);
    ASSERT_EQ_STATUS(nw_mul_size(0, SIZE_MAX, &z), NW_OK);
    ASSERT(z == 0);
    ASSERT_EQ_STATUS(nw_mul_size(SIZE_MAX, 2, &z), NW_OVERFLOW);
    ASSERT_EQ_STATUS(nw_mul_size(2, SIZE_MAX, &z), NW_OVERFLOW);
    ASSERT_EQ_STATUS(nw_mul_size(1, 1, NULL), NW_INVALID_ARGUMENT);

    ASSERT_EQ_STATUS(nw_add_size(3, 7, &z), NW_OK);
    ASSERT(z == 10);
    ASSERT_EQ_STATUS(nw_add_size(SIZE_MAX, 1, &z), NW_OVERFLOW);
    ASSERT_EQ_STATUS(nw_add_size(SIZE_MAX, 0, &z), NW_OK);
    ASSERT(z == SIZE_MAX);

    ASSERT_EQ_STATUS(nw_size_to_ptrdiff(16, &p), NW_OK);
    ASSERT(p == 16);
    ASSERT_EQ_STATUS(nw_size_to_ptrdiff((size_t)PTRDIFF_MAX, &p), NW_OK);

    ASSERT(nw_is_pow2_size(1));
    ASSERT(nw_is_pow2_size(32));
    ASSERT(!nw_is_pow2_size(0));
    ASSERT(!nw_is_pow2_size(3));

    ASSERT_EQ_STATUS(nw_align_up_size(1, 8, &z), NW_OK);
    ASSERT(z == 8);
    ASSERT_EQ_STATUS(nw_align_up_size(8, 8, &z), NW_OK);
    ASSERT(z == 8);
    ASSERT_EQ_STATUS(nw_align_up_size(0, 8, &z), NW_OK);
    ASSERT(z == 0);
    ASSERT_EQ_STATUS(nw_align_up_size(1, 3, &z), NW_INVALID_ARGUMENT);

    ASSERT(nw_gcd_size(12, 8) == 4);
    ASSERT(nw_gcd_size(7, 0) == 7);

    ASSERT_EQ_STATUS(nw_span_contains(10, 0, 4, 2), NW_OK); /* last 6 */
    ASSERT_EQ_STATUS(nw_span_contains(6, 0, 4, 2), NW_INVALID_ARGUMENT); /* last 6 */
    ASSERT_EQ_STATUS(nw_span_contains(10, 0, 0, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_span_contains(10, 0, 3, -1), NW_UNSUPPORTED);
    ASSERT_EQ_STATUS(nw_span_contains(10, 10, 1, 1), NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_span_contains(10, 10, 0, 1), NW_OK);

    ASSERT_EQ_STATUS(nw_span_mat(6, 0, 2, 3, 3, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_span_mat(5, 0, 2, 3, 3, 1), NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_span_mat(10, 0, 2, 2, 8, 1), NW_OK); /* last 9 */
    ASSERT_EQ_STATUS(nw_span_mat(9, 0, 2, 2, 8, 1), NW_INVALID_ARGUMENT);

    ASSERT_EQ_STATUS(nw_writable_vec_ok(4, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_writable_vec_ok(4, 0), NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_writable_vec_ok(1, 0), NW_OK);
    ASSERT_EQ_STATUS(nw_writable_vec_ok(4, -1), NW_UNSUPPORTED);

    ASSERT_EQ_STATUS(nw_writable_mat_ok(2, 3, 3, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_writable_mat_ok(2, 2, 2, 2), NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_writable_mat_ok(3, 3, 1, 3), NW_OK); /* col-major */
    ASSERT_EQ_STATUS(nw_writable_mat_ok(2, 2, 0, 1), NW_INVALID_ARGUMENT);

    ASSERT(sizeof(nw_c32) == 8);
    ASSERT(sizeof(nw_c64) == 16);

    printf("PASS test_core\n");
    return 0;
}
