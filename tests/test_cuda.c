#include "numberwang/numberwang.h"
#include "numberwang/cuda.h"
#include "test_common.h"

int test_cuda(void) {
    nw_backend_info info = nw_cuda_backend_info();
    nw_cuda_ctx *ctx = NULL;
    void *p = (void *)(uintptr_t)1;
    nw_vec_f32 y;
    nw_cvec_f32 x;
    float xb = 0.0f, yb = 0.0f;

    ASSERT(info.kind == (uint32_t)NW_BACKEND_CUDA);
    ASSERT(info.caps == 0u);
    ASSERT(nw_cuda_available() == 0);
    ASSERT_EQ_STATUS(nw_cuda_ctx_init(&ctx, NULL), NW_UNSUPPORTED);
    ASSERT_EQ_STATUS(nw_cuda_malloc(&p, 16), NW_UNSUPPORTED);
    ASSERT_EQ_STATUS(nw_cuda_query_device(NULL), NW_UNSUPPORTED);
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, &yb, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&x, &xb, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_cuda_axpy_f32(NULL, 1.0f, x, y), NW_UNSUPPORTED);
    ASSERT(nw_cuda_potrf_status(0) == NW_OK);
    ASSERT(nw_cuda_potrf_status(1) == NW_NOT_POSITIVE_DEFINITE);
    ASSERT(nw_cuda_potrf_status(-1) == NW_INVALID_ARGUMENT);
    printf("PASS test_cuda\n");
    return 0;
}
