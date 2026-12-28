#include "numberwang/numberwang.h"
#include "test_common.h"

int test_backend(void) {
    nw_backend_info info = nw_backend_scalar_info();
    ASSERT(info.abi_version == NW_BACKEND_ABI_VERSION);
    ASSERT(info.struct_size == (uint32_t)sizeof(nw_backend_info));
    ASSERT(info.kind == (uint32_t)NW_BACKEND_SCALAR);
    ASSERT((info.caps & NW_CAP_F32) != 0);
    ASSERT((info.caps & NW_CAP_F64) != 0);
    ASSERT((info.caps & NW_CAP_BLAS1) != 0);
    ASSERT((info.caps & NW_CAP_BLAS2) != 0);
    ASSERT((info.caps & NW_CAP_BLAS3) != 0);
    ASSERT((info.caps & NW_CAP_FACTOR) != 0);
    ASSERT((info.caps & NW_CAP_GEOM) != 0);
    ASSERT((info.caps & NW_CAP_AD) != 0);
    ASSERT((info.caps & NW_CAP_ODE) != 0);
    ASSERT((info.caps & NW_CAP_FUNM) != 0);
    ASSERT((info.caps & NW_CAP_KRYLOV) != 0);
    ASSERT((info.caps & NW_CAP_OPTIM) != 0);
    printf("PASS test_backend\n");
    return 0;
}
