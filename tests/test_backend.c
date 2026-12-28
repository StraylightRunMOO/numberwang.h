#include "numberwang/numberwang.h"
#include "test_common.h"

int test_backend(void) {
    nw_backend_info info = nw_backend_scalar_info();
    ASSERT(info.abi_version == NW_BACKEND_ABI_VERSION);
    ASSERT(info.struct_size == (uint32_t)sizeof(nw_backend_info));
    ASSERT(info.kind == (uint32_t)NW_BACKEND_SCALAR);
    ASSERT((info.caps & NW_CAP_F32) != 0);
    ASSERT((info.caps & NW_CAP_F64) != 0);
    ASSERT((info.caps & NW_CAP_F16) != 0);
    ASSERT((info.caps & NW_CAP_BF16) != 0);
    ASSERT((info.caps & NW_CAP_I8) != 0);
    ASSERT((info.caps & NW_CAP_I4) != 0);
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
    ASSERT((info.caps & NW_CAP_ISA) == 0);
    ASSERT((info.caps & NW_CAP_CBLAS) == 0);
    ASSERT((info.caps & NW_CAP_CUDA) == 0);
    ASSERT((info.caps & NW_CAP_LAPACK) == 0);

    {
        nw_backend_info active = nw_backend_active_info();
        ASSERT(active.abi_version == NW_BACKEND_ABI_VERSION);
        ASSERT((active.caps & NW_CAP_BLAS3) != 0);
#if NW_HAS_NEON || NW_HAS_AVX512 || NW_HAS_AVX2
        ASSERT((active.caps & NW_CAP_ISA) != 0);
#endif
#ifdef NW_HAVE_CBLAS
        ASSERT((active.caps & NW_CAP_CBLAS) != 0);
        ASSERT(active.kind == (uint32_t)NW_BACKEND_CBLAS);
#elif NW_HAS_NEON || NW_HAS_AVX512 || NW_HAS_AVX2
        ASSERT(active.kind == (uint32_t)NW_BACKEND_ISA);
#else
        ASSERT(active.kind == (uint32_t)NW_BACKEND_SCALAR);
#endif
        ASSERT((active.caps & NW_CAP_CUDA) == 0);
#ifdef NW_HAVE_LAPACK
        ASSERT((active.caps & NW_CAP_LAPACK) != 0);
#else
        ASSERT((active.caps & NW_CAP_LAPACK) == 0);
#endif
    }
    printf("PASS test_backend\n");
    return 0;
}
