#include "numberwang/numberwang.h"
#include "test_common.h"

static int f16_finite(nw_f16 h) {
    return !nw_f16_isnan(h) && !nw_f16_isinf(h);
}

int test_convert(void) {
    uint32_t bits;
    nw_f16 h;
    nw_bf16 b;
    float x;
    float y;
    uint32_t xu;

    ASSERT(sizeof(nw_f16) == 2);
    ASSERT(sizeof(nw_bf16) == 2);
    ASSERT(nw_f16_from_f32(0.0f) == 0x0000u);
    ASSERT(nw_f16_from_f32(-0.0f) == 0x8000u);
    ASSERT(nw_f16_from_f32(1.0f) == 0x3c00u);
    ASSERT(nw_f16_from_f32(-2.0f) == 0xc000u);
    ASSERT(nw_f16_from_f32(65504.0f) == 0x7bffu);
    ASSERT(nw_f16_isinf(nw_f16_from_f32(65520.0f)));
    ASSERT(nw_f16_isinf(nw_f16_from_f32(65536.0f)));
    ASSERT(nw_f16_isinf(nw_f16_from_f32(INFINITY)));
    ASSERT(nw_f16_from_f32(-INFINITY) == 0xfc00u);
    ASSERT(nw_f16_isnan(nw_f16_from_f32(NAN)));
    ASSERT(nw_f32_from_f16(0x3c00u) == 1.0f);
    ASSERT(nw_f32_from_f16(0x4000u) == 2.0f);
    ASSERT(nw_f32_from_f16(0x0000u) == 0.0f);
    ASSERT(nw_f32_to_bits(nw_f32_from_f16(0x8000u)) == 0x80000000u);
    ASSERT(isinf(nw_f32_from_f16(0x7c00u)) && nw_f32_from_f16(0x7c00u) > 0.0f);
    ASSERT(nw_f16_from_f32(FLT_MAX) == 0x7c00u);
    ASSERT(nw_f16_from_f32(FLT_MIN) == 0x0000u);
    ASSERT(nw_f32_from_f16(0x0400u) == 1.0f / 16384.0f); /* 2^-14 */
    ASSERT(nw_f32_from_f16(0x0001u) == 1.0f / 16777216.0f); /* 2^-24 */

    /* All 65536 binary16 encodings survive f16 -> f32 -> f16. */
    for (bits = 0; bits < 65536u; ++bits) {
        h = (nw_f16)bits;
        if (nw_f16_from_f32(nw_f32_from_f16(h)) != h) {
            printf("FAIL %s:%d: f16 roundtrip 0x%04x\n", __FILE__, __LINE__, bits);
            return 1;
        }
    }

    /* Consecutive finite f16 midpoints: round-to-nearest, ties to even. */
    for (bits = 0; bits < 0x8000u; ++bits) {
        nw_f16 a = (nw_f16)bits;
        nw_f16 nxt = (nw_f16)(bits + 1u);
        nw_f16 got;
        float mid;
        if (!f16_finite(a) || !f16_finite(nxt)) {
            continue;
        }
        mid = 0.5f * (nw_f32_from_f16(a) + nw_f32_from_f16(nxt));
        got = nw_f16_from_f32(mid);
        if ((a & 1u) == 0u) {
            ASSERT(got == a);
        } else {
            ASSERT(got == nxt);
        }
        mid = 0.5f * (nw_f32_from_f16((nw_f16)(a | 0x8000u)) +
                      nw_f32_from_f16((nw_f16)(nxt | 0x8000u)));
        got = nw_f16_from_f32(mid);
        if ((a & 1u) == 0u) {
            ASSERT(got == (nw_f16)(a | 0x8000u));
        } else {
            ASSERT(got == (nw_f16)(nxt | 0x8000u));
        }
    }

    /* Max finite is odd, so the overflow midpoint rounds to Inf. */
    ASSERT(nw_f16_from_f32(65520.0f) == 0x7c00u);
    ASSERT(nw_f16_from_f32(-65520.0f) == 0xfc00u);

    ASSERT(nw_bf16_from_f32(0.0f) == 0x0000u);
    ASSERT(nw_bf16_from_f32(-0.0f) == 0x8000u);
    ASSERT(nw_bf16_from_f32(1.0f) == 0x3f80u);
    ASSERT(nw_bf16_from_f32(2.0f) == 0x4000u);
    ASSERT(nw_f32_from_bf16(0x3f80u) == 1.0f);
    ASSERT(nw_bf16_isinf(nw_bf16_from_f32(INFINITY)));
    ASSERT(nw_bf16_isnan(nw_bf16_from_f32(NAN)));

    xu = 0x3f808000u; /* +1.0, exact halfway to next bf16, even -> stay */
    ASSERT(nw_bf16_from_f32(nw_f32_from_bits(xu)) == 0x3f80u);
    xu = 0x3f808001u; /* above halfway -> up */
    ASSERT(nw_bf16_from_f32(nw_f32_from_bits(xu)) == 0x3f81u);
    xu = 0x3f818000u; /* odd + halfway -> up to even */
    ASSERT(nw_bf16_from_f32(nw_f32_from_bits(xu)) == 0x3f82u);

    for (bits = 0; bits < 65536u; ++bits) {
        b = (nw_bf16)bits;
        if (nw_bf16_from_f32(nw_f32_from_bf16(b)) != b) {
            printf("FAIL %s:%d: bf16 roundtrip 0x%04x\n", __FILE__, __LINE__, bits);
            return 1;
        }
    }

    {
        nw_f16 src[8];
        float dst[8];
        nw_f16 back[8];
        nw_cvec_f16 cx;
        nw_vec_f32 y;
        nw_vec_f16 hb;
        nw_cvec_f32 cy;
        size_t i;
        for (i = 0; i < 8; ++i) {
            src[i] = nw_f16_from_f32((float)i);
            dst[i] = -99.0f;
            back[i] = 0xffffu;
        }
        ASSERT_EQ_STATUS(nw_cvec_f16_from_span(&cx, src, 8), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, dst, 8), NW_OK);
        ASSERT_EQ_STATUS(nw_convert_f16_to_f32(cx, y), NW_OK);
        for (i = 0; i < 8; ++i) {
            ASSERT_NEAR(dst[i], (float)i, 0);
        }
        ASSERT_EQ_STATUS(nw_vec_f16_from_span(&hb, back, 8), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&cy, dst, 8), NW_OK);
        ASSERT_EQ_STATUS(nw_convert_f32_to_f16(cy, hb), NW_OK);
        for (i = 0; i < 8; ++i) {
            ASSERT(back[i] == src[i]);
        }
    }

    {
        nw_f16 src[8];
        float dst[4];
        nw_cvec_f16 cx;
        nw_vec_f32 y;
        size_t i;
        for (i = 0; i < 8; ++i) {
            src[i] = nw_f16_from_f32((float)(i + 1));
        }
        ASSERT_EQ_STATUS(nw_cvec_f16_make(&cx, src, 8, 0, 4, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, dst, 4), NW_OK);
        ASSERT_EQ_STATUS(nw_convert_f16_to_f32(cx, y), NW_OK);
        ASSERT_NEAR(dst[0], 1.0f, 0);
        ASSERT_NEAR(dst[1], 3.0f, 0);
        ASSERT_NEAR(dst[2], 5.0f, 0);
        ASSERT_NEAR(dst[3], 7.0f, 0);
    }

    {
        nw_bf16 src[4];
        float dst[4];
        nw_cvec_bf16 cx;
        nw_vec_f32 y;
        src[0] = nw_bf16_from_f32(1.5f);
        src[1] = nw_bf16_from_f32(-8.0f);
        src[2] = nw_bf16_from_f32(0.0f);
        src[3] = nw_bf16_from_f32(-0.0f);
        ASSERT_EQ_STATUS(nw_cvec_bf16_from_span(&cx, src, 4), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, dst, 4), NW_OK);
        ASSERT_EQ_STATUS(nw_convert_bf16_to_f32(cx, y), NW_OK);
        ASSERT_NEAR(dst[0], 1.5f, 0);
        ASSERT_NEAR(dst[1], -8.0f, 0);
        ASSERT(dst[2] == 0.0f && !signbit(dst[2]));
        ASSERT(dst[3] == 0.0f && signbit(dst[3]));
    }

    {
        float src[6];
        nw_f16 dst[6];
        nw_mat_f32 sm;
        nw_cmat_f32 csm;
        nw_mat_f16 dm;
        nw_cmat_f16 cdm;
        float back[6];
        nw_mat_f32 bm;
        size_t i;
        for (i = 0; i < 6; ++i) {
            src[i] = (float)(i + 1);
        }
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&sm, src, 2, 3), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f16_from_rowmajor(&dm, dst, 2, 3), NW_OK);
        csm = nw_mat_f32_as_const(sm);
        ASSERT_EQ_STATUS(nw_convert_mat_f32_to_f16(csm, dm), NW_OK);
        ASSERT_NEAR(nw_f32_from_f16(nw_mat_f16_get(&dm, 1, 2)), 6.0f, 0);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&bm, back, 2, 3), NW_OK);
        cdm = nw_mat_f16_as_const(dm);
        ASSERT_EQ_STATUS(nw_convert_mat_f16_to_f32(cdm, bm), NW_OK);
        ASSERT_NEAR(back[5], 6.0f, 0);
    }

    {
        float src[8];
        nw_bf16 dst[8];
        nw_mat_f32 sm;
        nw_mat_bf16 dm;
        size_t i;
        for (i = 0; i < 8; ++i) {
            src[i] = (float)i;
        }
        /* padded 2x2 in ld=4 */
        ASSERT_EQ_STATUS(nw_mat_f32_make(&sm, src, 8, 0, 2, 2, 4, 1), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_bf16_make(&dm, dst, 8, 0, 2, 2, 4, 1), NW_OK);
        ASSERT_EQ_STATUS(nw_convert_mat_f32_to_bf16(nw_mat_f32_as_const(sm), dm), NW_OK);
        ASSERT_NEAR(nw_f32_from_bf16(nw_mat_bf16_get(&dm, 1, 1)), 5.0f, 0);
    }

    {
        nw_f16 hbuf[4];
        float fbuf[4];
        nw_cvec_f16 cx;
        nw_vec_f32 y;
        ASSERT_EQ_STATUS(nw_cvec_f16_from_span(&cx, hbuf, 0), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, fbuf, 0), NW_OK);
        ASSERT_EQ_STATUS(nw_convert_f16_to_f32(cx, y), NW_OK);
        ASSERT_EQ_STATUS(nw_convert_f16_to_f32(cx, y), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f16_from_span(&cx, hbuf, 4), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, fbuf, 3), NW_OK);
        ASSERT_EQ_STATUS(nw_convert_f16_to_f32(cx, y), NW_INVALID_SHAPE);
    }

    {
        float mixed[8];
        nw_f16 *alias = (nw_f16 *)mixed;
        nw_cvec_f16 cx;
        nw_vec_f32 y;
        ASSERT_EQ_STATUS(nw_cvec_f16_from_span(&cx, alias, 4), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, mixed, 4), NW_OK);
        ASSERT_EQ_STATUS(nw_convert_f16_to_f32(cx, y), NW_INVALID_ARGUMENT);
    }

    {
        nw_f16 nan_src[4];
        float nan_dst[4];
        nw_cvec_f16 cx;
        nw_vec_f32 y;
        nan_src[0] = 0x7e00u;
        nan_src[1] = 0xfe00u;
        nan_src[2] = 0x7c01u;
        nan_src[3] = 0x3c00u;
        ASSERT_EQ_STATUS(nw_cvec_f16_from_span(&cx, nan_src, 4), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, nan_dst, 4), NW_OK);
        ASSERT_EQ_STATUS(nw_convert_f16_to_f32(cx, y), NW_OK);
        ASSERT(isnan(nan_dst[0]));
        ASSERT(isnan(nan_dst[1]) && signbit(nan_dst[1]));
        ASSERT(isnan(nan_dst[2]));
        ASSERT_NEAR(nan_dst[3], 1.0f, 0);
    }

    x = nw_f32_from_f16(0x3555u);
    y = nw_f32_from_f16(nw_f16_from_f32(1.0f / 3.0f));
    ASSERT_NEAR(x, y, 0);

    (void)x;
    (void)y;
    printf("PASS test_convert\n");
    return 0;
}
