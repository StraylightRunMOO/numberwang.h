#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "numberwang/numberwang.h"
#include "test_common.h"
#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#ifndef MAP_ANONYMOUS
#ifdef MAP_ANON
#define MAP_ANONYMOUS MAP_ANON
#endif
#endif
#endif

static int close_f32(float got, double ref, size_t n) {
    double tol = 64.0 * (double)FLT_EPSILON * (1.0 + fabs(ref) + (double)n);
    return fabs((double)got - ref) <= tol;
}

int test_quant(void) {
    int q;
    size_t i;
    float out;
    float scale;

    ASSERT(sizeof(nw_i8) == 1);
    ASSERT(sizeof(nw_u8) == 1);
    ASSERT(nw_i4_packed_bytes(0) == 0);
    ASSERT(nw_i4_packed_bytes(1) == 1);
    ASSERT(nw_i4_packed_bytes(32) == 16);
    ASSERT(nw_i4_scale_count(32, 32) == 1);
    ASSERT(nw_i4_scale_count(33, 32) == 2);

    ASSERT(nw_i8_from_f32(0.0f, 1.0f) == 0);
    ASSERT(nw_i8_from_f32(127.0f, 1.0f) == 127);
    ASSERT(nw_i8_from_f32(-127.0f, 1.0f) == (nw_i8)-127);
    ASSERT(nw_i8_from_f32(200.0f, 1.0f) == 127);
    ASSERT(nw_i8_from_f32(-200.0f, 1.0f) == (nw_i8)-127);
    ASSERT(nw_i8_from_f32(1.5f, 1.0f) == 2); /* RNE 1.5 -> 2 */
    ASSERT(nw_i8_from_f32(0.5f, 1.0f) == 0); /* RNE 0.5 -> 0 even */
    ASSERT(nw_f32_from_i8((nw_i8)-3, 0.5f) == -1.5f);
    ASSERT(nw_i8_from_f32(1.0f, 0.0f) == 0);

    for (q = -127; q <= 127; ++q) {
        nw_i8 h = (nw_i8)q;
        ASSERT(nw_i8_from_f32(nw_f32_from_i8(h, 1.0f), 1.0f) == h);
    }
    ASSERT(nw_f32_from_i8((nw_i8)-128, 1.0f) == -128.0f);
    ASSERT(nw_i8_from_f32(-128.0f, 1.0f) == (nw_i8)-127);

    ASSERT(nw_u8_from_f32(1.0f, 1.0f, 0.0f) == 1);
    ASSERT(nw_u8_from_f32(-1.0f, 1.0f, 128.0f) == 127);
    ASSERT(nw_f32_from_u8(255, 0.5f, 128.0f) == 0.5f * (255.0f - 128.0f));
    ASSERT(nw_u8_from_f32(400.0f, 1.0f, 0.0f) == 255);

    {
        uint8_t packed[8];
        int8_t v;
        memset(packed, 0, sizeof(packed));
        for (q = -8; q <= 7; ++q) {
            nw_i4_set(packed, (size_t)(q + 8), (int8_t)q);
            v = nw_i4_get(packed, (size_t)(q + 8));
            ASSERT(v == (int8_t)q);
            ASSERT(nw_i4_from_f32((float)q, 1.0f) == (int8_t)q);
            ASSERT(nw_f32_from_i4((int8_t)q, 2.0f) == 2.0f * (float)q);
        }
        ASSERT(nw_i4_from_f32(100.0f, 1.0f) == 7);
        ASSERT(nw_i4_from_f32(-100.0f, 1.0f) == (int8_t)-8);
    }

    {
        nw_i8 qbuf[8];
        float xbuf[8];
        float ybuf[8];
        nw_cvec_i8 cq;
        nw_cvec_f32 cx;
        nw_vec_f32 y;
        nw_vec_i8 qv;
        double ref = 0.0;
        for (i = 0; i < 8; ++i) {
            qbuf[i] = (nw_i8)(i - 3);
            xbuf[i] = 0.25f * (float)i;
            ref += (double)qbuf[i] * (double)xbuf[i];
        }
        scale = 0.5f;
        ASSERT_EQ_STATUS(nw_cvec_i8_from_span(&cq, qbuf, 8), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&cx, xbuf, 8), NW_OK);
        ASSERT_EQ_STATUS(nw_dot_i8_f32(cq, cx, scale, &out), NW_OK);
        ASSERT(close_f32(out, ref * (double)scale, 8));
        ASSERT_EQ_STATUS(nw_dot_i8_f32(cq, cx, 0.0f, &out), NW_OK);
        ASSERT(out == 0.0f);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, ybuf, 8), NW_OK);
        ASSERT_EQ_STATUS(nw_convert_i8_to_f32(cq, scale, y), NW_OK);
        for (i = 0; i < 8; ++i) {
            ASSERT_NEAR(ybuf[i], scale * (float)qbuf[i], 0);
        }
        ASSERT_EQ_STATUS(nw_vec_i8_from_span(&qv, qbuf, 8), NW_OK);
        ASSERT_EQ_STATUS(nw_convert_f32_to_i8(cx, 1.0f, qv), NW_OK);
    }

    {
        nw_i8 qbuf[8];
        float xbuf[8];
        nw_cvec_i8 cq;
        nw_cvec_f32 cx;
        double ref = 0.0;
        for (i = 0; i < 8; ++i) {
            qbuf[i] = (nw_i8)(i + 1);
            xbuf[i] = 1.0f;
        }
        ASSERT_EQ_STATUS(nw_cvec_i8_make(&cq, qbuf, 8, 0, 4, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_make(&cx, xbuf, 8, 0, 4, 2), NW_OK);
        ref = 1.0 + 3.0 + 5.0 + 7.0;
        ASSERT_EQ_STATUS(nw_dot_i8_f32(cq, cx, 1.0f, &out), NW_OK);
        ASSERT(close_f32(out, ref, 4));
    }

    {
        nw_u8 qbuf[4] = {0, 128, 255, 10};
        float xbuf[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        nw_cvec_u8 cq;
        nw_cvec_f32 cx;
        double ref;
        ASSERT_EQ_STATUS(nw_cvec_u8_from_span(&cq, qbuf, 4), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&cx, xbuf, 4), NW_OK);
        ref = (0.0 - 128.0) + (128.0 - 128.0) + (255.0 - 128.0) + (10.0 - 128.0);
        ASSERT_EQ_STATUS(nw_dot_u8_f32(cq, cx, 0.25f, 128.0f, &out), NW_OK);
        ASSERT(close_f32(out, ref * 0.25, 4));
    }

    {
        uint8_t packed[17];
        float scales[2];
        float xbuf[33];
        float ybuf[33];
        nw_vec_i4 qi;
        nw_cvec_i4 cq;
        nw_vec_f32 y;
        nw_cvec_f32 cx;
        double ref;
        memset(packed, 0, sizeof(packed));
        for (i = 0; i < 33; ++i) {
            xbuf[i] = (float)((int)i - 16) * 0.1f;
        }
        ASSERT_EQ_STATUS(nw_vec_i4_make(&qi, packed, 17, scales, 2, 33, 32), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&cx, xbuf, 33), NW_OK);
        ASSERT_EQ_STATUS(nw_convert_f32_to_i4(cx, qi), NW_OK);
        cq = nw_vec_i4_as_const(qi);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, ybuf, 33), NW_OK);
        ASSERT_EQ_STATUS(nw_convert_i4_to_f32(cq, y), NW_OK);
        ASSERT_EQ_STATUS(nw_dot_i4_f32(cq, cx, &out), NW_OK);
        ref = 0.0;
        for (i = 0; i < 33; ++i) {
            ref += (double)ybuf[i] * (double)xbuf[i];
        }
        ASSERT(close_f32(out, ref, 33));
        ASSERT(scales[0] > 0.0f);
        ASSERT(scales[1] >= 0.0f);
    }

    {
        uint8_t packed[1] = {0};
        float sc[1] = {0.0f};
        float xbuf[2] = {3.0f, 4.0f};
        nw_cvec_i4 cq;
        nw_cvec_f32 cx;
        ASSERT_EQ_STATUS(nw_cvec_i4_make(&cq, packed, 1, sc, 1, 2, 32), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&cx, xbuf, 2), NW_OK);
        packed[0] = 0xff;
        ASSERT_EQ_STATUS(nw_dot_i4_f32(cq, cx, &out), NW_OK);
        ASSERT(out == 0.0f);
    }

    {
        nw_i8 qbuf[2] = {1, 2};
        float xbuf[3] = {1, 1, 1};
        nw_cvec_i8 cq;
        nw_cvec_f32 cx;
        ASSERT_EQ_STATUS(nw_cvec_i8_from_span(&cq, qbuf, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&cx, xbuf, 3), NW_OK);
        ASSERT_EQ_STATUS(nw_dot_i8_f32(cq, cx, 1.0f, &out), NW_INVALID_SHAPE);
        ASSERT_EQ_STATUS(nw_dot_i8_f32(cq, cx, 1.0f, NULL), NW_INVALID_ARGUMENT);
        {
            nw_cvec_i4 bad;
            ASSERT_EQ_STATUS(nw_cvec_i4_make(NULL, NULL, 0, NULL, 0, 0, 32), NW_INVALID_ARGUMENT);
            ASSERT_EQ_STATUS(nw_cvec_i4_make(&bad, NULL, 0, NULL, 0, 4, 0), NW_INVALID_ARGUMENT);
        }
    }

    {
        float xbuf[4] = {1.0f, -2.0f, 3.0f, -4.0f};
        nw_cvec_f32 cx;
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&cx, xbuf, 4), NW_OK);
        ASSERT_EQ_STATUS(nw_i8_scale_f32(cx, &scale), NW_OK);
        ASSERT_NEAR(scale, 4.0f / 127.0f, 1e-7);
    }

    {
        nw_cvec_i8 cq;
        nw_cvec_f32 cx;
        ASSERT_EQ_STATUS(nw_cvec_i8_from_span(&cq, NULL, 0), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&cx, NULL, 0), NW_OK);
        ASSERT_EQ_STATUS(nw_dot_i8_f32(cq, cx, 1.0f, &out), NW_OK);
        ASSERT(out == 0.0f);
    }

    /* D031 fused dequant GEMV/GEMM */
    {
        nw_f16 abuf[6];
        float xbuf[3] = {1.0f, -2.0f, 0.5f};
        float ybuf[2];
        float y0[2] = {10.0f, 20.0f};
        nw_cmat_f16 a;
        nw_cvec_f32 x;
        nw_vec_f32 y;
        double ref0 = 0.0;
        double ref1 = 0.0;
        abuf[0] = nw_f16_from_f32(1.0f);
        abuf[1] = nw_f16_from_f32(2.0f);
        abuf[2] = nw_f16_from_f32(3.0f);
        abuf[3] = nw_f16_from_f32(-1.0f);
        abuf[4] = nw_f16_from_f32(0.5f);
        abuf[5] = nw_f16_from_f32(4.0f);
        ASSERT_EQ_STATUS(nw_cmat_f16_from_rowmajor(&a, abuf, 2, 3), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&x, xbuf, 3), NW_OK);
        ybuf[0] = y0[0];
        ybuf[1] = y0[1];
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, ybuf, 2), NW_OK);
        for (i = 0; i < 3; ++i) {
            ref0 += (double)nw_f32_from_f16(abuf[i]) * (double)xbuf[i];
            ref1 += (double)nw_f32_from_f16(abuf[3 + i]) * (double)xbuf[i];
        }
        ASSERT_EQ_STATUS(nw_gemv_f16_f32(NW_NO_TRANS, 2.0f, a, x, 0.5f, y), NW_OK);
        ASSERT(close_f32(ybuf[0], 2.0 * ref0 + 0.5 * (double)y0[0], 3));
        ASSERT(close_f32(ybuf[1], 2.0 * ref1 + 0.5 * (double)y0[1], 3));
        ybuf[0] = NAN;
        ybuf[1] = NAN;
        ASSERT_EQ_STATUS(nw_gemv_f16_f32(NW_NO_TRANS, 1.0f, a, x, 0.0f, y), NW_OK);
        ASSERT(close_f32(ybuf[0], ref0, 3));
        ASSERT(close_f32(ybuf[1], ref1, 3));
        {
            float yt[3] = {0.0f, 0.0f, 0.0f};
            float xt[2] = {1.0f, -2.0f};
            nw_cmat_f16 at;
            ASSERT_EQ_STATUS(nw_cmat_f16_from_rowmajor(&at, abuf, 2, 3), NW_OK);
            ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, yt, 3), NW_OK);
            ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&x, xt, 2), NW_OK);
            ASSERT_EQ_STATUS(nw_gemv_f16_f32(NW_TRANS, 1.0f, at, x, 0.0f, y), NW_OK);
            ASSERT(close_f32(yt[0],
                             (double)nw_f32_from_f16(abuf[0]) * 1.0 +
                                 (double)nw_f32_from_f16(abuf[3]) * -2.0,
                             2));
            ASSERT(close_f32(yt[1],
                             (double)nw_f32_from_f16(abuf[1]) * 1.0 +
                                 (double)nw_f32_from_f16(abuf[4]) * -2.0,
                             2));
            ASSERT(close_f32(yt[2],
                             (double)nw_f32_from_f16(abuf[2]) * 1.0 +
                                 (double)nw_f32_from_f16(abuf[5]) * -2.0,
                             2));
        }
    }

    {
        nw_bf16 abuf[4];
        float xbuf[2] = {3.0f, -1.0f};
        float ybuf[2] = {1.0f, 1.0f};
        nw_cmat_bf16 a;
        nw_cvec_f32 x;
        nw_vec_f32 y;
        abuf[0] = nw_bf16_from_f32(1.0f);
        abuf[1] = nw_bf16_from_f32(0.0f);
        abuf[2] = nw_bf16_from_f32(-2.0f);
        abuf[3] = nw_bf16_from_f32(4.0f);
        ASSERT_EQ_STATUS(nw_cmat_bf16_from_rowmajor(&a, abuf, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&x, xbuf, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, ybuf, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_gemv_bf16_f32(NW_NO_TRANS, 1.0f, a, x, 0.0f, y), NW_OK);
        ASSERT(close_f32(ybuf[0], 3.0, 2));
        ASSERT(close_f32(ybuf[1], -10.0, 2));
    }

    {
        nw_i8 abuf[6] = {1, -2, 3, 4, 0, -1};
        float xbuf[3] = {0.5f, 1.0f, -1.0f};
        float ybuf[2] = {7.0f, 8.0f};
        nw_cmat_i8 a;
        nw_cvec_f32 x;
        nw_vec_f32 y;
        double r0 = (1.0 * 0.5 + -2.0 * 1.0 + 3.0 * -1.0) * 0.25;
        double r1 = (4.0 * 0.5 + 0.0 * 1.0 + -1.0 * -1.0) * 0.25;
        ASSERT_EQ_STATUS(nw_cmat_i8_from_rowmajor(&a, abuf, 2, 3), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&x, xbuf, 3), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, ybuf, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_gemv_i8_f32(NW_NO_TRANS, 1.0f, a, 0.25f, x, 0.0f, y), NW_OK);
        ASSERT(close_f32(ybuf[0], r0, 3));
        ASSERT(close_f32(ybuf[1], r1, 3));
        ybuf[0] = 5.0f;
        ybuf[1] = 6.0f;
        ASSERT_EQ_STATUS(nw_gemv_i8_f32(NW_NO_TRANS, 1.0f, a, 0.0f, x, 2.0f, y), NW_OK);
        ASSERT(ybuf[0] == 10.0f);
        ASSERT(ybuf[1] == 12.0f);
    }

    {
        nw_u8 abuf[4] = {128, 255, 0, 128};
        float xbuf[2] = {1.0f, 1.0f};
        float ybuf[2];
        nw_cmat_u8 a;
        nw_cvec_f32 x;
        nw_vec_f32 y;
        double r0 = ((128.0 - 128.0) + (255.0 - 128.0)) * 0.5;
        double r1 = ((0.0 - 128.0) + (128.0 - 128.0)) * 0.5;
        ASSERT_EQ_STATUS(nw_cmat_u8_from_rowmajor(&a, abuf, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&x, xbuf, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, ybuf, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_gemv_u8_f32(NW_NO_TRANS, 1.0f, a, 0.5f, 128.0f, x, 0.0f, y),
                         NW_OK);
        ASSERT(close_f32(ybuf[0], r0, 2));
        ASSERT(close_f32(ybuf[1], r1, 2));
    }

    {
        uint8_t packed[4];
        float scales[2] = {0.5f, 0.25f};
        float xbuf[4] = {1.0f, -1.0f, 2.0f, 0.5f};
        float ybuf[2];
        nw_cmat_i4 a;
        nw_cvec_f32 x;
        nw_vec_f32 y;
        double r0;
        double r1;
        memset(packed, 0, sizeof(packed));
        nw_i4_set(packed, 0, 1);
        nw_i4_set(packed, 1, -2);
        nw_i4_set(packed, 2, 3);
        nw_i4_set(packed, 3, 0);
        nw_i4_set(packed + 2, 0, -1);
        nw_i4_set(packed + 2, 1, 2);
        nw_i4_set(packed + 2, 2, -3);
        nw_i4_set(packed + 2, 3, 4);
        ASSERT_EQ_STATUS(nw_cmat_i4_make(&a, packed, 4, scales, 2, 2, 4, 32), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&x, xbuf, 4), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, ybuf, 2), NW_OK);
        r0 = 0.5 * (1.0 * 1.0 + -2.0 * -1.0 + 3.0 * 2.0 + 0.0 * 0.5);
        r1 = 0.25 * (-1.0 * 1.0 + 2.0 * -1.0 + -3.0 * 2.0 + 4.0 * 0.5);
        ASSERT_EQ_STATUS(nw_gemv_i4_f32(NW_NO_TRANS, 1.0f, a, x, 0.0f, y), NW_OK);
        ASSERT(close_f32(ybuf[0], r0, 4));
        ASSERT(close_f32(ybuf[1], r1, 4));
        scales[0] = 0.0f;
        scales[1] = 0.0f;
        packed[0] = 0xff;
        packed[1] = 0xff;
        packed[2] = 0xff;
        packed[3] = 0xff;
        ASSERT_EQ_STATUS(nw_gemv_i4_f32(NW_NO_TRANS, 1.0f, a, x, 0.0f, y), NW_OK);
        ASSERT(ybuf[0] == 0.0f);
        ASSERT(ybuf[1] == 0.0f);
        {
            uint8_t p2[2];
            float sc2[2] = {1.0f, 1.0f};
            float xt[2] = {1.0f, -1.0f};
            float yt[2];
            nw_cmat_i4 at;
            memset(p2, 0, sizeof(p2));
            nw_i4_set(p2, 0, 1);
            nw_i4_set(p2, 1, 2);
            nw_i4_set(p2 + 1, 0, 3);
            nw_i4_set(p2 + 1, 1, 4);
            ASSERT_EQ_STATUS(nw_cmat_i4_make(&at, p2, 2, sc2, 2, 2, 2, 32), NW_OK);
            ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&x, xt, 2), NW_OK);
            ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, yt, 2), NW_OK);
            ASSERT_EQ_STATUS(nw_gemv_i4_f32(NW_TRANS, 1.0f, at, x, 0.0f, y), NW_OK);
            ASSERT(close_f32(yt[0], 1.0 * 1.0 + 3.0 * -1.0, 2));
            ASSERT(close_f32(yt[1], 2.0 * 1.0 + 4.0 * -1.0, 2));
        }
    }

    {
        nw_f16 abuf[6];
        float bbuf[6] = {1.0f, 0.0f, -1.0f, 2.0f, 0.5f, 3.0f};
        float cbuf[4];
        nw_cmat_f16 a;
        nw_cmat_f32 b;
        nw_mat_f32 c;
        size_t ii;
        size_t jj;
        size_t kk;
        abuf[0] = nw_f16_from_f32(1.0f);
        abuf[1] = nw_f16_from_f32(2.0f);
        abuf[2] = nw_f16_from_f32(3.0f);
        abuf[3] = nw_f16_from_f32(-1.0f);
        abuf[4] = nw_f16_from_f32(0.0f);
        abuf[5] = nw_f16_from_f32(4.0f);
        ASSERT_EQ_STATUS(nw_cmat_f16_from_rowmajor(&a, abuf, 2, 3), NW_OK);
        ASSERT_EQ_STATUS(nw_cmat_f32_from_rowmajor(&b, bbuf, 3, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&c, cbuf, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_gemm_f16_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f, a, b, 0.0f, c),
                         NW_OK);
        for (ii = 0; ii < 2; ++ii) {
            for (jj = 0; jj < 2; ++jj) {
                double ref = 0.0;
                for (kk = 0; kk < 3; ++kk) {
                    ref += (double)nw_f32_from_f16(abuf[ii * 3 + kk]) *
                           (double)bbuf[kk * 2 + jj];
                }
                ASSERT(close_f32(cbuf[ii * 2 + jj], ref, 3));
            }
        }
        ASSERT_EQ_STATUS(nw_gemm_f16_f32(NW_NO_TRANS, NW_NO_TRANS, 0.0f, a, b, 2.0f, c),
                         NW_OK);
        ASSERT(close_f32(cbuf[0], 2.0 * (1.0 * 1.0 + 2.0 * -1.0 + 3.0 * 0.5), 3));
    }

    {
        nw_i8 abuf[6] = {1, 2, 3, -1, 0, 4};
        float bbuf[3] = {1.0f, -1.0f, 2.0f};
        float cbuf[2];
        nw_cmat_i8 a;
        nw_cmat_f32 b;
        nw_mat_f32 c;
        ASSERT_EQ_STATUS(nw_cmat_i8_from_rowmajor(&a, abuf, 2, 3), NW_OK);
        ASSERT_EQ_STATUS(nw_cmat_f32_from_colmajor(&b, bbuf, 3, 1), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_colmajor(&c, cbuf, 2, 1), NW_OK);
        ASSERT_EQ_STATUS(nw_gemm_i8_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f, a, 0.5f, b, 0.0f, c),
                         NW_OK);
        ASSERT(close_f32(cbuf[0], 0.5 * (1.0 - 2.0 + 6.0), 3));
        ASSERT(close_f32(cbuf[1], 0.5 * (-1.0 + 0.0 + 8.0), 3));
    }

    {
        uint8_t packed[2];
        float scales[2] = {0.5f, 1.0f};
        float bbuf[4] = {1.0f, 2.0f, -1.0f, 0.5f};
        float cbuf[4];
        nw_cmat_i4 a;
        nw_cmat_f32 b;
        nw_mat_f32 c;
        memset(packed, 0, sizeof(packed));
        nw_i4_set(packed, 0, 2);
        nw_i4_set(packed, 1, -2);
        nw_i4_set(packed + 1, 0, 1);
        nw_i4_set(packed + 1, 1, 3);
        ASSERT_EQ_STATUS(nw_cmat_i4_make(&a, packed, 2, scales, 2, 2, 2, 32), NW_OK);
        ASSERT_EQ_STATUS(nw_cmat_f32_from_rowmajor(&b, bbuf, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&c, cbuf, 2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_gemm_i4_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f, a, b, 0.0f, c),
                         NW_OK);
        ASSERT(close_f32(cbuf[0], 0.5 * (2.0 * 1.0 + -2.0 * -1.0), 2));
        ASSERT(close_f32(cbuf[1], 0.5 * (2.0 * 2.0 + -2.0 * 0.5), 2));
        ASSERT(close_f32(cbuf[2], 1.0 * (1.0 * 1.0 + 3.0 * -1.0), 2));
        ASSERT(close_f32(cbuf[3], 1.0 * (1.0 * 2.0 + 3.0 * 0.5), 2));
    }

    {
        nw_i8 abuf[2] = {1, 2};
        float xbuf[3] = {1, 1, 1};
        float ybuf[2];
        nw_cmat_i8 a;
        nw_cvec_f32 x;
        nw_vec_f32 y;
        ASSERT_EQ_STATUS(nw_cmat_i8_from_rowmajor(&a, abuf, 1, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&x, xbuf, 3), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, ybuf, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_gemv_i8_f32(NW_NO_TRANS, 1.0f, a, 1.0f, x, 0.0f, y),
                         NW_INVALID_SHAPE);
        ASSERT_EQ_STATUS(nw_cmat_i4_make(NULL, NULL, 0, NULL, 0, 0, 0, 32),
                         NW_INVALID_ARGUMENT);
    }

#if defined(__unix__) || defined(__APPLE__)
    {
        long ps = sysconf(_SC_PAGESIZE);
        void *guard;
        nw_cmat_i8 a;
        nw_cvec_f32 x;
        nw_vec_f32 y;
        float ybuf[2] = {3.0f, 4.0f};
        float xbuf[3] = {1.0f, 1.0f, 1.0f};
        ASSERT(ps > 0);
        guard = mmap(NULL, (size_t)ps, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        ASSERT(guard != MAP_FAILED);
        ASSERT_EQ_STATUS(nw_cmat_i8_make(&a, (const nw_i8 *)guard, (size_t)ps / sizeof(nw_i8),
                                         0, 2, 3, 3, 1),
                         NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&x, xbuf, 3), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, ybuf, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_gemv_i8_f32(NW_NO_TRANS, 0.0f, a, 1.0f, x, 2.0f, y), NW_OK);
        ASSERT(ybuf[0] == 6.0f);
        ASSERT(ybuf[1] == 8.0f);
        ybuf[0] = 3.0f;
        ybuf[1] = 4.0f;
        ASSERT_EQ_STATUS(nw_gemv_i8_f32(NW_NO_TRANS, 1.0f, a, 0.0f, x, 0.0f, y), NW_OK);
        ASSERT(ybuf[0] == 0.0f);
        ASSERT(ybuf[1] == 0.0f);
        munmap(guard, (size_t)ps);
    }
#endif

    printf("PASS test_quant\n");
    return 0;
}
