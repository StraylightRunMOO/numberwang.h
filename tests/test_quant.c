#include "numberwang/numberwang.h"
#include "test_common.h"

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

    printf("PASS test_quant\n");
    return 0;
}
