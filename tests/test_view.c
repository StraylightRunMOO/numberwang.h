#include "numberwang/numberwang.h"
#include "test_common.h"

int test_view(void) {
    float buf[16];
    double dbuf[8];
    nw_c32 cbuf[4];
    nw_mat_f32 a, at, blk;
    nw_cmat_f32 ca;
    nw_vec_f32 v, row, col, diag;
    nw_cvec_f32 cv;
    nw_vec_f64 vd;
    nw_mat_c32 cm;
    size_t i;
    int k;

    for (k = 0; k < 16; ++k) {
        buf[k] = (float)k;
    }

    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, buf, 2, 3), NW_OK);
    ASSERT(a.rows == 2 && a.cols == 3);
    ASSERT(a.rs == 3 && a.cs == 1);
    ASSERT_NEAR(nw_mat_f32_get(&a, 0, 0), 0.0f, 0);
    ASSERT_NEAR(nw_mat_f32_get(&a, 0, 2), 2.0f, 0);
    ASSERT_NEAR(nw_mat_f32_get(&a, 1, 0), 3.0f, 0);
    ASSERT_NEAR(nw_mat_f32_get(&a, 1, 2), 5.0f, 0);

    ASSERT_EQ_STATUS(nw_mat_f32_transpose(&a, &at), NW_OK);
    ASSERT(at.rows == 3 && at.cols == 2);
    ASSERT(at.rs == 1 && at.cs == 3);
    ASSERT_NEAR(nw_mat_f32_get(&at, 2, 1), 5.0f, 0);

    ASSERT_EQ_STATUS(nw_mat_f32_row(&a, 1, &row), NW_OK);
    ASSERT(row.n == 3 && row.stride == 1);
    ASSERT_NEAR(nw_vec_f32_get(&row, 0), 3.0f, 0);
    ASSERT_NEAR(nw_vec_f32_get(&row, 2), 5.0f, 0);

    ASSERT_EQ_STATUS(nw_mat_f32_col(&a, 2, &col), NW_OK);
    ASSERT(col.n == 2 && col.stride == 3);
    ASSERT_NEAR(nw_vec_f32_get(&col, 0), 2.0f, 0);
    ASSERT_NEAR(nw_vec_f32_get(&col, 1), 5.0f, 0);

    ASSERT_EQ_STATUS(nw_mat_f32_diag(&a, &diag), NW_OK);
    ASSERT(diag.n == 2 && diag.stride == 4);
    ASSERT_NEAR(nw_vec_f32_get(&diag, 0), 0.0f, 0);
    ASSERT_NEAR(nw_vec_f32_get(&diag, 1), 4.0f, 0);

    ASSERT_EQ_STATUS(nw_mat_f32_block(&a, 0, 1, 2, 2, &blk), NW_OK);
    ASSERT(blk.rows == 2 && blk.cols == 2);
    ASSERT_NEAR(nw_mat_f32_get(&blk, 0, 0), 1.0f, 0);
    ASSERT_NEAR(nw_mat_f32_get(&blk, 1, 1), 5.0f, 0);
    ASSERT_EQ_STATUS(nw_mat_f32_block(&a, 1, 0, 2, 1, &blk), NW_INVALID_SHAPE);

    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&v, buf, 4), NW_OK);
    ASSERT_NEAR(nw_vec_f32_get(&v, 3), 3.0f, 0);
    nw_vec_f32_set(&v, 3, 42.0f);
    ASSERT_NEAR(buf[3], 42.0f, 0);
    buf[3] = 3.0f;

    cv = nw_vec_f32_as_const(v);
    ASSERT_NEAR(nw_cvec_f32_get(&cv, 1), 1.0f, 0);

    /* padded storage: 2x2 in ld=8 */
    ASSERT_EQ_STATUS(nw_mat_f32_make(&a, buf, 16, 0, 2, 2, 8, 1), NW_OK);
    nw_mat_f32_set(&a, 1, 1, 99.0f);
    ASSERT_NEAR(buf[9], 99.0f, 0);

    /* empty */
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&v, NULL, 0), NW_OK);
    ASSERT(v.data == NULL && v.n == 0);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, NULL, 0, 3), NW_OK);
    ASSERT(a.data == NULL && a.rows == 0 && a.cols == 3);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, NULL, 2, 0), NW_OK);
    ASSERT(a.data == NULL && a.rows == 2 && a.cols == 0);

    /* negative stride */
    ASSERT_EQ_STATUS(nw_vec_f32_make(&v, buf, 8, 0, 3, -1), NW_UNSUPPORTED);
    ASSERT_EQ_STATUS(nw_mat_f32_make(&a, buf, 16, 0, 2, 2, -3, 1), NW_UNSUPPORTED);

    /* overlapping writable */
    ASSERT_EQ_STATUS(nw_mat_f32_make(&a, buf, 16, 0, 2, 2, 2, 2), NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_vec_f32_make(&v, buf, 8, 0, 4, 0), NW_INVALID_ARGUMENT);

    /* const overlapping (broadcast) is allowed */
    ASSERT_EQ_STATUS(nw_cvec_f32_make(&cv, buf, 8, 0, 4, 0), NW_OK);
    ASSERT_NEAR(nw_cvec_f32_get(&cv, 0), buf[0], 0);
    ASSERT_NEAR(nw_cvec_f32_get(&cv, 3), buf[0], 0);

    /* out of range / overflow */
    ASSERT_EQ_STATUS(nw_vec_f32_make(&v, buf, 4, 0, 5, 1), NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&a, buf, SIZE_MAX, 3), NW_OVERFLOW);
    ASSERT_EQ_STATUS(nw_vec_f32_make(NULL, buf, 4, 0, 2, 1), NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_vec_f32_make(&v, NULL, 4, 0, 2, 1), NW_INVALID_ARGUMENT);

    ca = nw_mat_f32_as_const(a);

    for (i = 0; i < 8; ++i) {
        dbuf[i] = (double)i;
    }
    ASSERT_EQ_STATUS(nw_vec_f64_from_span(&vd, dbuf, 8), NW_OK);
    ASSERT_NEAR(nw_vec_f64_get(&vd, 7), 7.0, 0);

    cbuf[0].re = 1.0f; cbuf[0].im = 2.0f;
    cbuf[1].re = 3.0f; cbuf[1].im = 4.0f;
    cbuf[2].re = 5.0f; cbuf[2].im = 6.0f;
    cbuf[3].re = 7.0f; cbuf[3].im = 8.0f;
    ASSERT_EQ_STATUS(nw_mat_c32_from_rowmajor(&cm, cbuf, 2, 2), NW_OK);
    ASSERT_NEAR(nw_mat_c32_get(&cm, 1, 1).re, 7.0f, 0);
    ASSERT_NEAR(nw_mat_c32_get(&cm, 1, 1).im, 8.0f, 0);

    {
        nw_f16 hbuf[6];
        nw_bf16 bbuf[4];
        nw_mat_f16 hm;
        nw_vec_bf16 bv;
        hbuf[0] = nw_f16_from_f32(1.0f);
        hbuf[1] = nw_f16_from_f32(2.0f);
        hbuf[2] = nw_f16_from_f32(3.0f);
        hbuf[3] = nw_f16_from_f32(4.0f);
        hbuf[4] = nw_f16_from_f32(5.0f);
        hbuf[5] = nw_f16_from_f32(6.0f);
        ASSERT_EQ_STATUS(nw_mat_f16_from_rowmajor(&hm, hbuf, 2, 3), NW_OK);
        ASSERT(hm.rs == 3 && hm.cs == 1);
        ASSERT_NEAR(nw_f32_from_f16(nw_mat_f16_get(&hm, 1, 2)), 6.0f, 0);
        nw_mat_f16_set(&hm, 0, 1, nw_f16_from_f32(-1.0f));
        ASSERT_NEAR(nw_f32_from_f16(hbuf[1]), -1.0f, 0);
        bbuf[0] = nw_bf16_from_f32(1.0f);
        bbuf[1] = nw_bf16_from_f32(2.0f);
        bbuf[2] = nw_bf16_from_f32(3.0f);
        bbuf[3] = nw_bf16_from_f32(4.0f);
        ASSERT_EQ_STATUS(nw_vec_bf16_from_span(&bv, bbuf, 4), NW_OK);
        ASSERT_NEAR(nw_f32_from_bf16(nw_vec_bf16_get(&bv, 3)), 4.0f, 0);
        {
            nw_i8 ibuf[4] = {1, -2, 3, -4};
            nw_vec_i8 iv;
            ASSERT_EQ_STATUS(nw_vec_i8_from_span(&iv, ibuf, 4), NW_OK);
            ASSERT(nw_vec_i8_get(&iv, 1) == (nw_i8)-2);
        }
    }

    (void)ca;
    printf("PASS test_view\n");
    return 0;
}
