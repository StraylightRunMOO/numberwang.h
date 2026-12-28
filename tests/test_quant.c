#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "numberwang/numberwang.h"
#include "test_common.h"
#include <fenv.h>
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


/* D032: sizes, metadata, rounding, and aliasing must be safe before a
 * quantized tensor is handed to an inference kernel. */
static int test_quant_rounding(void) {
    int saved = fegetround();
    const int modes[] = { FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO };
    size_t m;
    int ok = 1;
    volatile float near = 2.1f;
    volatile float tie = 2.5f;
    volatile float odd = 3.5f;
    volatile float one = 1.0f;
    volatile float tiny = FLT_TRUE_MIN;
    ASSERT(saved != -1);
    for (m = 0; m < sizeof(modes) / sizeof(modes[0]); ++m) {
        if (fesetround(modes[m]) != 0) {
            ok = 0;
            break;
        }
        if (nw_i8_from_f32(near, one) != 2 ||
            nw_i8_from_f32(-near, one) != -2 ||
            nw_i8_from_f32(tie, one) != 2 ||
            nw_i8_from_f32(-odd, one) != -4 ||
            nw_i4_from_f32(near, one) != 2 ||
            nw_i4_from_f32(-tie, one) != -2 ||
            nw_i4_from_f32(odd, one) != 4 ||
            nw_u8_from_f32(near, one, 128.0f) != 130 ||
            nw_u8_from_f32(tie, one, 128.0f) != 130 ||
            nw_u8_from_f32(odd, one, 128.0f) != 132 ||
            nw_u8_from_f32(0.0f, 0.0f, 3.5f) != 4 ||
            nw_u8_from_f32(tiny, one, 0.5f) != 1 ||
            nw_u8_from_f32(-tiny, one, 1.5f) != 1) {
            ok = 0;
        }
        if (fegetround() != modes[m]) {
            ok = 0;
        }
    }
    ASSERT(fesetround(saved) == 0);
    ASSERT(ok);
    return 0;
}

static int test_quant_metadata(void) {
    nw_i8 i8[2] = {3, 4};
    nw_u8 u8[2] = {5, 6};
    float xbuf[2] = {1, 2};
    float ybuf[2] = {17, 19};
    float scalar = 23.0f;
    const float invalid[] = {NAN, INFINITY, -INFINITY, -1.0f};
    nw_vec_i8 iv;
    nw_vec_u8 uv;
    nw_cvec_f32 x;
    nw_vec_f32 y;
    nw_cmat_i8 ai;
    nw_cmat_u8 au;
    nw_cmat_f32 b;
    nw_mat_f32 c;
    size_t i;
    ASSERT_EQ_STATUS(nw_vec_i8_from_span(&iv, i8, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_u8_from_span(&uv, u8, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&x, xbuf, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, ybuf, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_cmat_i8_from_rowmajor(&ai, i8, 2, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_cmat_u8_from_rowmajor(&au, u8, 2, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_cmat_f32_from_rowmajor(&b, xbuf, 1, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&c, ybuf, 2, 1), NW_OK);
    for (i = 0; i < sizeof(invalid) / sizeof(invalid[0]); ++i) {
        float s = invalid[i];
        ASSERT(nw_i8_from_f32(1.0f, s) == 0);
        ASSERT(nw_i4_from_f32(1.0f, s) == 0);
        ASSERT(nw_u8_from_f32(1.0f, s, 128.0f) == 0);
        ASSERT(isnan(nw_f32_from_i8(1, s)));
        ASSERT(isnan(nw_f32_from_i4(1, s)));
        ASSERT(isnan(nw_f32_from_u8(1, s, 128.0f)));
        ASSERT_EQ_STATUS(nw_convert_f32_to_i8(x, s, iv), NW_INVALID_ARGUMENT);
        ASSERT_EQ_STATUS(nw_convert_f32_to_u8(x, s, 128.0f, uv), NW_INVALID_ARGUMENT);
        ASSERT_EQ_STATUS(nw_convert_i8_to_f32(nw_vec_i8_as_const(iv), s, y), NW_INVALID_ARGUMENT);
        ASSERT_EQ_STATUS(nw_convert_u8_to_f32(nw_vec_u8_as_const(uv), s, 128.0f, y), NW_INVALID_ARGUMENT);
        ASSERT_EQ_STATUS(nw_dot_i8_f32(nw_vec_i8_as_const(iv), x, s, &scalar), NW_INVALID_ARGUMENT);
        ASSERT_EQ_STATUS(nw_dot_u8_f32(nw_vec_u8_as_const(uv), x, s, 128.0f, &scalar), NW_INVALID_ARGUMENT);
        ASSERT_EQ_STATUS(nw_gemm_i8_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f, ai, s, b, 0.0f, c),
                         NW_INVALID_ARGUMENT);
        ASSERT_EQ_STATUS(nw_gemm_u8_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f, au, s, 128.0f, b, 0.0f, c),
                         NW_INVALID_ARGUMENT);
        ASSERT(i8[0] == 3 && i8[1] == 4 && u8[0] == 5 && u8[1] == 6);
        ASSERT(ybuf[0] == 17.0f && ybuf[1] == 19.0f && scalar == 23.0f);
    }
    ASSERT(nw_u8_from_f32(1.0f, 1.0f, NAN) == 0);
    ASSERT(nw_u8_from_f32(NAN, 1.0f, 128.0f) == 128);
    ASSERT(nw_i8_from_f32(INFINITY, 1.0f) == 127);
    ASSERT(nw_i8_from_f32(-INFINITY, 1.0f) == -127);
    ASSERT(nw_i4_from_f32(INFINITY, 1.0f) == 7);
    ASSERT(nw_i4_from_f32(-INFINITY, 1.0f) == -8);
    ASSERT(nw_u8_from_f32(INFINITY, 1.0f, 128.0f) == 255);
    ASSERT(nw_i8_from_f32(INFINITY, 0.0f) == 0);
    ASSERT(nw_i4_from_f32(INFINITY, 0.0f) == 0);
    ASSERT_EQ_STATUS(nw_convert_f32_to_u8(x, 0.0f, NAN, uv), NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_convert_u8_to_f32(nw_vec_u8_as_const(uv), 0.0f, NAN, y), NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_dot_u8_f32(nw_vec_u8_as_const(uv), x, 1.0f, INFINITY, &scalar), NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&x, xbuf, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_gemv_i8_f32(NW_NO_TRANS, 1.0f, ai, NAN, x, 0.0f, y), NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_gemv_u8_f32(NW_NO_TRANS, 1.0f, au, 1.0f, NAN, x, 0.0f, y), NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_gemv_i8_f32(NW_NO_TRANS, 0.0f, ai, NAN, x, 2.0f, y), NW_OK);
    ASSERT(ybuf[0] == 34.0f && ybuf[1] == 38.0f);
    xbuf[0] = NAN;
    ASSERT_EQ_STATUS(nw_i8_scale_f32(x, &scalar), NW_NONFINITE);
    ASSERT(scalar == 23.0f);
    xbuf[0] = FLT_TRUE_MIN;
    ASSERT_EQ_STATUS(nw_i8_scale_f32(x, &scalar), NW_OK);
    ASSERT(scalar > 0.0f);
    return 0;
}

static int test_i4_geometry_and_alias(void) {
    const uint8_t q[2] = {0x11u, 0x11u};
    float scales[4] = {1.0f, 2.0f, 23.0f, 29.0f};
    const float bx[2] = {1.0f, 2.0f};
    float packed_backing[4] = {1, 2, 3, 4};
    float saved[4];
    nw_cvec_i4 v;
    nw_cmat_i4 a;
    nw_mat_i4 mw;
    nw_vec_i4 vw;
    nw_cmat_f32 b;
    nw_mat_f32 c;
    nw_cvec_f32 x;
    nw_vec_f32 y;
    ASSERT(nw_i4_packed_bytes(SIZE_MAX) == SIZE_MAX / 2u + 1u);
    ASSERT(nw_i4_scale_count(SIZE_MAX, 32) == SIZE_MAX / 32u + 1u);
    ASSERT(nw_i4_scale_count(SIZE_MAX, SIZE_MAX) == 1u);
    ASSERT_EQ_STATUS(nw_cvec_i4_make(&v, q, 2, scales, 4, SIZE_MAX, 32), NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_cvec_i4_make(&v, q, 2, scales, 4, SIZE_MAX, 1), NW_OVERFLOW);
    ASSERT_EQ_STATUS(nw_cmat_i4_make(&a, q, 2, scales, 4, 2, SIZE_MAX, 32), NW_OVERFLOW);
    ASSERT_EQ_STATUS(nw_mat_i4_make(&mw, (uint8_t *)(void *)packed_backing, 8,
                                    packed_backing + 1, 2, 2, 8, 8),
                     NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_vec_i4_make(&vw, (uint8_t *)(void *)packed_backing, 8,
                                    packed_backing + 1, 2, 16, 8),
                     NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_cmat_i4_make(&a, q, 2, scales, 2, 2, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_cmat_f32_from_rowmajor(&b, bx, 2, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&c, scales + 1, 2, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_gemm_i4_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f, a, b, 0.0f, c),
                     NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_gemm_i4_f32(NW_TRANS, NW_NO_TRANS, 1.0f, a, b, 0.0f, c),
                     NW_INVALID_ARGUMENT);
    ASSERT(scales[0] == 1.0f && scales[1] == 2.0f && scales[2] == 23.0f);
    /* Adjacent disjoint spans remain valid. */
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&c, scales + 2, 2, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_gemm_i4_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f, a, b, 0.0f, c), NW_OK);
    ASSERT(scales[2] == 3.0f && scales[3] == 6.0f);
    /* Packed bytes, not just their first byte, count toward the span. */
    memcpy(saved, packed_backing, sizeof(saved));
    {
        float bwide[8] = {1,1,1,1,1,1,1,1};
        ASSERT_EQ_STATUS(nw_cmat_i4_make(&a, (const uint8_t *)(const void *)packed_backing,
                                         8, scales, 2, 2, 8, 8), NW_OK);
        ASSERT_EQ_STATUS(nw_cmat_f32_from_rowmajor(&b, bwide, 8, 1), NW_OK);
        ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&c, packed_backing + 1, 2, 1), NW_OK);
        ASSERT_EQ_STATUS(nw_gemm_i4_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f, a, b, 0.0f, c),
                         NW_INVALID_ARGUMENT);
        ASSERT(memcmp(saved, packed_backing, sizeof(saved)) == 0);
    }
    /* Zero-scale decode also rejects output overlap. */
    {
        float z[2] = {0.0f, 0.0f};
        nw_cvec_u8 alias;
        ASSERT_EQ_STATUS(nw_cvec_u8_from_span(&alias, (const nw_u8 *)(const void *)z, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, z, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_convert_u8_to_f32(alias, 0.0f, 128.0f, y), NW_INVALID_ARGUMENT);
    }
    /* A manually assembled mutable view is also validated on encode. */
    ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&x, bx, 2), NW_OK);
    vw.packed = (uint8_t *)(void *)packed_backing;
    vw.scale = packed_backing;
    vw.n = 2;
    vw.block = 2;
    ASSERT_EQ_STATUS(nw_convert_f32_to_i4(x, vw), NW_INVALID_ARGUMENT);
    ASSERT(memcmp(saved, packed_backing, sizeof(saved)) == 0);
    return 0;
}

static int test_i4_invalid_and_empty(void) {
    uint8_t packed[2] = {0xffu, 0xffu};
    float scales[2] = {11.0f, 13.0f};
    float in[3] = {1.0f, -1.0f, NAN};
    float out[3] = {17.0f, 19.0f, 23.0f};
    float dot = 29.0f;
    nw_vec_i4 v;
    nw_cvec_f32 x;
    nw_vec_f32 y;
    nw_cmat_i4 a;
    nw_cmat_f32 b;
    nw_mat_f32 c;
    nw_cmat_f16 h;
    nw_cmat_bf16 bh;
    nw_cmat_i8 qi;
    nw_cmat_u8 qu;
    ASSERT_EQ_STATUS(nw_vec_i4_make(&v, packed, 2, scales, 2, 3, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&x, in, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, out, 3), NW_OK);
    ASSERT_EQ_STATUS(nw_convert_f32_to_i4(x, v), NW_NONFINITE);
    ASSERT(packed[0] == 0xffu && packed[1] == 0xffu);
    ASSERT(scales[0] == 11.0f && scales[1] == 13.0f);
    in[2] = FLT_TRUE_MIN;
    ASSERT_EQ_STATUS(nw_convert_f32_to_i4(x, v), NW_OK);
    ASSERT((packed[1] & 0xf0u) == 0);
    ASSERT(scales[1] > 0.0f);
    scales[1] = NAN;
    ASSERT_EQ_STATUS(nw_convert_i4_to_f32(nw_vec_i4_as_const(v), y), NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_dot_i4_f32(nw_vec_i4_as_const(v), x, &dot), NW_INVALID_ARGUMENT);
    ASSERT(out[0] == 17.0f && out[1] == 19.0f && out[2] == 23.0f && dot == 29.0f);
    ASSERT_EQ_STATUS(nw_cmat_i4_make(&a, packed, 2, scales, 2, 2, 2, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&x, in, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_from_span(&y, out, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_cmat_f32_from_rowmajor(&b, in, 2, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&c, out, 2, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_gemv_i4_f32(NW_NO_TRANS, 1.0f, a, x, 0.0f, y), NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_gemv_i4_f32(NW_TRANS, 1.0f, a, x, 0.0f, y), NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_gemm_i4_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f, a, b, 0.0f, c), NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_gemm_i4_f32(NW_TRANS, NW_NO_TRANS, 1.0f, a, b, 0.0f, c), NW_INVALID_ARGUMENT);
    ASSERT(out[0] == 17.0f && out[1] == 19.0f);
    ASSERT_EQ_STATUS(nw_gemv_i4_f32(NW_NO_TRANS, 0.0f, a, x, 2.0f, y), NW_OK);
    ASSERT(out[0] == 34.0f && out[1] == 38.0f);
    /* Empty contracted dimension: beta-only, including NULL empty views. */
    ASSERT_EQ_STATUS(nw_cmat_i4_make(&a, NULL, 0, NULL, 0, 2, 0, 32), NW_OK);
    ASSERT_EQ_STATUS(nw_cmat_f16_from_rowmajor(&h, NULL, 2, 0), NW_OK);
    ASSERT_EQ_STATUS(nw_cmat_bf16_from_rowmajor(&bh, NULL, 2, 0), NW_OK);
    ASSERT_EQ_STATUS(nw_cmat_i8_from_rowmajor(&qi, NULL, 2, 0), NW_OK);
    ASSERT_EQ_STATUS(nw_cmat_u8_from_rowmajor(&qu, NULL, 2, 0), NW_OK);
    ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&x, NULL, 0), NW_OK);
    ASSERT_EQ_STATUS(nw_cmat_f32_from_rowmajor(&b, NULL, 0, 1), NW_OK);
    ASSERT_EQ_STATUS(nw_gemv_f16_f32(NW_NO_TRANS, 1.0f, h, x, 0.0f, y), NW_OK);
    ASSERT(out[0] == 0.0f && out[1] == 0.0f);
    out[0] = 1.0f; out[1] = 2.0f;
    ASSERT_EQ_STATUS(nw_gemv_bf16_f32(NW_NO_TRANS, 1.0f, bh, x, 2.0f, y), NW_OK);
    ASSERT(out[0] == 2.0f && out[1] == 4.0f);
    ASSERT_EQ_STATUS(nw_gemm_i8_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f, qi, 1.0f, b, 2.0f, c), NW_OK);
    ASSERT_EQ_STATUS(nw_gemm_u8_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f, qu, 1.0f, 128.0f, b, 2.0f, c), NW_OK);
    ASSERT_EQ_STATUS(nw_gemm_i4_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f, a, b, 2.0f, c), NW_OK);
    ASSERT(out[0] == 16.0f && out[1] == 32.0f);
    return 0;
}

/* D033: independently compute each code's contribution; exercise every
 * tail length, unaligned starts, signed extremes and fractional zero points. */
static int test_quant_simd(void) {
    enum { N = 259 };
    nw_i8 a[N];
    nw_u8 u[N];
    float x[N];
    uint8_t packed[(N+1)/2];
    float scales[(N+31)/32];
    memset(packed, 0, sizeof(packed));
    for (size_t i = 0; i < N; ++i) {
        a[i] = (nw_i8)((int)((i*97u+53u)%256u)-128);
        u[i] = (nw_u8)((i*151u+131u)%256u);
        x[i] = (float)((int)((i*37u)%211u)-105)/107.0f;
    }
    for (size_t n = 0; n < N; ++n) {
        nw_cvec_i8 av;
        nw_cvec_u8 uv;
        nw_cvec_f32 xv;
        nw_cvec_i4 qv;
        float got;
        double ri = 0.0, ru = 0.0, r4 = 0.0;
        double ni = 0.0, nu = 0.0, n4 = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double di = (double)a[i+1] * (double)x[i+1] * 0.25;
            double du = ((double)u[i+1]-129.375) * (double)x[i+1] * 0.125;
            int code = (int)((i*13u+3u)%16u)-8;
            double d4;
            scales[i/32u] = (i/32u)%3u == 1u ? 0.0f : (float)(1u+i/32u)/17.0f;
            nw_i4_set(packed, i, (int8_t)code);
            d4 = (double)code * (double)x[i+1] * (double)scales[i/32u];
            ri += di; ni += fabs(di);
            ru += du; nu += fabs(du);
            r4 += d4; n4 += fabs(d4);
        }
        ASSERT_EQ_STATUS(nw_cvec_i8_from_span(&av, a+1, n), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_u8_from_span(&uv, u+1, n), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&xv, x+1, n), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_i4_make(&qv, packed, nw_i4_packed_bytes(n), scales,
                                        nw_i4_scale_count(n, 32), n, 32), NW_OK);
        ASSERT_EQ_STATUS(nw_dot_i8_f32(av, xv, 0.25f, &got), NW_OK);
        ASSERT_NEAR(got, ri, 1e-5*(1.0+ni));
        ASSERT_EQ_STATUS(nw_dot_u8_f32(uv, xv, 0.125f, 129.375f, &got), NW_OK);
        ASSERT_NEAR(got, ru, 1e-5*(1.0+nu));
        ASSERT_EQ_STATUS(nw_dot_i4_f32(qv, xv, &got), NW_OK);
        ASSERT_NEAR(got, r4, 1e-5*(1.0+n4));
    }
    /* An enormous scale with tiny x: scale-after-dot is finite even
     * though pre-scaling the nibble would overflow. */
    {
        nw_cvec_i4 qv;
        nw_cvec_f32 xv;
        float got;
        memset(packed, 0x77, 16);
        for (size_t i = 0; i < 32u; ++i) x[i] = 1.0f/1024.0f;
        scales[0] = FLT_MAX;
        ASSERT_EQ_STATUS(nw_cvec_i4_make(&qv, packed, 16, scales, 1, 32, 32), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&xv, x, 32), NW_OK);
        ASSERT_EQ_STATUS(nw_dot_i4_f32(qv, xv, &got), NW_OK);
        ASSERT(got == (224.0f/1024.0f)*FLT_MAX);
#if defined(__unix__) || defined(__APPLE__)
        {
            long ps = sysconf(_SC_PAGESIZE);
            void *guard;
            ASSERT(ps > 0);
            guard = mmap(NULL, (size_t)ps, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            ASSERT(guard != MAP_FAILED);
            qv.packed = (const uint8_t *)guard;
            xv.data = (const float *)guard;
            scales[0] = 0.0f;
            ASSERT_EQ_STATUS(nw_dot_i4_f32(qv, xv, &got), NW_OK);
            ASSERT(got == 0.0f);
            munmap(guard, (size_t)ps);
        }
#endif
    }
    return 0;
}

/* Place the last readable element immediately before a protected page.
 * Over-reading a short tail in an unaligned vector load must fault here,
 * including loads of unused padding bytes in an odd INT4 tail. */
static int test_quant_guard_tails(void) {
#if defined(__unix__) || defined(__APPLE__)
    long ps = sysconf(_SC_PAGESIZE);
    uint8_t *q, *u;
    float *x;
    ASSERT(ps >= 1024);
    q = (uint8_t *)mmap(NULL, (size_t)ps*2u, PROT_READ|PROT_WRITE,
                        MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    u = (uint8_t *)mmap(NULL, (size_t)ps*2u, PROT_READ|PROT_WRITE,
                        MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    x = (float *)mmap(NULL, (size_t)ps*2u, PROT_READ|PROT_WRITE,
                      MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    ASSERT(q != MAP_FAILED && u != MAP_FAILED && x != MAP_FAILED);
    ASSERT(mprotect(q+ps, (size_t)ps, PROT_NONE) == 0);
    ASSERT(mprotect(u+ps, (size_t)ps, PROT_NONE) == 0);
    ASSERT(mprotect((uint8_t *)x+ps, (size_t)ps, PROT_NONE) == 0);
    for (size_t n = 1; n <= 129u; ++n) {
        nw_cvec_i8 av, bv;
        nw_cvec_u8 uv;
        nw_cvec_f32 xv;
        nw_cvec_i4 qv;
        int64_t r;
        float sc[5] = {1, 1, 1, 1, 1}, got;
        size_t bytes = nw_i4_packed_bytes(n);
        uint8_t *codes = q+(size_t)ps-n, *p = u+(size_t)ps-n;
        float *f = (float *)((uint8_t *)x+ps)-n;
        memset(codes, 0x7f, n);
        memset(p, 0x7f, n);
        for (size_t i = 0; i < n; ++i) f[i] = 1.0f;
        ASSERT_EQ_STATUS(nw_cvec_i8_from_span(&av, (const nw_i8 *)codes, n), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_i8_from_span(&bv, (const nw_i8 *)p, n), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_u8_from_span(&uv, p, n), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&xv, f, n), NW_OK);
        ASSERT_EQ_STATUS(nw_dot_i8_f32(av, xv, 1.0f, &got), NW_OK);
        ASSERT(got == 127.0f*(float)n);
        ASSERT_EQ_STATUS(nw_dot_u8_f32(uv, xv, 1.0f, 1.0f, &got), NW_OK);
        ASSERT(got == 126.0f*(float)n);
        ASSERT_EQ_STATUS(nw_dot_i8_i8(av, bv, &r), NW_OK);
        ASSERT(r == INT64_C(16129)*(int64_t)n);
        p = u+(size_t)ps-bytes;
        memset(p, 0x87, bytes);
        ASSERT_EQ_STATUS(nw_cvec_i4_make(&qv, p, bytes, sc,
                                        nw_i4_scale_count(n, 32), n, 32), NW_OK);
        ASSERT_EQ_STATUS(nw_dot_i4_f32(qv, xv, &got), NW_OK);
        ASSERT(got == -(float)(n/2u) + (n%2u ? 7.0f : 0.0f));
    }
    munmap(q, (size_t)ps*2u); munmap(u, (size_t)ps*2u); munmap(x, (size_t)ps*2u);
#endif
    return 0;
}

static int test_quant_exact_i8(void) {
    /* More than INT32_MAX at the worst-case product: catches reductions
     * that silently wrap a 32-bit total. Also stress all SIMD tails. */
    enum { N = 131137 };
    nw_i8 *a = (nw_i8 *)malloc(N), *b = (nw_i8 *)malloc(N);
    nw_cvec_i8 av, bv;
    int64_t r = 0, sum = 0;
    ASSERT(a && b);
    memset(a, 0x80, N);
    memset(b, 0x80, N);
    ASSERT_EQ_STATUS(nw_cvec_i8_from_span(&av, a, N), NW_OK);
    ASSERT_EQ_STATUS(nw_cvec_i8_from_span(&bv, b, N), NW_OK);
    ASSERT_EQ_STATUS(nw_dot_i8_i8(av, bv, &r), NW_OK);
    ASSERT(r == INT64_C(16384)*N);
    for (size_t i = 0; i < N; ++i) {
        a[i] = (nw_i8)((int)((i*137u+21u)%256u)-128);
        b[i] = (nw_i8)((int)((i*79u+i/256u)%256u)-128);
        sum += (int64_t)a[i]*(int64_t)b[i];
    }
    ASSERT_EQ_STATUS(nw_dot_i8_i8(av, bv, &r), NW_OK);
    ASSERT(r == sum);
    sum = 0;
    av.data = a+1; bv.data = b+1;
    for (size_t n = 0; n < 257u; ++n) {
        av.n = bv.n = n;
        ASSERT_EQ_STATUS(nw_dot_i8_i8(av, bv, &r), NW_OK);
        ASSERT(r == sum);
        sum += (int64_t)a[n+1]*(int64_t)b[n+1];
    }
    av.n = bv.n = 23;
    av.stride = 2; bv.stride = 0;
    sum = 0;
    for (size_t i = 0; i < av.n; ++i) sum += (int64_t)a[1+2*i]*(int64_t)b[1];
    ASSERT_EQ_STATUS(nw_dot_i8_i8(av, bv, &r), NW_OK);
    ASSERT(r == sum);
    av.n = 24;
    ASSERT_EQ_STATUS(nw_dot_i8_i8(av, bv, &r), NW_INVALID_SHAPE);
    ASSERT(r == sum);
#if SIZE_MAX > INT64_MAX / 16384
    av.n = bv.n = (size_t)(INT64_MAX/16384) + 1u;
    ASSERT_EQ_STATUS(nw_dot_i8_i8(av, bv, &r), NW_OVERFLOW);
    ASSERT(r == sum);
#endif
    free(a); free(b);
    return 0;
}

/* GEMM uses the same contiguous reduction with transposed B storage.
 * Exercise an odd row pitch in packed i4 and nontrivial alpha/beta. */
static int test_quant_simd_gemm(void) {
    enum { M = 3, K = 67, N = 4, NB = (K+31)/32, BYTES = (K+1)/2 };
    nw_i8 a[M*K];
    nw_u8 u[M*K];
    uint8_t q4[M*BYTES];
    float sc[M*NB], b[N*K], c[M*N];
    nw_cmat_i8 av;
    nw_cmat_u8 uv;
    nw_cmat_i4 qv;
    nw_cmat_f32 bv;
    nw_mat_f32 cv;
    double ri[M*N], ru[M*N], r4[M*N];
    memset(q4, 0, sizeof(q4));
    for (size_t i = 0; i < M; ++i) {
        for (size_t k = 0; k < K; ++k) {
            a[i*K+k] = (nw_i8)((int)((i*41u+k*83u)%256u)-128);
            u[i*K+k] = (nw_u8)((i*31u+k*103u)%256u);
            sc[i*NB+k/32u] = k/32u == 1u ? 0.0f : (float)(i+1u)/8.0f;
            nw_i4_set(q4+i*BYTES, k, (int8_t)((int)((i*3u+k*11u)%16u)-8));
        }
    }
    for (size_t j = 0; j < N; ++j)
        for (size_t k = 0; k < K; ++k)
            b[j*K+k] = (float)((int)((j*17u+k*23u)%131u)-65)/64.0f;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            double si = 0.0, su = 0.0, s4 = 0.0;
            for (size_t k = 0; k < K; ++k) {
                si += (double)a[i*K+k]*(double)b[j*K+k]*0.125;
                su += ((double)u[i*K+k]-130.25)*(double)b[j*K+k]*0.25;
                s4 += (double)((int)((i*3u+k*11u)%16u)-8)*(double)sc[i*NB+k/32u]*(double)b[j*K+k];
            }
            ri[i*N+j] = -0.5*si+2.0;
            ru[i*N+j] = -0.5*su+2.0;
            r4[i*N+j] = -0.5*s4+2.0;
        }
    }
    ASSERT_EQ_STATUS(nw_cmat_i8_from_rowmajor(&av, a, M, K), NW_OK);
    ASSERT_EQ_STATUS(nw_cmat_u8_from_rowmajor(&uv, u, M, K), NW_OK);
    ASSERT_EQ_STATUS(nw_cmat_i4_make(&qv, q4, sizeof(q4), sc, M*NB, M, K, 32), NW_OK);
    ASSERT_EQ_STATUS(nw_cmat_f32_from_rowmajor(&bv, b, N, K), NW_OK);
    ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&cv, c, M, N), NW_OK);
    for (size_t i = 0; i < M*N; ++i) c[i] = 4.0f;
    ASSERT_EQ_STATUS(nw_gemm_i8_f32(NW_NO_TRANS, NW_TRANS, -0.5f, av, 0.125f, bv, 0.5f, cv), NW_OK);
    for (size_t i = 0; i < M*N; ++i) { ASSERT_NEAR(c[i], ri[i], 1e-4); c[i] = 4.0f; }
    ASSERT_EQ_STATUS(nw_gemm_u8_f32(NW_NO_TRANS, NW_TRANS, -0.5f, uv, 0.25f, 130.25f, bv, 0.5f, cv), NW_OK);
    for (size_t i = 0; i < M*N; ++i) { ASSERT_NEAR(c[i], ru[i], 1e-4); c[i] = 4.0f; }
    ASSERT_EQ_STATUS(nw_gemm_i4_f32(NW_NO_TRANS, NW_TRANS, -0.5f, qv, bv, 0.5f, cv), NW_OK);
    for (size_t i = 0; i < M*N; ++i) ASSERT_NEAR(c[i], r4[i], 1e-4);
    return 0;
}

static int test_quant_integer_gemv(void) {
    enum { K = 129, M = 3 };
    nw_i8 a[M*K], x[K];
    float y[M*2], ref[M];
    nw_cmat_i8 av;
    nw_cvec_i8 xv;
    nw_vec_f32 yv;
    for (size_t k = 0; k < K; ++k) x[k] = (nw_i8)((int)(k*107u%256u)-128);
    for (size_t i = 0; i < M; ++i) {
        int64_t s = 0;
        for (size_t k = 0; k < K; ++k) {
            a[i*K+k] = (nw_i8)((int)((i*11u+k*173u)%256u)-128);
            s += (int64_t)a[i*K+k]*(int64_t)x[k];
        }
        y[i*2u] = 4.0f;
        y[i*2u+1u] = -19.0f;
        ref[i] = (float)(-0.5*0.125*0.25*(double)s+2.0);
    }
    ASSERT_EQ_STATUS(nw_cmat_i8_from_rowmajor(&av, a, M, K), NW_OK);
    ASSERT_EQ_STATUS(nw_cvec_i8_from_span(&xv, x, K), NW_OK);
    ASSERT_EQ_STATUS(nw_vec_f32_make(&yv, y, M*2u, 0, M, 2), NW_OK);
    ASSERT_EQ_STATUS(nw_gemv_i8_i8_f32(NW_NO_TRANS, -0.5f, av, 0.125f, xv,
                                      0.25f, 0.5f, yv), NW_OK);
    for (size_t i = 0; i < M; ++i) {
        ASSERT(y[2*i] == ref[i]); ASSERT(y[2*i+1] == -19.0f);
    }
    ASSERT_EQ_STATUS(nw_gemv_i8_i8_f32(NW_NO_TRANS, 1.0f, av, NAN, xv,
                                      0.25f, 0.0f, yv), NW_INVALID_ARGUMENT);
    for (size_t i = 0; i < M; ++i) ASSERT(y[2*i] == ref[i]);
    ASSERT_EQ_STATUS(nw_gemv_i8_i8_f32(NW_NO_TRANS, 1.0f, av, 0.0f, xv,
                                      0.25f, 0.0f, yv), NW_OK);
    for (size_t i = 0; i < M; ++i) ASSERT(y[2*i] == 0.0f);
    {
        nw_i8 a2[6] = {1, -2, 3, 4, -5, 6}, x2[2] = {-128, 127};
        float y2[3] = {NAN, NAN, NAN};
        ASSERT_EQ_STATUS(nw_cmat_i8_from_rowmajor(&av, a2, 2, 3), NW_OK);
        ASSERT_EQ_STATUS(nw_cvec_i8_from_span(&xv, x2, 2), NW_OK);
        ASSERT_EQ_STATUS(nw_vec_f32_from_span(&yv, y2, 3), NW_OK);
        ASSERT_EQ_STATUS(nw_gemv_i8_i8_f32(NW_TRANS, 1.0f, av, 1.0f, xv,
                                          1.0f, 0.0f, yv), NW_OK);
        ASSERT(y2[0] == 380.0f && y2[1] == -379.0f && y2[2] == 378.0f);
    }
    return 0;
}

int test_quant(void) {
    int q;
    size_t i;
    float out;
    float scale;

    if (test_quant_rounding() || test_quant_metadata() ||
        test_i4_geometry_and_alias() || test_i4_invalid_and_empty() ||
        test_quant_simd() || test_quant_guard_tails() || test_quant_exact_i8() ||
        test_quant_simd_gemm() || test_quant_integer_gemv()) {
        return 1;
    }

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
        {
            nw_cvec_i4 z;
            nw_cmat_i4 az;
            nw_cvec_f32 vx;
            nw_cmat_f32 bm;
            nw_mat_f32 cm;
            float sc[2] = {0.0f, 0.0f};
            ASSERT_EQ_STATUS(nw_cvec_i4_make(&z, (const uint8_t *)guard,
                                              (size_t)ps, sc, 1, 2, 2), NW_OK);
            ASSERT_EQ_STATUS(nw_cvec_f32_from_span(&vx, xbuf, 2), NW_OK);
            ASSERT_EQ_STATUS(nw_convert_i4_to_f32(z, y), NW_OK);
            ASSERT_EQ_STATUS(nw_dot_i4_f32(z, vx, &out), NW_OK);
            ASSERT(out == 0.0f && ybuf[0] == 0.0f && ybuf[1] == 0.0f);
            ASSERT_EQ_STATUS(nw_cmat_i4_make(&az, (const uint8_t *)guard,
                                              (size_t)ps, sc, 2, 2, 2, 2), NW_OK);
            ASSERT_EQ_STATUS(nw_gemv_i4_f32(NW_NO_TRANS, 1.0f, az, vx, 0.0f, y), NW_OK);
            ASSERT_EQ_STATUS(nw_gemv_i4_f32(NW_TRANS, 1.0f, az, vx, 0.0f, y), NW_OK);
            ASSERT_EQ_STATUS(nw_cmat_f32_from_rowmajor(&bm, xbuf, 2, 1), NW_OK);
            ASSERT_EQ_STATUS(nw_mat_f32_from_rowmajor(&cm, ybuf, 2, 1), NW_OK);
            ASSERT_EQ_STATUS(nw_gemm_i4_f32(NW_NO_TRANS, NW_NO_TRANS, 1.0f, az, bm, 0.0f, cm), NW_OK);
            ASSERT_EQ_STATUS(nw_gemm_i4_f32(NW_TRANS, NW_NO_TRANS, 1.0f, az, bm, 0.0f, cm), NW_OK);
            ASSERT(ybuf[0] == 0.0f && ybuf[1] == 0.0f);
            /* Alpha zero must also skip scale metadata, not just codes. */
            az.scale = (const float *)guard;
            ybuf[0] = 1.0f;
            ybuf[1] = 2.0f;
            ASSERT_EQ_STATUS(nw_gemv_i4_f32(NW_NO_TRANS, 0.0f, az, vx, 2.0f, y), NW_OK);
            ASSERT_EQ_STATUS(nw_gemm_i4_f32(NW_NO_TRANS, NW_NO_TRANS, 0.0f, az, bm, 2.0f, cm), NW_OK);
            ASSERT(ybuf[0] == 4.0f && ybuf[1] == 8.0f);
        }
        munmap(guard, (size_t)ps);
    }
#endif

    printf("PASS test_quant\n");
    return 0;
}
