/*
 * Included repeatedly from convert.h.
 * Requires:
 *   NW_SRC_SCALAR  source element type
 *   NW_DST_SCALAR  dest element type
 *   NW_SRC_SFX     source suffix (f16, bf16, f32)
 *   NW_DST_SFX     dest suffix
 *   NW_CVT(x)      scalar convert source -> dest
 * Optional:
 *   NW_CVT_UNIT(dst, src, n)  unit-stride bulk convert
 */

#ifndef NW_SRC_SCALAR
#  error "NW_SRC_SCALAR must be defined before including convert_gen.h"
#endif
#ifndef NW_DST_SCALAR
#  error "NW_DST_SCALAR must be defined before including convert_gen.h"
#endif
#ifndef NW_SRC_SFX
#  error "NW_SRC_SFX must be defined before including convert_gen.h"
#endif
#ifndef NW_DST_SFX
#  error "NW_DST_SFX must be defined before including convert_gen.h"
#endif
#ifndef NW_CVT
#  error "NW_CVT must be defined before including convert_gen.h"
#endif

#ifndef NW_CVT_UNIT
#  define NW_CVT_UNIT_DEFAULT_ 1
#  define NW_CVT_UNIT(dst, src, n) do { \
        size_t nw_cvt_i_; \
        for (nw_cvt_i_ = 0; nw_cvt_i_ < (n); ++nw_cvt_i_) { \
            (dst)[nw_cvt_i_] = NW_CVT((src)[nw_cvt_i_]); \
        } \
    } while (0)
#endif

#define NW_SRC_CVEC NW_PASTE2(nw_cvec_, NW_SRC_SFX)
#define NW_DST_VEC  NW_PASTE2(nw_vec_, NW_DST_SFX)
#define NW_SRC_CMAT NW_PASTE2(nw_cmat_, NW_SRC_SFX)
#define NW_DST_MAT  NW_PASTE2(nw_mat_, NW_DST_SFX)
#define NW_CONVERT  NW_PASTE4(nw_convert_, NW_SRC_SFX, _to_, NW_DST_SFX)
#define NW_CONVERT_MAT NW_PASTE4(nw_convert_mat_, NW_SRC_SFX, _to_, NW_DST_SFX)

NW_INLINE nw_status NW_CONVERT(NW_SRC_CVEC x, NW_DST_VEC y) {
    nw_status st;
    size_t i;
    if (x.stride < 0 || y.stride < 0) {
        return NW_UNSUPPORTED;
    }
    st = nw_writable_vec_ok(y.n, y.stride);
    if (st != NW_OK) {
        return st;
    }
    if (x.n > 0 && x.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    if (y.n > 0 && y.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    if (x.n != y.n) {
        return NW_INVALID_SHAPE;
    }
    if (x.n == 0) {
        return NW_OK;
    }
    if (nw_strided_byte_span_overlap(x.data, x.n, x.stride, sizeof(NW_SRC_SCALAR),
                                     y.data, y.n, y.stride, sizeof(NW_DST_SCALAR))) {
        return NW_INVALID_ARGUMENT;
    }
    if (x.stride == 1 && y.stride == 1) {
        NW_CVT_UNIT(y.data, x.data, x.n);
        return NW_OK;
    }
    for (i = 0; i < x.n; ++i) {
        y.data[(size_t)i * (size_t)y.stride] = NW_CVT(x.data[(size_t)i * (size_t)x.stride]);
    }
    return NW_OK;
}

NW_INLINE nw_status NW_CONVERT_MAT(NW_SRC_CMAT x, NW_DST_MAT y) {
    nw_status st;
    size_t i;
    size_t j;
    size_t n_elem;
    if (x.rs < 0 || x.cs < 0 || y.rs < 0 || y.cs < 0) {
        return NW_UNSUPPORTED;
    }
    st = nw_writable_mat_ok(y.rows, y.cols, y.rs, y.cs);
    if (st != NW_OK) {
        return st;
    }
    if ((x.rows > 0 && x.cols > 0) && x.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    if ((y.rows > 0 && y.cols > 0) && y.data == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    if (x.rows != y.rows || x.cols != y.cols) {
        return NW_INVALID_SHAPE;
    }
    if (x.rows == 0 || x.cols == 0) {
        return NW_OK;
    }
    if (nw_rect_byte_span_overlap(x.data, x.rows, x.cols, x.rs, x.cs, sizeof(NW_SRC_SCALAR),
                                  y.data, y.rows, y.cols, y.rs, y.cs, sizeof(NW_DST_SCALAR))) {
        return NW_INVALID_ARGUMENT;
    }
    if (x.cols <= (size_t)PTRDIFF_MAX && y.cols <= (size_t)PTRDIFF_MAX &&
        x.rs == (ptrdiff_t)x.cols && x.cs == 1 &&
        y.rs == (ptrdiff_t)y.cols && y.cs == 1 &&
        nw_mul_size(x.rows, x.cols, &n_elem) == NW_OK) {
        NW_CVT_UNIT(y.data, x.data, n_elem);
        return NW_OK;
    }
    if (x.rows <= (size_t)PTRDIFF_MAX && y.rows <= (size_t)PTRDIFF_MAX &&
        x.rs == 1 && x.cs == (ptrdiff_t)x.rows &&
        y.rs == 1 && y.cs == (ptrdiff_t)y.rows &&
        nw_mul_size(x.rows, x.cols, &n_elem) == NW_OK) {
        NW_CVT_UNIT(y.data, x.data, n_elem);
        return NW_OK;
    }
    if (x.cs == 1 && y.cs == 1) {
        for (i = 0; i < x.rows; ++i) {
            NW_CVT_UNIT(y.data + (size_t)i * (size_t)y.rs,
                        x.data + (size_t)i * (size_t)x.rs,
                        x.cols);
        }
        return NW_OK;
    }
    if (x.rs == 1 && y.rs == 1) {
        for (j = 0; j < x.cols; ++j) {
            NW_CVT_UNIT(y.data + (size_t)j * (size_t)y.cs,
                        x.data + (size_t)j * (size_t)x.cs,
                        x.rows);
        }
        return NW_OK;
    }
    for (i = 0; i < x.rows; ++i) {
        for (j = 0; j < x.cols; ++j) {
            y.data[(size_t)i * (size_t)y.rs + (size_t)j * (size_t)y.cs] =
                NW_CVT(x.data[(size_t)i * (size_t)x.rs + (size_t)j * (size_t)x.cs]);
        }
    }
    return NW_OK;
}

#undef NW_SRC_CVEC
#undef NW_DST_VEC
#undef NW_SRC_CMAT
#undef NW_DST_MAT
#undef NW_CONVERT
#undef NW_CONVERT_MAT
#undef NW_SRC_SCALAR
#undef NW_DST_SCALAR
#undef NW_SRC_SFX
#undef NW_DST_SFX
#undef NW_CVT
#ifdef NW_CVT_UNIT_DEFAULT_
#  undef NW_CVT_UNIT_DEFAULT_
#endif
#undef NW_CVT_UNIT
