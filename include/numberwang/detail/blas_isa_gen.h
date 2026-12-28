/*
 * Included from blas_gen.h. Unit-stride real ISA kernels
 * (NEON / AVX-512 / AVX2). AVX-512 is selected before AVX2.
 * Returns 1 if the call was fully executed, 0 if the scalar path should run.
 * Does not mutate outputs when returning 0.
 */

#if NW_ISA_PREC == 32 && NW_HAS_NEON
#  define NW_ISA_OK 1
#  define NW_VLEN 4u
#  define nw_isa_v float32x4_t
#  define NW_VLOAD(p) vld1q_f32(p)
#  define NW_VSTORE(p, v) vst1q_f32((p), (v))
#  define NW_VDUP(x) vdupq_n_f32(x)
#  define NW_VZERO vdupq_n_f32(0.0f)
#  if NW_HAS_FMA
#    define NW_VFMA(acc, a, b) vfmaq_f32((acc), (a), (b))
#  else
#    define NW_VFMA(acc, a, b) vaddq_f32((acc), vmulq_f32((a), (b)))
#  endif
#  define NW_VMUL(a, b) vmulq_f32((a), (b))
NW_INLINE float nw_isa_hsum_f32(float32x4_t v) {
    float32x2_t s = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    return vget_lane_f32(vpadd_f32(s, s), 0);
}
#  define NW_VHADD(v) nw_isa_hsum_f32(v)

#elif NW_ISA_PREC == 64 && NW_HAS_NEON_F64
#  define NW_ISA_OK 1
#  define NW_VLEN 2u
#  define nw_isa_v float64x2_t
#  define NW_VLOAD(p) vld1q_f64(p)
#  define NW_VSTORE(p, v) vst1q_f64((p), (v))
#  define NW_VDUP(x) vdupq_n_f64(x)
#  define NW_VZERO vdupq_n_f64(0.0)
#  if NW_HAS_FMA
#    define NW_VFMA(acc, a, b) vfmaq_f64((acc), (a), (b))
#  else
#    define NW_VFMA(acc, a, b) vaddq_f64((acc), vmulq_f64((a), (b)))
#  endif
#  define NW_VMUL(a, b) vmulq_f64((a), (b))
NW_INLINE double nw_isa_hsum_f64(float64x2_t v) {
    return vgetq_lane_f64(v, 0) + vgetq_lane_f64(v, 1);
}
#  define NW_VHADD(v) nw_isa_hsum_f64(v)

#elif NW_ISA_PREC == 32 && NW_HAS_AVX512
#  define NW_ISA_OK 1
#  define NW_VLEN 16u
#  define nw_isa_v __m512
#  define NW_VLOAD(p) _mm512_loadu_ps(p)
#  define NW_VSTORE(p, v) _mm512_storeu_ps((p), (v))
#  define NW_VDUP(x) _mm512_set1_ps(x)
#  define NW_VZERO _mm512_setzero_ps()
#  define NW_VFMA(acc, a, b) _mm512_fmadd_ps((a), (b), (acc))
#  define NW_VMUL(a, b) _mm512_mul_ps((a), (b))
NW_INLINE float nw_isa_hsum_f32(__m512 v) {
    __m256 lo = _mm512_castps512_ps256(v);
    __m256 hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
    __m256 s256 = _mm256_add_ps(lo, hi);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(s256), _mm256_extractf128_ps(s256, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
#  define NW_VHADD(v) nw_isa_hsum_f32(v)
#  if NW_HAS_AVX2
#    define NW_VLEN2 8u
#    define nw_isa_v2 __m256
#    define NW_VLOAD2(p) _mm256_loadu_ps(p)
#    define NW_VSTORE2(p, v) _mm256_storeu_ps((p), (v))
#    define NW_VDUP2(x) _mm256_set1_ps(x)
#    define NW_VZERO2 _mm256_setzero_ps()
#    define NW_VFMA2(acc, a, b) _mm256_fmadd_ps((a), (b), (acc))
#    define NW_VMUL2(a, b) _mm256_mul_ps((a), (b))
NW_INLINE float nw_isa_hsum256_f32(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
#    define NW_VHADD2(v) nw_isa_hsum256_f32(v)
#  endif

#elif NW_ISA_PREC == 64 && NW_HAS_AVX512
#  define NW_ISA_OK 1
#  define NW_VLEN 8u
#  define nw_isa_v __m512d
#  define NW_VLOAD(p) _mm512_loadu_pd(p)
#  define NW_VSTORE(p, v) _mm512_storeu_pd((p), (v))
#  define NW_VDUP(x) _mm512_set1_pd(x)
#  define NW_VZERO _mm512_setzero_pd()
#  define NW_VFMA(acc, a, b) _mm512_fmadd_pd((a), (b), (acc))
#  define NW_VMUL(a, b) _mm512_mul_pd((a), (b))
NW_INLINE double nw_isa_hsum_f64(__m512d v) {
    __m256d lo = _mm512_castpd512_pd256(v);
    __m256d hi = _mm512_extractf64x4_pd(v, 1);
    __m256d s256 = _mm256_add_pd(lo, hi);
    __m128d s = _mm_add_pd(_mm256_castpd256_pd128(s256), _mm256_extractf128_pd(s256, 1));
    s = _mm_add_sd(s, _mm_unpackhi_pd(s, s));
    return _mm_cvtsd_f64(s);
}
#  define NW_VHADD(v) nw_isa_hsum_f64(v)
#  if NW_HAS_AVX2
#    define NW_VLEN2 4u
#    define nw_isa_v2 __m256d
#    define NW_VLOAD2(p) _mm256_loadu_pd(p)
#    define NW_VSTORE2(p, v) _mm256_storeu_pd((p), (v))
#    define NW_VDUP2(x) _mm256_set1_pd(x)
#    define NW_VZERO2 _mm256_setzero_pd()
#    define NW_VFMA2(acc, a, b) _mm256_fmadd_pd((a), (b), (acc))
#    define NW_VMUL2(a, b) _mm256_mul_pd((a), (b))
NW_INLINE double nw_isa_hsum256_f64(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    s = _mm_add_sd(s, _mm_unpackhi_pd(s, s));
    return _mm_cvtsd_f64(s);
}
#    define NW_VHADD2(v) nw_isa_hsum256_f64(v)
#  endif

#elif NW_ISA_PREC == 32 && NW_HAS_AVX2
#  define NW_ISA_OK 1
#  define NW_VLEN 8u
#  define nw_isa_v __m256
#  define NW_VLOAD(p) _mm256_loadu_ps(p)
#  define NW_VSTORE(p, v) _mm256_storeu_ps((p), (v))
#  define NW_VDUP(x) _mm256_set1_ps(x)
#  define NW_VZERO _mm256_setzero_ps()
#  if NW_HAS_FMA
#    define NW_VFMA(acc, a, b) _mm256_fmadd_ps((a), (b), (acc))
#  else
#    define NW_VFMA(acc, a, b) _mm256_add_ps((acc), _mm256_mul_ps((a), (b)))
#  endif
#  define NW_VMUL(a, b) _mm256_mul_ps((a), (b))
NW_INLINE float nw_isa_hsum_f32( __m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
#  define NW_VHADD(v) nw_isa_hsum_f32(v)

#elif NW_ISA_PREC == 64 && NW_HAS_AVX2
#  define NW_ISA_OK 1
#  define NW_VLEN 4u
#  define nw_isa_v __m256d
#  define NW_VLOAD(p) _mm256_loadu_pd(p)
#  define NW_VSTORE(p, v) _mm256_storeu_pd((p), (v))
#  define NW_VDUP(x) _mm256_set1_pd(x)
#  define NW_VZERO _mm256_setzero_pd()
#  if NW_HAS_FMA
#    define NW_VFMA(acc, a, b) _mm256_fmadd_pd((a), (b), (acc))
#  else
#    define NW_VFMA(acc, a, b) _mm256_add_pd((acc), _mm256_mul_pd((a), (b)))
#  endif
#  define NW_VMUL(a, b) _mm256_mul_pd((a), (b))
NW_INLINE double nw_isa_hsum_f64(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    s = _mm_add_sd(s, _mm_unpackhi_pd(s, s));
    return _mm_cvtsd_f64(s);
}
#  define NW_VHADD(v) nw_isa_hsum_f64(v)
#endif

/* size_t `i + vlen <= n` wraps; GCC 15 -Waggressive-loop-optimizations
 * treats that overflow as UB when the loop is inlined (wangbench axpy). */
#define NW_ISA_TRIP(i, n, vlen) ((i) < (n) && ((n) - (i)) >= (size_t)(vlen))

NW_INLINE int NW_PASTE2(nw_axpy_try_isa_, NW_SFX)(NW_SCALAR alpha, NW_CVEC x, NW_VEC y) {
#ifdef NW_ISA_OK
    size_t i;
    size_t n = x.n;
    nw_isa_v va;
    const NW_SCALAR *xp;
    NW_SCALAR *yp;
    if (x.stride != 1 || y.stride != 1) {
        return 0;
    }
    xp = x.data;
    yp = y.data;
    va = NW_VDUP(alpha);
    i = 0;
    for (; NW_ISA_TRIP(i, n, NW_VLEN); i += NW_VLEN) {
        nw_isa_v vx = NW_VLOAD(xp + i);
        nw_isa_v vy = NW_VLOAD(yp + i);
        NW_VSTORE(yp + i, NW_VFMA(vy, va, vx));
    }
#ifdef NW_VLEN2
    {
        nw_isa_v2 va2 = NW_VDUP2(alpha);
        for (; NW_ISA_TRIP(i, n, NW_VLEN2); i += NW_VLEN2) {
            nw_isa_v2 vx = NW_VLOAD2(xp + i);
            nw_isa_v2 vy = NW_VLOAD2(yp + i);
            NW_VSTORE2(yp + i, NW_VFMA2(vy, va2, vx));
        }
    }
#endif
    for (; i < n; ++i) {
        yp[i] = NW_ADD(yp[i], NW_MUL(alpha, xp[i]));
    }
    return 1;
#else
    (void)alpha;
    (void)x;
    (void)y;
    return 0;
#endif
}

NW_INLINE int NW_PASTE2(nw_scal_try_isa_, NW_SFX)(NW_SCALAR alpha, NW_VEC x) {
#ifdef NW_ISA_OK
    size_t i;
    size_t n = x.n;
    nw_isa_v va;
    NW_SCALAR *xp;
    if (x.stride != 1) {
        return 0;
    }
    xp = x.data;
    va = NW_VDUP(alpha);
    i = 0;
    for (; NW_ISA_TRIP(i, n, NW_VLEN); i += NW_VLEN) {
        NW_VSTORE(xp + i, NW_VMUL(va, NW_VLOAD(xp + i)));
    }
#ifdef NW_VLEN2
    {
        nw_isa_v2 va2 = NW_VDUP2(alpha);
        for (; NW_ISA_TRIP(i, n, NW_VLEN2); i += NW_VLEN2) {
            NW_VSTORE2(xp + i, NW_VMUL2(va2, NW_VLOAD2(xp + i)));
        }
    }
#endif
    for (; i < n; ++i) {
        xp[i] = NW_MUL(alpha, xp[i]);
    }
    return 1;
#else
    (void)alpha;
    (void)x;
    return 0;
#endif
}

NW_INLINE int NW_PASTE2(nw_fill_try_isa_, NW_SFX)(NW_VEC y, NW_SCALAR alpha) {
#ifdef NW_ISA_OK
    size_t i;
    size_t n = y.n;
    nw_isa_v va;
    NW_SCALAR *yp;
    if (y.stride != 1) {
        return 0;
    }
    yp = y.data;
    if (NW_IS_ZERO(alpha)) {
        memset(yp, 0, n * sizeof(NW_SCALAR));
        return 1;
    }
    va = NW_VDUP(alpha);
    i = 0;
    for (; NW_ISA_TRIP(i, n, NW_VLEN); i += NW_VLEN) {
        NW_VSTORE(yp + i, va);
    }
#ifdef NW_VLEN2
    {
        nw_isa_v2 va2 = NW_VDUP2(alpha);
        for (; NW_ISA_TRIP(i, n, NW_VLEN2); i += NW_VLEN2) {
            NW_VSTORE2(yp + i, va2);
        }
    }
#endif
    for (; i < n; ++i) {
        yp[i] = alpha;
    }
    return 1;
#else
    (void)y;
    (void)alpha;
    return 0;
#endif
}

NW_INLINE int NW_PASTE2(nw_dotu_try_isa_, NW_SFX)(NW_CVEC x, NW_CVEC y, NW_SCALAR *out) {
#ifdef NW_ISA_OK
    size_t i;
    size_t n = x.n;
    nw_isa_v vacc;
    const NW_SCALAR *xp;
    const NW_SCALAR *yp;
    NW_SCALAR acc;
    if (x.stride != 1 || y.stride != 1) {
        return 0;
    }
    xp = x.data;
    yp = y.data;
    vacc = NW_VZERO;
    i = 0;
    for (; NW_ISA_TRIP(i, n, NW_VLEN); i += NW_VLEN) {
        vacc = NW_VFMA(vacc, NW_VLOAD(xp + i), NW_VLOAD(yp + i));
    }
    acc = NW_VHADD(vacc);
#ifdef NW_VLEN2
    {
        nw_isa_v2 vacc2 = NW_VZERO2;
        for (; NW_ISA_TRIP(i, n, NW_VLEN2); i += NW_VLEN2) {
            vacc2 = NW_VFMA2(vacc2, NW_VLOAD2(xp + i), NW_VLOAD2(yp + i));
        }
        acc = NW_ADD(acc, NW_VHADD2(vacc2));
    }
#endif
    for (; i < n; ++i) {
        acc = NW_ADD(acc, NW_MUL(xp[i], yp[i]));
    }
    *out = acc;
    return 1;
#else
    (void)x;
    (void)y;
    (void)out;
    return 0;
#endif
}

NW_INLINE int NW_PASTE2(nw_gemv_try_isa_, NW_SFX)(nw_trans trans, NW_SCALAR alpha, NW_CMAT a,
                                                   NW_CVEC x, NW_SCALAR beta, NW_VEC y) {
#ifdef NW_ISA_OK
    NW_CMAT aop;
    int conj;
    size_t i;
    size_t k;
    if (x.stride != 1 || y.stride != 1) {
        return 0;
    }
    if (NW_PASTE2(nw_cmat_effective_, NW_SFX)(a, trans, &aop, &conj) != NW_OK) {
        return 0;
    }
    (void)conj;
    if (aop.cs == 1) {
        for (i = 0; i < aop.rows; ++i) {
            const NW_SCALAR *row = aop.data + (size_t)i * (size_t)aop.rs;
            NW_SCALAR acc;
            size_t j = 0;
            nw_isa_v vacc = NW_VZERO;
            for (; NW_ISA_TRIP(j, aop.cols, NW_VLEN); j += NW_VLEN) {
                vacc = NW_VFMA(vacc, NW_VLOAD(row + j), NW_VLOAD(x.data + j));
            }
            acc = NW_VHADD(vacc);
#ifdef NW_VLEN2
            {
                nw_isa_v2 vacc2 = NW_VZERO2;
                for (; NW_ISA_TRIP(j, aop.cols, NW_VLEN2); j += NW_VLEN2) {
                    vacc2 = NW_VFMA2(vacc2, NW_VLOAD2(row + j), NW_VLOAD2(x.data + j));
                }
                acc = NW_ADD(acc, NW_VHADD2(vacc2));
            }
#endif
            for (; j < aop.cols; ++j) {
                acc = NW_ADD(acc, NW_MUL(row[j], x.data[j]));
            }
            acc = NW_MUL(alpha, acc);
            if (NW_IS_ZERO(beta)) {
                y.data[i] = acc;
            } else {
                y.data[i] = NW_ADD(acc, NW_MUL(beta, y.data[i]));
            }
        }
        return 1;
    }
    if (aop.rs == 1) {
        if (NW_IS_ZERO(beta)) {
            memset(y.data, 0, y.n * sizeof(NW_SCALAR));
        } else if (beta != NW_ONE) {
            if (!NW_PASTE2(nw_scal_try_isa_, NW_SFX)(beta, y)) {
                for (i = 0; i < y.n; ++i) {
                    y.data[i] = NW_MUL(beta, y.data[i]);
                }
            }
        }
        for (k = 0; k < aop.cols; ++k) {
            NW_SCALAR ax = NW_MUL(alpha, x.data[k]);
            const NW_SCALAR *col = aop.data + (size_t)k * (size_t)aop.cs;
            nw_isa_v va = NW_VDUP(ax);
            i = 0;
            for (; NW_ISA_TRIP(i, aop.rows, NW_VLEN); i += NW_VLEN) {
                nw_isa_v vy = NW_VLOAD(y.data + i);
                NW_VSTORE(y.data + i, NW_VFMA(vy, va, NW_VLOAD(col + i)));
            }
#ifdef NW_VLEN2
            {
                nw_isa_v2 va2 = NW_VDUP2(ax);
                for (; NW_ISA_TRIP(i, aop.rows, NW_VLEN2); i += NW_VLEN2) {
                    nw_isa_v2 vy = NW_VLOAD2(y.data + i);
                    NW_VSTORE2(y.data + i, NW_VFMA2(vy, va2, NW_VLOAD2(col + i)));
                }
            }
#endif
            for (; i < aop.rows; ++i) {
                y.data[i] = NW_ADD(y.data[i], NW_MUL(ax, col[i]));
            }
        }
        return 1;
    }
    return 0;
#else
    (void)trans;
    (void)alpha;
    (void)a;
    (void)x;
    (void)beta;
    (void)y;
    return 0;
#endif
}

NW_INLINE int NW_PASTE2(nw_gemm_try_isa_, NW_SFX)(nw_trans ta, nw_trans tb,
                                                   NW_SCALAR alpha, NW_CMAT a, NW_CMAT b,
                                                   NW_SCALAR beta, NW_MAT c) {
#ifdef NW_ISA_OK
    NW_CMAT aop;
    NW_CMAT bop;
    int ca;
    int cb;
    size_t i;
    size_t j;
    size_t k;
    int row_inner;
    int col_inner;
    if (NW_PASTE2(nw_cmat_effective_, NW_SFX)(a, ta, &aop, &ca) != NW_OK) {
        return 0;
    }
    if (NW_PASTE2(nw_cmat_effective_, NW_SFX)(b, tb, &bop, &cb) != NW_OK) {
        return 0;
    }
    (void)ca;
    (void)cb;
    row_inner = (c.cs == 1 && bop.cs == 1);
    col_inner = (c.rs == 1 && aop.rs == 1);
    if (!row_inner && !col_inner) {
        return 0;
    }
    if (NW_IS_ZERO(beta)) {
        if (c.cs == 1) {
            for (i = 0; i < c.rows; ++i) {
                memset(c.data + (size_t)i * (size_t)c.rs, 0, c.cols * sizeof(NW_SCALAR));
            }
        } else {
            for (j = 0; j < c.cols; ++j) {
                memset(c.data + (size_t)j * (size_t)c.cs, 0, c.rows * sizeof(NW_SCALAR));
            }
        }
    } else if (beta != NW_ONE) {
        if (c.cs == 1) {
            nw_isa_v vb = NW_VDUP(beta);
            for (i = 0; i < c.rows; ++i) {
                NW_SCALAR *row = c.data + (size_t)i * (size_t)c.rs;
                j = 0;
                for (; NW_ISA_TRIP(j, c.cols, NW_VLEN); j += NW_VLEN) {
                    NW_VSTORE(row + j, NW_VMUL(vb, NW_VLOAD(row + j)));
                }
#ifdef NW_VLEN2
                {
                    nw_isa_v2 vb2 = NW_VDUP2(beta);
                    for (; NW_ISA_TRIP(j, c.cols, NW_VLEN2); j += NW_VLEN2) {
                        NW_VSTORE2(row + j, NW_VMUL2(vb2, NW_VLOAD2(row + j)));
                    }
                }
#endif
                for (; j < c.cols; ++j) {
                    row[j] = NW_MUL(beta, row[j]);
                }
            }
        } else {
            nw_isa_v vb = NW_VDUP(beta);
            for (j = 0; j < c.cols; ++j) {
                NW_SCALAR *col = c.data + (size_t)j * (size_t)c.cs;
                i = 0;
                for (; NW_ISA_TRIP(i, c.rows, NW_VLEN); i += NW_VLEN) {
                    NW_VSTORE(col + i, NW_VMUL(vb, NW_VLOAD(col + i)));
                }
#ifdef NW_VLEN2
                {
                    nw_isa_v2 vb2 = NW_VDUP2(beta);
                    for (; NW_ISA_TRIP(i, c.rows, NW_VLEN2); i += NW_VLEN2) {
                        NW_VSTORE2(col + i, NW_VMUL2(vb2, NW_VLOAD2(col + i)));
                    }
                }
#endif
                for (; i < c.rows; ++i) {
                    col[i] = NW_MUL(beta, col[i]);
                }
            }
        }
    }
    if (row_inner) {
        for (i = 0; i < c.rows; ++i) {
            NW_SCALAR *ci = c.data + (size_t)i * (size_t)c.rs;
            for (k = 0; k < aop.cols; ++k) {
                NW_SCALAR aik = NW_MUL(alpha, NW_MGET(aop, i, k));
                const NW_SCALAR *bk = bop.data + (size_t)k * (size_t)bop.rs;
                nw_isa_v va = NW_VDUP(aik);
                j = 0;
                for (; NW_ISA_TRIP(j, c.cols, NW_VLEN); j += NW_VLEN) {
                    nw_isa_v vc = NW_VLOAD(ci + j);
                    NW_VSTORE(ci + j, NW_VFMA(vc, va, NW_VLOAD(bk + j)));
                }
#ifdef NW_VLEN2
                {
                    nw_isa_v2 va2 = NW_VDUP2(aik);
                    for (; NW_ISA_TRIP(j, c.cols, NW_VLEN2); j += NW_VLEN2) {
                        nw_isa_v2 vc = NW_VLOAD2(ci + j);
                        NW_VSTORE2(ci + j, NW_VFMA2(vc, va2, NW_VLOAD2(bk + j)));
                    }
                }
#endif
                for (; j < c.cols; ++j) {
                    ci[j] = NW_ADD(ci[j], NW_MUL(aik, bk[j]));
                }
            }
        }
        return 1;
    }
    for (j = 0; j < c.cols; ++j) {
        NW_SCALAR *cj = c.data + (size_t)j * (size_t)c.cs;
        for (k = 0; k < aop.cols; ++k) {
            NW_SCALAR bkj = NW_MUL(alpha, NW_MGET(bop, k, j));
            const NW_SCALAR *ak = aop.data + (size_t)k * (size_t)aop.cs;
            nw_isa_v vb = NW_VDUP(bkj);
            i = 0;
            for (; NW_ISA_TRIP(i, c.rows, NW_VLEN); i += NW_VLEN) {
                nw_isa_v vc = NW_VLOAD(cj + i);
                NW_VSTORE(cj + i, NW_VFMA(vc, vb, NW_VLOAD(ak + i)));
            }
#ifdef NW_VLEN2
            {
                nw_isa_v2 vb2 = NW_VDUP2(bkj);
                for (; NW_ISA_TRIP(i, c.rows, NW_VLEN2); i += NW_VLEN2) {
                    nw_isa_v2 vc = NW_VLOAD2(cj + i);
                    NW_VSTORE2(cj + i, NW_VFMA2(vc, vb2, NW_VLOAD2(ak + i)));
                }
            }
#endif
            for (; i < c.rows; ++i) {
                cj[i] = NW_ADD(cj[i], NW_MUL(ak[i], bkj));
            }
        }
    }
    return 1;
#else
    (void)ta;
    (void)tb;
    (void)alpha;
    (void)a;
    (void)b;
    (void)beta;
    (void)c;
    return 0;
#endif
}

#ifdef NW_ISA_OK
#  undef NW_ISA_OK
#  undef NW_VLEN
#  undef nw_isa_v
#  undef NW_VLOAD
#  undef NW_VSTORE
#  undef NW_VDUP
#  undef NW_VZERO
#  undef NW_VFMA
#  undef NW_VMUL
#  undef NW_VHADD
#endif
#ifdef NW_VLEN2
#  undef NW_VLEN2
#  undef nw_isa_v2
#  undef NW_VLOAD2
#  undef NW_VSTORE2
#  undef NW_VDUP2
#  undef NW_VZERO2
#  undef NW_VFMA2
#  undef NW_VMUL2
#  undef NW_VHADD2
#endif
#undef NW_ISA_TRIP
