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
#    if NW_HAS_FMA
#      define NW_VFMA2(acc, a, b) _mm256_fmadd_ps((a), (b), (acc))
#    else
#      define NW_VFMA2(acc, a, b) _mm256_add_ps((acc), _mm256_mul_ps((a), (b)))
#    endif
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
#    if NW_HAS_FMA
#      define NW_VFMA2(acc, a, b) _mm256_fmadd_pd((a), (b), (acc))
#    else
#      define NW_VFMA2(acc, a, b) _mm256_add_pd((acc), _mm256_mul_pd((a), (b)))
#    endif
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
        i = 0;
        for (; i + 4u <= aop.rows; i += 4u) {
            const NW_SCALAR *r0 = aop.data + (size_t)i * (size_t)aop.rs;
            const NW_SCALAR *r1 = aop.data + (size_t)(i + 1u) * (size_t)aop.rs;
            const NW_SCALAR *r2 = aop.data + (size_t)(i + 2u) * (size_t)aop.rs;
            const NW_SCALAR *r3 = aop.data + (size_t)(i + 3u) * (size_t)aop.rs;
            nw_isa_v a0 = NW_VZERO, b0 = NW_VZERO;
            nw_isa_v a1 = NW_VZERO, b1 = NW_VZERO;
            nw_isa_v a2 = NW_VZERO, b2 = NW_VZERO;
            nw_isa_v a3 = NW_VZERO, b3 = NW_VZERO;
            NW_SCALAR s0, s1, s2, s3;
            size_t j = 0;
            for (; NW_ISA_TRIP(j, aop.cols, 2u * NW_VLEN); j += 2u * NW_VLEN) {
                nw_isa_v x0 = NW_VLOAD(x.data + j);
                nw_isa_v x1 = NW_VLOAD(x.data + j + NW_VLEN);
                a0 = NW_VFMA(a0, NW_VLOAD(r0 + j), x0);
                b0 = NW_VFMA(b0, NW_VLOAD(r0 + j + NW_VLEN), x1);
                a1 = NW_VFMA(a1, NW_VLOAD(r1 + j), x0);
                b1 = NW_VFMA(b1, NW_VLOAD(r1 + j + NW_VLEN), x1);
                a2 = NW_VFMA(a2, NW_VLOAD(r2 + j), x0);
                b2 = NW_VFMA(b2, NW_VLOAD(r2 + j + NW_VLEN), x1);
                a3 = NW_VFMA(a3, NW_VLOAD(r3 + j), x0);
                b3 = NW_VFMA(b3, NW_VLOAD(r3 + j + NW_VLEN), x1);
            }
            s0 = NW_ADD(NW_VHADD(a0), NW_VHADD(b0));
            s1 = NW_ADD(NW_VHADD(a1), NW_VHADD(b1));
            s2 = NW_ADD(NW_VHADD(a2), NW_VHADD(b2));
            s3 = NW_ADD(NW_VHADD(a3), NW_VHADD(b3));
            {
                nw_isa_v t0 = NW_VZERO, t1 = NW_VZERO, t2 = NW_VZERO, t3 = NW_VZERO;
                for (; NW_ISA_TRIP(j, aop.cols, NW_VLEN); j += NW_VLEN) {
                    nw_isa_v xv = NW_VLOAD(x.data + j);
                    t0 = NW_VFMA(t0, NW_VLOAD(r0 + j), xv);
                    t1 = NW_VFMA(t1, NW_VLOAD(r1 + j), xv);
                    t2 = NW_VFMA(t2, NW_VLOAD(r2 + j), xv);
                    t3 = NW_VFMA(t3, NW_VLOAD(r3 + j), xv);
                }
                s0 = NW_ADD(s0, NW_VHADD(t0));
                s1 = NW_ADD(s1, NW_VHADD(t1));
                s2 = NW_ADD(s2, NW_VHADD(t2));
                s3 = NW_ADD(s3, NW_VHADD(t3));
            }
#ifdef NW_VLEN2
            {
                nw_isa_v2 t0 = NW_VZERO2, t1 = NW_VZERO2, t2 = NW_VZERO2, t3 = NW_VZERO2;
                for (; NW_ISA_TRIP(j, aop.cols, NW_VLEN2); j += NW_VLEN2) {
                    nw_isa_v2 xv = NW_VLOAD2(x.data + j);
                    t0 = NW_VFMA2(t0, NW_VLOAD2(r0 + j), xv);
                    t1 = NW_VFMA2(t1, NW_VLOAD2(r1 + j), xv);
                    t2 = NW_VFMA2(t2, NW_VLOAD2(r2 + j), xv);
                    t3 = NW_VFMA2(t3, NW_VLOAD2(r3 + j), xv);
                }
                s0 = NW_ADD(s0, NW_VHADD2(t0));
                s1 = NW_ADD(s1, NW_VHADD2(t1));
                s2 = NW_ADD(s2, NW_VHADD2(t2));
                s3 = NW_ADD(s3, NW_VHADD2(t3));
            }
#endif
            for (; j < aop.cols; ++j) {
                s0 = NW_ADD(s0, NW_MUL(r0[j], x.data[j]));
                s1 = NW_ADD(s1, NW_MUL(r1[j], x.data[j]));
                s2 = NW_ADD(s2, NW_MUL(r2[j], x.data[j]));
                s3 = NW_ADD(s3, NW_MUL(r3[j], x.data[j]));
            }
            s0 = NW_MUL(alpha, s0);
            s1 = NW_MUL(alpha, s1);
            s2 = NW_MUL(alpha, s2);
            s3 = NW_MUL(alpha, s3);
            if (NW_IS_ZERO(beta)) {
                y.data[i] = s0;
                y.data[i + 1u] = s1;
                y.data[i + 2u] = s2;
                y.data[i + 3u] = s3;
            } else {
                y.data[i] = NW_ADD(s0, NW_MUL(beta, y.data[i]));
                y.data[i + 1u] = NW_ADD(s1, NW_MUL(beta, y.data[i + 1u]));
                y.data[i + 2u] = NW_ADD(s2, NW_MUL(beta, y.data[i + 2u]));
                y.data[i + 3u] = NW_ADD(s3, NW_MUL(beta, y.data[i + 3u]));
            }
        }
        for (; i < aop.rows; ++i) {
            const NW_SCALAR *row = aop.data + (size_t)i * (size_t)aop.rs;
            NW_SCALAR acc;
            size_t j = 0;
            nw_isa_v vacc0 = NW_VZERO;
            nw_isa_v vacc1 = NW_VZERO;
            for (; NW_ISA_TRIP(j, aop.cols, 2u * NW_VLEN); j += 2u * NW_VLEN) {
                vacc0 = NW_VFMA(vacc0, NW_VLOAD(row + j), NW_VLOAD(x.data + j));
                vacc1 = NW_VFMA(vacc1, NW_VLOAD(row + j + NW_VLEN),
                                NW_VLOAD(x.data + j + NW_VLEN));
            }
            acc = NW_ADD(NW_VHADD(vacc0), NW_VHADD(vacc1));
            {
                nw_isa_v vacc = NW_VZERO;
                for (; NW_ISA_TRIP(j, aop.cols, NW_VLEN); j += NW_VLEN) {
                    vacc = NW_VFMA(vacc, NW_VLOAD(row + j), NW_VLOAD(x.data + j));
                }
                acc = NW_ADD(acc, NW_VHADD(vacc));
            }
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

#ifdef NW_ISA_OK
/* Rank-1 update of C[i0:i1, j0:cols] after applying beta to that rectangle. */
NW_INLINE void NW_PASTE2(nw_gemm_rank1_row_rect_, NW_SFX)(
    NW_CMAT aop, NW_CMAT bop, NW_MAT c,
    size_t i0, size_t i1, size_t j0,
    NW_SCALAR alpha, NW_SCALAR beta) {
    size_t i;
    size_t j;
    size_t k;
    if (i0 >= i1 || j0 >= c.cols) {
        return;
    }
    for (i = i0; i < i1; ++i) {
        NW_SCALAR *ci = c.data + (size_t)i * (size_t)c.rs;
        j = j0;
        if (NW_IS_ZERO(beta)) {
            memset(ci + j0, 0, (c.cols - j0) * sizeof(NW_SCALAR));
        } else if (beta != NW_ONE) {
            nw_isa_v vb = NW_VDUP(beta);
            for (; NW_ISA_TRIP(j, c.cols, NW_VLEN); j += NW_VLEN) {
                NW_VSTORE(ci + j, NW_VMUL(vb, NW_VLOAD(ci + j)));
            }
#ifdef NW_VLEN2
            {
                nw_isa_v2 vb2 = NW_VDUP2(beta);
                for (; NW_ISA_TRIP(j, c.cols, NW_VLEN2); j += NW_VLEN2) {
                    NW_VSTORE2(ci + j, NW_VMUL2(vb2, NW_VLOAD2(ci + j)));
                }
            }
#endif
            for (; j < c.cols; ++j) {
                ci[j] = NW_MUL(beta, ci[j]);
            }
        }
        for (k = 0; k < aop.cols; ++k) {
            NW_SCALAR aik = NW_MUL(alpha, NW_MGET(aop, i, k));
            const NW_SCALAR *bk = bop.data + (size_t)k * (size_t)bop.rs;
            nw_isa_v va = NW_VDUP(aik);
            j = j0;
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
}

/* 1-row k-unrolled saxpy: stream B rows, RMW C every 4 k (D027).
 * j-tiled panels re-read B at stride n and lost decode (1.5 vs 3.4 Gflop/s). */
NW_INLINE void NW_PASTE2(nw_gemm_row1_row_isa_, NW_SFX)(
    NW_CMAT aop, NW_CMAT bop, NW_MAT c, size_t i0,
    NW_SCALAR alpha, NW_SCALAR beta) {
    NW_SCALAR *ci = c.data + (size_t)i0 * (size_t)c.rs;
    size_t j;
    size_t k;
    if (NW_IS_ZERO(beta)) {
        memset(ci, 0, c.cols * sizeof(NW_SCALAR));
    } else if (beta != NW_ONE) {
        nw_isa_v vb = NW_VDUP(beta);
        j = 0;
        for (; NW_ISA_TRIP(j, c.cols, NW_VLEN); j += NW_VLEN) {
            NW_VSTORE(ci + j, NW_VMUL(vb, NW_VLOAD(ci + j)));
        }
#ifdef NW_VLEN2
        {
            nw_isa_v2 vb2 = NW_VDUP2(beta);
            for (; NW_ISA_TRIP(j, c.cols, NW_VLEN2); j += NW_VLEN2) {
                NW_VSTORE2(ci + j, NW_VMUL2(vb2, NW_VLOAD2(ci + j)));
            }
        }
#endif
        for (; j < c.cols; ++j) {
            ci[j] = NW_MUL(beta, ci[j]);
        }
    }
    k = 0;
    for (; k + 4u <= aop.cols; k += 4u) {
        NW_SCALAR a0 = NW_MUL(alpha, NW_MGET(aop, i0, k + 0u));
        NW_SCALAR a1 = NW_MUL(alpha, NW_MGET(aop, i0, k + 1u));
        NW_SCALAR a2 = NW_MUL(alpha, NW_MGET(aop, i0, k + 2u));
        NW_SCALAR a3 = NW_MUL(alpha, NW_MGET(aop, i0, k + 3u));
        const NW_SCALAR *b0 = bop.data + (size_t)(k + 0u) * (size_t)bop.rs;
        const NW_SCALAR *b1 = bop.data + (size_t)(k + 1u) * (size_t)bop.rs;
        const NW_SCALAR *b2 = bop.data + (size_t)(k + 2u) * (size_t)bop.rs;
        const NW_SCALAR *b3 = bop.data + (size_t)(k + 3u) * (size_t)bop.rs;
        nw_isa_v va0 = NW_VDUP(a0);
        nw_isa_v va1 = NW_VDUP(a1);
        nw_isa_v va2 = NW_VDUP(a2);
        nw_isa_v va3 = NW_VDUP(a3);
        j = 0;
        for (; NW_ISA_TRIP(j, c.cols, NW_VLEN); j += NW_VLEN) {
            nw_isa_v vc = NW_VLOAD(ci + j);
            vc = NW_VFMA(vc, va0, NW_VLOAD(b0 + j));
            vc = NW_VFMA(vc, va1, NW_VLOAD(b1 + j));
            vc = NW_VFMA(vc, va2, NW_VLOAD(b2 + j));
            vc = NW_VFMA(vc, va3, NW_VLOAD(b3 + j));
            NW_VSTORE(ci + j, vc);
        }
#ifdef NW_VLEN2
        {
            nw_isa_v2 va02 = NW_VDUP2(a0);
            nw_isa_v2 va12 = NW_VDUP2(a1);
            nw_isa_v2 va22 = NW_VDUP2(a2);
            nw_isa_v2 va32 = NW_VDUP2(a3);
            for (; NW_ISA_TRIP(j, c.cols, NW_VLEN2); j += NW_VLEN2) {
                nw_isa_v2 vc = NW_VLOAD2(ci + j);
                vc = NW_VFMA2(vc, va02, NW_VLOAD2(b0 + j));
                vc = NW_VFMA2(vc, va12, NW_VLOAD2(b1 + j));
                vc = NW_VFMA2(vc, va22, NW_VLOAD2(b2 + j));
                vc = NW_VFMA2(vc, va32, NW_VLOAD2(b3 + j));
                NW_VSTORE2(ci + j, vc);
            }
        }
#endif
        for (; j < c.cols; ++j) {
            NW_SCALAR s = NW_ADD(NW_MUL(a0, b0[j]), NW_MUL(a1, b1[j]));
            s = NW_ADD(s, NW_ADD(NW_MUL(a2, b2[j]), NW_MUL(a3, b3[j])));
            ci[j] = NW_ADD(ci[j], s);
        }
    }
    for (; k < aop.cols; ++k) {
        NW_SCALAR aik = NW_MUL(alpha, NW_MGET(aop, i0, k));
        const NW_SCALAR *bk = bop.data + (size_t)k * (size_t)bop.rs;
        nw_isa_v va = NW_VDUP(aik);
        j = 0;
        for (; NW_ISA_TRIP(j, c.cols, NW_VLEN); j += NW_VLEN) {
            NW_VSTORE(ci + j, NW_VFMA(NW_VLOAD(ci + j), va, NW_VLOAD(bk + j)));
        }
#ifdef NW_VLEN2
        {
            nw_isa_v2 va2 = NW_VDUP2(aik);
            for (; NW_ISA_TRIP(j, c.cols, NW_VLEN2); j += NW_VLEN2) {
                NW_VSTORE2(ci + j, NW_VFMA2(NW_VLOAD2(ci + j), va2, NW_VLOAD2(bk + j)));
            }
        }
#endif
        for (; j < c.cols; ++j) {
            ci[j] = NW_ADD(ci[j], NW_MUL(aik, bk[j]));
        }
    }
}
#endif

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
    if (row_inner) {
        const size_t nr2 = (size_t)NW_VLEN * 2u;
        nw_isa_v valpha = NW_VDUP(alpha);
        nw_isa_v vbeta = NW_VDUP(beta);
        int bz = NW_IS_ZERO(beta);
        size_t i0 = 0;
        for (; i0 + 8u <= c.rows; i0 += 8u) {
            j = 0;
            for (; NW_ISA_TRIP(j, c.cols, nr2); j += nr2) {
                nw_isa_v c00 = NW_VZERO, c01 = NW_VZERO;
                nw_isa_v c10 = NW_VZERO, c11 = NW_VZERO;
                nw_isa_v c20 = NW_VZERO, c21 = NW_VZERO;
                nw_isa_v c30 = NW_VZERO, c31 = NW_VZERO;
                nw_isa_v c40 = NW_VZERO, c41 = NW_VZERO;
                nw_isa_v c50 = NW_VZERO, c51 = NW_VZERO;
                nw_isa_v c60 = NW_VZERO, c61 = NW_VZERO;
                nw_isa_v c70 = NW_VZERO, c71 = NW_VZERO;
                for (k = 0; k < aop.cols; ++k) {
                    const NW_SCALAR *bk = bop.data + (size_t)k * (size_t)bop.rs + j;
                    nw_isa_v b0 = NW_VLOAD(bk);
                    nw_isa_v b1 = NW_VLOAD(bk + NW_VLEN);
                    nw_isa_v av;
                    av = NW_VDUP(NW_MGET(aop, i0 + 0u, k));
                    c00 = NW_VFMA(c00, av, b0);
                    c01 = NW_VFMA(c01, av, b1);
                    av = NW_VDUP(NW_MGET(aop, i0 + 1u, k));
                    c10 = NW_VFMA(c10, av, b0);
                    c11 = NW_VFMA(c11, av, b1);
                    av = NW_VDUP(NW_MGET(aop, i0 + 2u, k));
                    c20 = NW_VFMA(c20, av, b0);
                    c21 = NW_VFMA(c21, av, b1);
                    av = NW_VDUP(NW_MGET(aop, i0 + 3u, k));
                    c30 = NW_VFMA(c30, av, b0);
                    c31 = NW_VFMA(c31, av, b1);
                    av = NW_VDUP(NW_MGET(aop, i0 + 4u, k));
                    c40 = NW_VFMA(c40, av, b0);
                    c41 = NW_VFMA(c41, av, b1);
                    av = NW_VDUP(NW_MGET(aop, i0 + 5u, k));
                    c50 = NW_VFMA(c50, av, b0);
                    c51 = NW_VFMA(c51, av, b1);
                    av = NW_VDUP(NW_MGET(aop, i0 + 6u, k));
                    c60 = NW_VFMA(c60, av, b0);
                    c61 = NW_VFMA(c61, av, b1);
                    av = NW_VDUP(NW_MGET(aop, i0 + 7u, k));
                    c70 = NW_VFMA(c70, av, b0);
                    c71 = NW_VFMA(c71, av, b1);
                }
#define NW_ISA_CSTORE2(row, a0, a1) \
                do { \
                    NW_SCALAR *_p = c.data + (size_t)(i0 + (row)) * (size_t)c.rs + j; \
                    if (bz) { \
                        NW_VSTORE(_p, NW_VMUL(valpha, (a0))); \
                        NW_VSTORE(_p + NW_VLEN, NW_VMUL(valpha, (a1))); \
                    } else { \
                        NW_VSTORE(_p, NW_VFMA(NW_VMUL(vbeta, NW_VLOAD(_p)), valpha, (a0))); \
                        NW_VSTORE(_p + NW_VLEN, \
                                  NW_VFMA(NW_VMUL(vbeta, NW_VLOAD(_p + NW_VLEN)), valpha, (a1))); \
                    } \
                } while (0)
                NW_ISA_CSTORE2(0u, c00, c01);
                NW_ISA_CSTORE2(1u, c10, c11);
                NW_ISA_CSTORE2(2u, c20, c21);
                NW_ISA_CSTORE2(3u, c30, c31);
                NW_ISA_CSTORE2(4u, c40, c41);
                NW_ISA_CSTORE2(5u, c50, c51);
                NW_ISA_CSTORE2(6u, c60, c61);
                NW_ISA_CSTORE2(7u, c70, c71);
#undef NW_ISA_CSTORE2
            }
            for (; NW_ISA_TRIP(j, c.cols, NW_VLEN); j += NW_VLEN) {
                nw_isa_v c0 = NW_VZERO, c1 = NW_VZERO, c2 = NW_VZERO, c3 = NW_VZERO;
                nw_isa_v c4 = NW_VZERO, c5 = NW_VZERO, c6 = NW_VZERO, c7 = NW_VZERO;
                for (k = 0; k < aop.cols; ++k) {
                    nw_isa_v bv = NW_VLOAD(bop.data + (size_t)k * (size_t)bop.rs + j);
                    c0 = NW_VFMA(c0, NW_VDUP(NW_MGET(aop, i0 + 0u, k)), bv);
                    c1 = NW_VFMA(c1, NW_VDUP(NW_MGET(aop, i0 + 1u, k)), bv);
                    c2 = NW_VFMA(c2, NW_VDUP(NW_MGET(aop, i0 + 2u, k)), bv);
                    c3 = NW_VFMA(c3, NW_VDUP(NW_MGET(aop, i0 + 3u, k)), bv);
                    c4 = NW_VFMA(c4, NW_VDUP(NW_MGET(aop, i0 + 4u, k)), bv);
                    c5 = NW_VFMA(c5, NW_VDUP(NW_MGET(aop, i0 + 5u, k)), bv);
                    c6 = NW_VFMA(c6, NW_VDUP(NW_MGET(aop, i0 + 6u, k)), bv);
                    c7 = NW_VFMA(c7, NW_VDUP(NW_MGET(aop, i0 + 7u, k)), bv);
                }
#define NW_ISA_CSTORE1(row, acc) \
                do { \
                    NW_SCALAR *_p = c.data + (size_t)(i0 + (row)) * (size_t)c.rs + j; \
                    if (bz) { \
                        NW_VSTORE(_p, NW_VMUL(valpha, (acc))); \
                    } else { \
                        NW_VSTORE(_p, NW_VFMA(NW_VMUL(vbeta, NW_VLOAD(_p)), valpha, (acc))); \
                    } \
                } while (0)
                NW_ISA_CSTORE1(0u, c0);
                NW_ISA_CSTORE1(1u, c1);
                NW_ISA_CSTORE1(2u, c2);
                NW_ISA_CSTORE1(3u, c3);
                NW_ISA_CSTORE1(4u, c4);
                NW_ISA_CSTORE1(5u, c5);
                NW_ISA_CSTORE1(6u, c6);
                NW_ISA_CSTORE1(7u, c7);
#undef NW_ISA_CSTORE1
            }
            NW_PASTE2(nw_gemm_rank1_row_rect_, NW_SFX)(aop, bop, c, i0, i0 + 8u, j, alpha, beta);
        }
        if (i0 + 4u <= c.rows) {
            j = 0;
            for (; NW_ISA_TRIP(j, c.cols, nr2); j += nr2) {
                nw_isa_v c00 = NW_VZERO, c01 = NW_VZERO;
                nw_isa_v c10 = NW_VZERO, c11 = NW_VZERO;
                nw_isa_v c20 = NW_VZERO, c21 = NW_VZERO;
                nw_isa_v c30 = NW_VZERO, c31 = NW_VZERO;
                for (k = 0; k < aop.cols; ++k) {
                    const NW_SCALAR *bk = bop.data + (size_t)k * (size_t)bop.rs + j;
                    nw_isa_v b0 = NW_VLOAD(bk);
                    nw_isa_v b1 = NW_VLOAD(bk + NW_VLEN);
                    nw_isa_v av;
                    av = NW_VDUP(NW_MGET(aop, i0 + 0u, k));
                    c00 = NW_VFMA(c00, av, b0);
                    c01 = NW_VFMA(c01, av, b1);
                    av = NW_VDUP(NW_MGET(aop, i0 + 1u, k));
                    c10 = NW_VFMA(c10, av, b0);
                    c11 = NW_VFMA(c11, av, b1);
                    av = NW_VDUP(NW_MGET(aop, i0 + 2u, k));
                    c20 = NW_VFMA(c20, av, b0);
                    c21 = NW_VFMA(c21, av, b1);
                    av = NW_VDUP(NW_MGET(aop, i0 + 3u, k));
                    c30 = NW_VFMA(c30, av, b0);
                    c31 = NW_VFMA(c31, av, b1);
                }
#define NW_ISA_CSTORE2(row, a0, a1) \
                do { \
                    NW_SCALAR *_p = c.data + (size_t)(i0 + (row)) * (size_t)c.rs + j; \
                    if (bz) { \
                        NW_VSTORE(_p, NW_VMUL(valpha, (a0))); \
                        NW_VSTORE(_p + NW_VLEN, NW_VMUL(valpha, (a1))); \
                    } else { \
                        NW_VSTORE(_p, NW_VFMA(NW_VMUL(vbeta, NW_VLOAD(_p)), valpha, (a0))); \
                        NW_VSTORE(_p + NW_VLEN, \
                                  NW_VFMA(NW_VMUL(vbeta, NW_VLOAD(_p + NW_VLEN)), valpha, (a1))); \
                    } \
                } while (0)
                NW_ISA_CSTORE2(0u, c00, c01);
                NW_ISA_CSTORE2(1u, c10, c11);
                NW_ISA_CSTORE2(2u, c20, c21);
                NW_ISA_CSTORE2(3u, c30, c31);
#undef NW_ISA_CSTORE2
            }
            for (; NW_ISA_TRIP(j, c.cols, NW_VLEN); j += NW_VLEN) {
                nw_isa_v c0 = NW_VZERO, c1 = NW_VZERO, c2 = NW_VZERO, c3 = NW_VZERO;
                for (k = 0; k < aop.cols; ++k) {
                    nw_isa_v bv = NW_VLOAD(bop.data + (size_t)k * (size_t)bop.rs + j);
                    c0 = NW_VFMA(c0, NW_VDUP(NW_MGET(aop, i0 + 0u, k)), bv);
                    c1 = NW_VFMA(c1, NW_VDUP(NW_MGET(aop, i0 + 1u, k)), bv);
                    c2 = NW_VFMA(c2, NW_VDUP(NW_MGET(aop, i0 + 2u, k)), bv);
                    c3 = NW_VFMA(c3, NW_VDUP(NW_MGET(aop, i0 + 3u, k)), bv);
                }
#define NW_ISA_CSTORE1(row, acc) \
                do { \
                    NW_SCALAR *_p = c.data + (size_t)(i0 + (row)) * (size_t)c.rs + j; \
                    if (bz) { \
                        NW_VSTORE(_p, NW_VMUL(valpha, (acc))); \
                    } else { \
                        NW_VSTORE(_p, NW_VFMA(NW_VMUL(vbeta, NW_VLOAD(_p)), valpha, (acc))); \
                    } \
                } while (0)
                NW_ISA_CSTORE1(0u, c0);
                NW_ISA_CSTORE1(1u, c1);
                NW_ISA_CSTORE1(2u, c2);
                NW_ISA_CSTORE1(3u, c3);
#undef NW_ISA_CSTORE1
            }
            NW_PASTE2(nw_gemm_rank1_row_rect_, NW_SFX)(aop, bop, c, i0, i0 + 4u, j, alpha, beta);
            i0 += 4u;
        }
        for (; i0 < c.rows; ++i0) {
            NW_PASTE2(nw_gemm_row1_row_isa_, NW_SFX)(aop, bop, c, i0, alpha, beta);
        }
        return 1;
    }
    if (NW_IS_ZERO(beta)) {
        for (j = 0; j < c.cols; ++j) {
            memset(c.data + (size_t)j * (size_t)c.cs, 0, c.rows * sizeof(NW_SCALAR));
        }
    } else if (beta != NW_ONE) {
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
