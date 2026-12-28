/*
 * Included from geom_gen.h after the geom types. SIMD for vec3/quat.
 * Compiled only when the compiler already defines the ISA. Vec3 loads
 * never overread the 3-element struct (no 16-byte load of xyz).
 */

#if NW_GEOM_PREC == 32 && NW_HAS_NEON

NW_INLINE float32x4_t nw_geom_isa_v3_load_f32(NW_V3 a) {
    float32x4_t v = vdupq_n_f32(0.0f);
    v = vsetq_lane_f32(a.x, v, 0);
    v = vsetq_lane_f32(a.y, v, 1);
    v = vsetq_lane_f32(a.z, v, 2);
    return v;
}

NW_INLINE NW_V3 nw_geom_isa_v3_store_f32(float32x4_t v) {
    NW_V3 o;
    o.x = vgetq_lane_f32(v, 0);
    o.y = vgetq_lane_f32(v, 1);
    o.z = vgetq_lane_f32(v, 2);
    return o;
}

NW_INLINE float32x4_t nw_geom_isa_q_load_f32(NW_QUAT a) {
    return vld1q_f32(&a.x);
}

NW_INLINE NW_QUAT nw_geom_isa_q_store_f32(float32x4_t v) {
    NW_QUAT o;
    vst1q_f32(&o.x, v);
    return o;
}

#if NW_HAS_FMA
#  define NW_GEOM_FMA_F32(acc, a, b) vfmaq_f32((acc), (a), (b))
#else
#  define NW_GEOM_FMA_F32(acc, a, b) vaddq_f32((acc), vmulq_f32((a), (b)))
#endif

#define NW_GEOM_ISA 1

#elif NW_GEOM_PREC == 32 && (NW_HAS_AVX2 || NW_HAS_AVX512)

NW_INLINE __m128 nw_geom_isa_v3_load_f32(NW_V3 a) {
    return _mm_setr_ps(a.x, a.y, a.z, 0.0f);
}

NW_INLINE NW_V3 nw_geom_isa_v3_store_f32(__m128 v) {
    NW_V3 o;
    o.x = _mm_cvtss_f32(v);
    o.y = _mm_cvtss_f32(_mm_shuffle_ps(v, v, 1));
    o.z = _mm_cvtss_f32(_mm_movehl_ps(v, v));
    return o;
}

NW_INLINE __m128 nw_geom_isa_q_load_f32(NW_QUAT a) {
    return _mm_loadu_ps(&a.x);
}

NW_INLINE NW_QUAT nw_geom_isa_q_store_f32(__m128 v) {
    NW_QUAT o;
    _mm_storeu_ps(&o.x, v);
    return o;
}

#if NW_HAS_FMA
#  define NW_GEOM_FMA_F32(acc, a, b) _mm_fmadd_ps((a), (b), (acc))
#else
#  define NW_GEOM_FMA_F32(acc, a, b) _mm_add_ps((acc), _mm_mul_ps((a), (b)))
#endif

#define NW_GEOM_ISA 1

#elif NW_GEOM_PREC == 64 && NW_HAS_NEON_F64

NW_INLINE float64x2_t nw_geom_isa_v3_loadxy_f64(NW_V3 a) {
    float64x2_t v = vdupq_n_f64(a.x);
    return vsetq_lane_f64(a.y, v, 1);
}

#if NW_HAS_FMA
#  define NW_GEOM_FMA_F64(acc, a, b) vfmaq_f64((acc), (a), (b))
#else
#  define NW_GEOM_FMA_F64(acc, a, b) vaddq_f64((acc), vmulq_f64((a), (b)))
#endif

#define NW_GEOM_ISA 1
#define NW_GEOM_ISA_F64_NEON 1

#elif NW_GEOM_PREC == 64 && (NW_HAS_AVX2 || NW_HAS_AVX512)

NW_INLINE __m256d nw_geom_isa_v3_load_f64(NW_V3 a) {
    return _mm256_setr_pd(a.x, a.y, a.z, 0.0);
}

NW_INLINE NW_V3 nw_geom_isa_v3_store_f64(__m256d v) {
    NW_V3 o;
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    o.x = _mm_cvtsd_f64(lo);
    o.y = _mm_cvtsd_f64(_mm_unpackhi_pd(lo, lo));
    o.z = _mm_cvtsd_f64(hi);
    return o;
}

NW_INLINE __m256d nw_geom_isa_q_load_f64(NW_QUAT a) {
    return _mm256_loadu_pd(&a.x);
}

NW_INLINE NW_QUAT nw_geom_isa_q_store_f64(__m256d v) {
    NW_QUAT o;
    _mm256_storeu_pd(&o.x, v);
    return o;
}

#if NW_HAS_FMA
#  define NW_GEOM_FMA_F64(acc, a, b) _mm256_fmadd_pd((a), (b), (acc))
#else
#  define NW_GEOM_FMA_F64(acc, a, b) _mm256_add_pd((acc), _mm256_mul_pd((a), (b)))
#endif

#define NW_GEOM_ISA 1
#define NW_GEOM_ISA_F64_AVX 1

#endif

#ifdef NW_GEOM_ISA

#if NW_GEOM_PREC == 32 && NW_HAS_NEON

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_add_, NW_SFX)(NW_V3 a, NW_V3 b) {
    return nw_geom_isa_v3_store_f32(vaddq_f32(nw_geom_isa_v3_load_f32(a),
                                             nw_geom_isa_v3_load_f32(b)));
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_sub_, NW_SFX)(NW_V3 a, NW_V3 b) {
    return nw_geom_isa_v3_store_f32(vsubq_f32(nw_geom_isa_v3_load_f32(a),
                                             nw_geom_isa_v3_load_f32(b)));
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_neg_, NW_SFX)(NW_V3 a) {
    return nw_geom_isa_v3_store_f32(vnegq_f32(nw_geom_isa_v3_load_f32(a)));
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_scale_, NW_SFX)(NW_V3 a, NW_REAL s) {
    return nw_geom_isa_v3_store_f32(vmulq_n_f32(nw_geom_isa_v3_load_f32(a), s));
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_mul_, NW_SFX)(NW_V3 a, NW_V3 b) {
    return nw_geom_isa_v3_store_f32(vmulq_f32(nw_geom_isa_v3_load_f32(a),
                                             nw_geom_isa_v3_load_f32(b)));
}

NW_INLINE NW_REAL NW_PASTE2(nw_geom_isa_vec3_dot_, NW_SFX)(NW_V3 a, NW_V3 b) {
    float32x4_t p = vmulq_f32(nw_geom_isa_v3_load_f32(a), nw_geom_isa_v3_load_f32(b));
    float32x2_t s = vadd_f32(vget_low_f32(p), vget_high_f32(p));
    return vget_lane_f32(s, 0) + vget_lane_f32(s, 1);
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_cross_, NW_SFX)(NW_V3 a, NW_V3 b) {
    float32x4_t va = nw_geom_isa_v3_load_f32(a);
    float32x4_t vb = nw_geom_isa_v3_load_f32(b);
    float32x4_t a_yzx = vsetq_lane_f32(a.x, vextq_f32(va, va, 1), 2);
    float32x4_t b_yzx = vsetq_lane_f32(b.x, vextq_f32(vb, vb, 1), 2);
    float32x4_t a_zxy = vsetq_lane_f32(a.y, vextq_f32(a_yzx, a_yzx, 1), 2);
    float32x4_t b_zxy = vsetq_lane_f32(b.y, vextq_f32(b_yzx, b_yzx, 1), 2);
    return nw_geom_isa_v3_store_f32(vsubq_f32(vmulq_f32(a_yzx, b_zxy),
                                             vmulq_f32(a_zxy, b_yzx)));
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_min_, NW_SFX)(NW_V3 a, NW_V3 b) {
    return nw_geom_isa_v3_store_f32(vminq_f32(nw_geom_isa_v3_load_f32(a),
                                             nw_geom_isa_v3_load_f32(b)));
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_max_, NW_SFX)(NW_V3 a, NW_V3 b) {
    return nw_geom_isa_v3_store_f32(vmaxq_f32(nw_geom_isa_v3_load_f32(a),
                                             nw_geom_isa_v3_load_f32(b)));
}

NW_INLINE NW_QUAT NW_PASTE2(nw_geom_isa_quat_mul_, NW_SFX)(NW_QUAT a, NW_QUAT b) {
    float32x4_t va = nw_geom_isa_q_load_f32(a);
    float32x4_t vb = nw_geom_isa_q_load_f32(b);
    float32x4_t aw = vdupq_n_f32(vgetq_lane_f32(va, 3));
    float32x4_t ax = vdupq_n_f32(vgetq_lane_f32(va, 0));
    float32x4_t ay = vdupq_n_f32(vgetq_lane_f32(va, 1));
    float32x4_t az = vdupq_n_f32(vgetq_lane_f32(va, 2));
    float32x4_t b_rev = vrev64q_f32(vb);
    float32x4_t b_wzyx = vcombine_f32(vget_high_f32(b_rev), vget_low_f32(b_rev));
    float32x4_t b_zwxy = vextq_f32(vb, vb, 2);
    float32x4_t s1 = vdupq_n_f32(1.0f);
    float32x4_t s2 = vdupq_n_f32(1.0f);
    float32x4_t s3 = vdupq_n_f32(1.0f);
    float32x4_t r;
    s1 = vsetq_lane_f32(-1.0f, s1, 1);
    s1 = vsetq_lane_f32(-1.0f, s1, 3);
    s2 = vsetq_lane_f32(-1.0f, s2, 2);
    s2 = vsetq_lane_f32(-1.0f, s2, 3);
    s3 = vsetq_lane_f32(-1.0f, s3, 0);
    s3 = vsetq_lane_f32(-1.0f, s3, 3);
    r = vmulq_f32(aw, vb);
    r = NW_GEOM_FMA_F32(r, ax, vmulq_f32(b_wzyx, s1));
    r = NW_GEOM_FMA_F32(r, ay, vmulq_f32(b_zwxy, s2));
    r = NW_GEOM_FMA_F32(r, az, vmulq_f32(b_rev, s3));
    return nw_geom_isa_q_store_f32(r);
}

NW_INLINE NW_QUAT NW_PASTE2(nw_geom_isa_quat_conj_, NW_SFX)(NW_QUAT q) {
    float32x4_t s = vdupq_n_f32(-1.0f);
    s = vsetq_lane_f32(1.0f, s, 3);
    return nw_geom_isa_q_store_f32(vmulq_f32(nw_geom_isa_q_load_f32(q), s));
}

NW_INLINE NW_QUAT NW_PASTE2(nw_geom_isa_quat_neg_, NW_SFX)(NW_QUAT q) {
    return nw_geom_isa_q_store_f32(vnegq_f32(nw_geom_isa_q_load_f32(q)));
}

NW_INLINE NW_REAL NW_PASTE2(nw_geom_isa_quat_dot_, NW_SFX)(NW_QUAT a, NW_QUAT b) {
    float32x4_t p = vmulq_f32(nw_geom_isa_q_load_f32(a), nw_geom_isa_q_load_f32(b));
    float32x2_t s = vadd_f32(vget_low_f32(p), vget_high_f32(p));
    s = vpadd_f32(s, s);
    return vget_lane_f32(s, 0);
}

#elif NW_GEOM_PREC == 32 && (NW_HAS_AVX2 || NW_HAS_AVX512)

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_add_, NW_SFX)(NW_V3 a, NW_V3 b) {
    return nw_geom_isa_v3_store_f32(_mm_add_ps(nw_geom_isa_v3_load_f32(a),
                                              nw_geom_isa_v3_load_f32(b)));
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_sub_, NW_SFX)(NW_V3 a, NW_V3 b) {
    return nw_geom_isa_v3_store_f32(_mm_sub_ps(nw_geom_isa_v3_load_f32(a),
                                              nw_geom_isa_v3_load_f32(b)));
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_neg_, NW_SFX)(NW_V3 a) {
    return nw_geom_isa_v3_store_f32(_mm_xor_ps(nw_geom_isa_v3_load_f32(a),
                                              _mm_set1_ps(-0.0f)));
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_scale_, NW_SFX)(NW_V3 a, NW_REAL s) {
    return nw_geom_isa_v3_store_f32(_mm_mul_ps(nw_geom_isa_v3_load_f32(a),
                                              _mm_set1_ps(s)));
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_mul_, NW_SFX)(NW_V3 a, NW_V3 b) {
    return nw_geom_isa_v3_store_f32(_mm_mul_ps(nw_geom_isa_v3_load_f32(a),
                                              nw_geom_isa_v3_load_f32(b)));
}

NW_INLINE NW_REAL NW_PASTE2(nw_geom_isa_vec3_dot_, NW_SFX)(NW_V3 a, NW_V3 b) {
    __m128 p = _mm_mul_ps(nw_geom_isa_v3_load_f32(a), nw_geom_isa_v3_load_f32(b));
    __m128 s = _mm_add_ps(p, _mm_movehl_ps(p, p));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_cross_, NW_SFX)(NW_V3 a, NW_V3 b) {
    __m128 va = nw_geom_isa_v3_load_f32(a);
    __m128 vb = nw_geom_isa_v3_load_f32(b);
    __m128 a_yzx = _mm_shuffle_ps(va, va, _MM_SHUFFLE(3, 0, 2, 1));
    __m128 b_zxy = _mm_shuffle_ps(vb, vb, _MM_SHUFFLE(3, 1, 0, 2));
    __m128 a_zxy = _mm_shuffle_ps(va, va, _MM_SHUFFLE(3, 1, 0, 2));
    __m128 b_yzx = _mm_shuffle_ps(vb, vb, _MM_SHUFFLE(3, 0, 2, 1));
    return nw_geom_isa_v3_store_f32(_mm_sub_ps(_mm_mul_ps(a_yzx, b_zxy),
                                              _mm_mul_ps(a_zxy, b_yzx)));
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_min_, NW_SFX)(NW_V3 a, NW_V3 b) {
    return nw_geom_isa_v3_store_f32(_mm_min_ps(nw_geom_isa_v3_load_f32(a),
                                              nw_geom_isa_v3_load_f32(b)));
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_max_, NW_SFX)(NW_V3 a, NW_V3 b) {
    return nw_geom_isa_v3_store_f32(_mm_max_ps(nw_geom_isa_v3_load_f32(a),
                                              nw_geom_isa_v3_load_f32(b)));
}

NW_INLINE NW_QUAT NW_PASTE2(nw_geom_isa_quat_mul_, NW_SFX)(NW_QUAT a, NW_QUAT b) {
    __m128 va = nw_geom_isa_q_load_f32(a);
    __m128 vb = nw_geom_isa_q_load_f32(b);
    __m128 aw = _mm_shuffle_ps(va, va, _MM_SHUFFLE(3, 3, 3, 3));
    __m128 ax = _mm_shuffle_ps(va, va, _MM_SHUFFLE(0, 0, 0, 0));
    __m128 ay = _mm_shuffle_ps(va, va, _MM_SHUFFLE(1, 1, 1, 1));
    __m128 az = _mm_shuffle_ps(va, va, _MM_SHUFFLE(2, 2, 2, 2));
    __m128 b_wzyx = _mm_shuffle_ps(vb, vb, _MM_SHUFFLE(0, 1, 2, 3));
    __m128 b_zwxy = _mm_shuffle_ps(vb, vb, _MM_SHUFFLE(1, 0, 3, 2));
    __m128 b_rev = _mm_shuffle_ps(vb, vb, _MM_SHUFFLE(2, 3, 0, 1));
    __m128 r = _mm_mul_ps(aw, vb);
    r = NW_GEOM_FMA_F32(r, ax, _mm_mul_ps(b_wzyx, _mm_setr_ps(1.0f, -1.0f, 1.0f, -1.0f)));
    r = NW_GEOM_FMA_F32(r, ay, _mm_mul_ps(b_zwxy, _mm_setr_ps(1.0f, 1.0f, -1.0f, -1.0f)));
    r = NW_GEOM_FMA_F32(r, az, _mm_mul_ps(b_rev, _mm_setr_ps(-1.0f, 1.0f, 1.0f, -1.0f)));
    return nw_geom_isa_q_store_f32(r);
}

NW_INLINE NW_QUAT NW_PASTE2(nw_geom_isa_quat_conj_, NW_SFX)(NW_QUAT q) {
    return nw_geom_isa_q_store_f32(_mm_mul_ps(nw_geom_isa_q_load_f32(q),
                                              _mm_setr_ps(-1.0f, -1.0f, -1.0f, 1.0f)));
}

NW_INLINE NW_QUAT NW_PASTE2(nw_geom_isa_quat_neg_, NW_SFX)(NW_QUAT q) {
    return nw_geom_isa_q_store_f32(_mm_xor_ps(nw_geom_isa_q_load_f32(q),
                                              _mm_set1_ps(-0.0f)));
}

NW_INLINE NW_REAL NW_PASTE2(nw_geom_isa_quat_dot_, NW_SFX)(NW_QUAT a, NW_QUAT b) {
    __m128 p = _mm_mul_ps(nw_geom_isa_q_load_f32(a), nw_geom_isa_q_load_f32(b));
    __m128 s = _mm_add_ps(p, _mm_movehl_ps(p, p));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

#elif defined(NW_GEOM_ISA_F64_NEON)

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_add_, NW_SFX)(NW_V3 a, NW_V3 b) {
    float64x2_t xy = vaddq_f64(nw_geom_isa_v3_loadxy_f64(a), nw_geom_isa_v3_loadxy_f64(b));
    NW_V3 o;
    o.x = vgetq_lane_f64(xy, 0);
    o.y = vgetq_lane_f64(xy, 1);
    o.z = a.z + b.z;
    return o;
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_sub_, NW_SFX)(NW_V3 a, NW_V3 b) {
    float64x2_t xy = vsubq_f64(nw_geom_isa_v3_loadxy_f64(a), nw_geom_isa_v3_loadxy_f64(b));
    NW_V3 o;
    o.x = vgetq_lane_f64(xy, 0);
    o.y = vgetq_lane_f64(xy, 1);
    o.z = a.z - b.z;
    return o;
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_neg_, NW_SFX)(NW_V3 a) {
    float64x2_t xy = vnegq_f64(nw_geom_isa_v3_loadxy_f64(a));
    NW_V3 o;
    o.x = vgetq_lane_f64(xy, 0);
    o.y = vgetq_lane_f64(xy, 1);
    o.z = -a.z;
    return o;
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_scale_, NW_SFX)(NW_V3 a, NW_REAL s) {
    float64x2_t xy = vmulq_n_f64(nw_geom_isa_v3_loadxy_f64(a), s);
    NW_V3 o;
    o.x = vgetq_lane_f64(xy, 0);
    o.y = vgetq_lane_f64(xy, 1);
    o.z = a.z * s;
    return o;
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_mul_, NW_SFX)(NW_V3 a, NW_V3 b) {
    float64x2_t xy = vmulq_f64(nw_geom_isa_v3_loadxy_f64(a), nw_geom_isa_v3_loadxy_f64(b));
    NW_V3 o;
    o.x = vgetq_lane_f64(xy, 0);
    o.y = vgetq_lane_f64(xy, 1);
    o.z = a.z * b.z;
    return o;
}

NW_INLINE NW_REAL NW_PASTE2(nw_geom_isa_vec3_dot_, NW_SFX)(NW_V3 a, NW_V3 b) {
    float64x2_t p = vmulq_f64(nw_geom_isa_v3_loadxy_f64(a), nw_geom_isa_v3_loadxy_f64(b));
    return vgetq_lane_f64(p, 0) + vgetq_lane_f64(p, 1) + a.z * b.z;
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_cross_, NW_SFX)(NW_V3 a, NW_V3 b) {
    NW_V3 o;
    o.x = a.y * b.z - a.z * b.y;
    o.y = a.z * b.x - a.x * b.z;
    o.z = a.x * b.y - a.y * b.x;
    return o;
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_min_, NW_SFX)(NW_V3 a, NW_V3 b) {
    float64x2_t xy = vminq_f64(nw_geom_isa_v3_loadxy_f64(a), nw_geom_isa_v3_loadxy_f64(b));
    NW_V3 o;
    o.x = vgetq_lane_f64(xy, 0);
    o.y = vgetq_lane_f64(xy, 1);
    o.z = a.z < b.z ? a.z : b.z;
    return o;
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_max_, NW_SFX)(NW_V3 a, NW_V3 b) {
    float64x2_t xy = vmaxq_f64(nw_geom_isa_v3_loadxy_f64(a), nw_geom_isa_v3_loadxy_f64(b));
    NW_V3 o;
    o.x = vgetq_lane_f64(xy, 0);
    o.y = vgetq_lane_f64(xy, 1);
    o.z = a.z > b.z ? a.z : b.z;
    return o;
}

NW_INLINE float64x2_t nw_geom_isa_f64x2(double x, double y) {
    return vsetq_lane_f64(y, vdupq_n_f64(x), 1);
}

NW_INLINE NW_QUAT NW_PASTE2(nw_geom_isa_quat_mul_, NW_SFX)(NW_QUAT a, NW_QUAT b) {
    float64x2_t b_xy = vld1q_f64(&b.x);
    float64x2_t b_zw = vld1q_f64(&b.z);
    float64x2_t r_xy = vmulq_n_f64(b_xy, a.w);
    float64x2_t r_zw = vmulq_n_f64(b_zw, a.w);
    r_xy = NW_GEOM_FMA_F64(r_xy, vdupq_n_f64(a.x), nw_geom_isa_f64x2(b.w, -b.z));
    r_zw = NW_GEOM_FMA_F64(r_zw, vdupq_n_f64(a.x), nw_geom_isa_f64x2(b.y, -b.x));
    r_xy = NW_GEOM_FMA_F64(r_xy, vdupq_n_f64(a.y), nw_geom_isa_f64x2(b.z, b.w));
    r_zw = NW_GEOM_FMA_F64(r_zw, vdupq_n_f64(a.y), nw_geom_isa_f64x2(-b.x, -b.y));
    r_xy = NW_GEOM_FMA_F64(r_xy, vdupq_n_f64(a.z), nw_geom_isa_f64x2(-b.y, b.x));
    r_zw = NW_GEOM_FMA_F64(r_zw, vdupq_n_f64(a.z), nw_geom_isa_f64x2(b.w, -b.z));
    {
        NW_QUAT o;
        vst1q_f64(&o.x, r_xy);
        vst1q_f64(&o.z, r_zw);
        return o;
    }
}

NW_INLINE NW_QUAT NW_PASTE2(nw_geom_isa_quat_conj_, NW_SFX)(NW_QUAT q) {
    float64x2_t xy = vnegq_f64(vld1q_f64(&q.x));
    NW_QUAT o;
    vst1q_f64(&o.x, xy);
    o.z = -q.z;
    o.w = q.w;
    return o;
}

NW_INLINE NW_QUAT NW_PASTE2(nw_geom_isa_quat_neg_, NW_SFX)(NW_QUAT q) {
    NW_QUAT o;
    vst1q_f64(&o.x, vnegq_f64(vld1q_f64(&q.x)));
    vst1q_f64(&o.z, vnegq_f64(vld1q_f64(&q.z)));
    return o;
}

NW_INLINE NW_REAL NW_PASTE2(nw_geom_isa_quat_dot_, NW_SFX)(NW_QUAT a, NW_QUAT b) {
    float64x2_t pxy = vmulq_f64(vld1q_f64(&a.x), vld1q_f64(&b.x));
    float64x2_t pzw = vmulq_f64(vld1q_f64(&a.z), vld1q_f64(&b.z));
    float64x2_t s = vaddq_f64(pxy, pzw);
    return vgetq_lane_f64(s, 0) + vgetq_lane_f64(s, 1);
}

#elif defined(NW_GEOM_ISA_F64_AVX)

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_add_, NW_SFX)(NW_V3 a, NW_V3 b) {
    return nw_geom_isa_v3_store_f64(_mm256_add_pd(nw_geom_isa_v3_load_f64(a),
                                                 nw_geom_isa_v3_load_f64(b)));
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_sub_, NW_SFX)(NW_V3 a, NW_V3 b) {
    return nw_geom_isa_v3_store_f64(_mm256_sub_pd(nw_geom_isa_v3_load_f64(a),
                                                 nw_geom_isa_v3_load_f64(b)));
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_neg_, NW_SFX)(NW_V3 a) {
    return nw_geom_isa_v3_store_f64(_mm256_xor_pd(nw_geom_isa_v3_load_f64(a),
                                                 _mm256_set1_pd(-0.0)));
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_scale_, NW_SFX)(NW_V3 a, NW_REAL s) {
    return nw_geom_isa_v3_store_f64(_mm256_mul_pd(nw_geom_isa_v3_load_f64(a),
                                                 _mm256_set1_pd(s)));
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_mul_, NW_SFX)(NW_V3 a, NW_V3 b) {
    return nw_geom_isa_v3_store_f64(_mm256_mul_pd(nw_geom_isa_v3_load_f64(a),
                                                 nw_geom_isa_v3_load_f64(b)));
}

NW_INLINE NW_REAL NW_PASTE2(nw_geom_isa_vec3_dot_, NW_SFX)(NW_V3 a, NW_V3 b) {
    __m256d p = _mm256_mul_pd(nw_geom_isa_v3_load_f64(a), nw_geom_isa_v3_load_f64(b));
    __m128d lo = _mm256_castpd256_pd128(p);
    __m128d hi = _mm256_extractf128_pd(p, 1);
    lo = _mm_add_pd(lo, _mm_unpackhi_pd(lo, lo));
    return _mm_cvtsd_f64(lo) + _mm_cvtsd_f64(hi);
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_cross_, NW_SFX)(NW_V3 a, NW_V3 b) {
    __m256d va = nw_geom_isa_v3_load_f64(a);
    __m256d vb = nw_geom_isa_v3_load_f64(b);
    __m256d a_yzx = _mm256_permute4x64_pd(va, _MM_SHUFFLE(3, 0, 2, 1));
    __m256d b_zxy = _mm256_permute4x64_pd(vb, _MM_SHUFFLE(3, 1, 0, 2));
    __m256d a_zxy = _mm256_permute4x64_pd(va, _MM_SHUFFLE(3, 1, 0, 2));
    __m256d b_yzx = _mm256_permute4x64_pd(vb, _MM_SHUFFLE(3, 0, 2, 1));
    return nw_geom_isa_v3_store_f64(_mm256_sub_pd(_mm256_mul_pd(a_yzx, b_zxy),
                                                 _mm256_mul_pd(a_zxy, b_yzx)));
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_min_, NW_SFX)(NW_V3 a, NW_V3 b) {
    return nw_geom_isa_v3_store_f64(_mm256_min_pd(nw_geom_isa_v3_load_f64(a),
                                                 nw_geom_isa_v3_load_f64(b)));
}

NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_vec3_max_, NW_SFX)(NW_V3 a, NW_V3 b) {
    return nw_geom_isa_v3_store_f64(_mm256_max_pd(nw_geom_isa_v3_load_f64(a),
                                                 nw_geom_isa_v3_load_f64(b)));
}

NW_INLINE NW_QUAT NW_PASTE2(nw_geom_isa_quat_mul_, NW_SFX)(NW_QUAT a, NW_QUAT b) {
    __m256d va = nw_geom_isa_q_load_f64(a);
    __m256d vb = nw_geom_isa_q_load_f64(b);
    __m256d aw = _mm256_permute4x64_pd(va, _MM_SHUFFLE(3, 3, 3, 3));
    __m256d ax = _mm256_permute4x64_pd(va, _MM_SHUFFLE(0, 0, 0, 0));
    __m256d ay = _mm256_permute4x64_pd(va, _MM_SHUFFLE(1, 1, 1, 1));
    __m256d az = _mm256_permute4x64_pd(va, _MM_SHUFFLE(2, 2, 2, 2));
    __m256d b_wzyx = _mm256_permute4x64_pd(vb, _MM_SHUFFLE(0, 1, 2, 3));
    __m256d b_zwxy = _mm256_permute4x64_pd(vb, _MM_SHUFFLE(1, 0, 3, 2));
    __m256d b_rev = _mm256_permute4x64_pd(vb, _MM_SHUFFLE(2, 3, 0, 1));
    __m256d r = _mm256_mul_pd(aw, vb);
    r = NW_GEOM_FMA_F64(r, ax, _mm256_mul_pd(b_wzyx, _mm256_setr_pd(1.0, -1.0, 1.0, -1.0)));
    r = NW_GEOM_FMA_F64(r, ay, _mm256_mul_pd(b_zwxy, _mm256_setr_pd(1.0, 1.0, -1.0, -1.0)));
    r = NW_GEOM_FMA_F64(r, az, _mm256_mul_pd(b_rev, _mm256_setr_pd(-1.0, 1.0, 1.0, -1.0)));
    return nw_geom_isa_q_store_f64(r);
}

NW_INLINE NW_QUAT NW_PASTE2(nw_geom_isa_quat_conj_, NW_SFX)(NW_QUAT q) {
    return nw_geom_isa_q_store_f64(_mm256_mul_pd(nw_geom_isa_q_load_f64(q),
                                                _mm256_setr_pd(-1.0, -1.0, -1.0, 1.0)));
}

NW_INLINE NW_QUAT NW_PASTE2(nw_geom_isa_quat_neg_, NW_SFX)(NW_QUAT q) {
    return nw_geom_isa_q_store_f64(_mm256_xor_pd(nw_geom_isa_q_load_f64(q),
                                                _mm256_set1_pd(-0.0)));
}

NW_INLINE NW_REAL NW_PASTE2(nw_geom_isa_quat_dot_, NW_SFX)(NW_QUAT a, NW_QUAT b) {
    __m256d p = _mm256_mul_pd(nw_geom_isa_q_load_f64(a), nw_geom_isa_q_load_f64(b));
    __m128d lo = _mm256_castpd256_pd128(p);
    __m128d hi = _mm256_extractf128_pd(p, 1);
    lo = _mm_add_pd(lo, hi);
    lo = _mm_add_pd(lo, _mm_unpackhi_pd(lo, lo));
    return _mm_cvtsd_f64(lo);
}

#endif

/* Hamilton sandwich q ⊗ [v,0] ⊗ q* (valid for non-unit q). */
NW_INLINE NW_V3 NW_PASTE2(nw_geom_isa_quat_rotate_, NW_SFX)(NW_QUAT q, NW_V3 v) {
    NW_QUAT p;
    NW_QUAT r;
    p.x = v.x;
    p.y = v.y;
    p.z = v.z;
    p.w = (NW_REAL)0;
    r = NW_PASTE2(nw_geom_isa_quat_mul_, NW_SFX)(
        NW_PASTE2(nw_geom_isa_quat_mul_, NW_SFX)(q, p),
        NW_PASTE2(nw_geom_isa_quat_conj_, NW_SFX)(q));
    {
        NW_V3 o;
        o.x = r.x;
        o.y = r.y;
        o.z = r.z;
        return o;
    }
}

#endif /* NW_GEOM_ISA */
