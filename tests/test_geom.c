#include "numberwang/numberwang.h"
#include "test_common.h"
#include <stddef.h>

static int vec3_near_f32(nw_vec3_f32 a, nw_vec3_f32 b, float eps) {
    return fabsf(a.x - b.x) <= eps && fabsf(a.y - b.y) <= eps && fabsf(a.z - b.z) <= eps;
}

static int quat_near_f32(nw_quat_f32 a, nw_quat_f32 b, float eps) {
    return fabsf(a.x - b.x) <= eps && fabsf(a.y - b.y) <= eps
        && fabsf(a.z - b.z) <= eps && fabsf(a.w - b.w) <= eps;
}

static int test_vec3(void) {
    nw_vec3_f32 a = nw_vec3_f32_new(1, 2, 3);
    nw_vec3_f32 b = nw_vec3_f32_new(4, 5, 6);
    nw_vec3_f32 c, n;
    ASSERT_NEAR(nw_vec3_f32_dot(a, b), 32.0f, 1e-6);
    c = nw_vec3_f32_cross(a, b);
    ASSERT_NEAR(c.x, -3.0f, 1e-6);
    ASSERT_NEAR(c.y, 6.0f, 1e-6);
    ASSERT_NEAR(c.z, -3.0f, 1e-6);
    ASSERT_NEAR(nw_vec3_f32_dot(a, c), 0.0f, 1e-5);
    ASSERT_EQ_STATUS(nw_vec3_f32_normalize(nw_vec3_f32_new(0, 3, 4), &n), NW_OK);
    ASSERT_NEAR(n.x, 0.0f, 1e-6);
    ASSERT_NEAR(n.y, 0.6f, 1e-5);
    ASSERT_NEAR(n.z, 0.8f, 1e-5);
    ASSERT_EQ_STATUS(nw_vec3_f32_normalize(nw_vec3_f32_zero(), &n), NW_INVALID_ARGUMENT);
    return 0;
}

static int test_quat_rotate_and_cover(void) {
    nw_quat_f32 q, qn;
    nw_vec3_f32 r, v;
    ASSERT_EQ_STATUS(nw_quat_f32_from_axis_angle(nw_vec3_f32_new(0, 1, 0), (float)NW_PI_2, &q),
                     NW_OK);
    v = nw_vec3_f32_new(1, 0, 0);
    r = nw_quat_f32_rotate(q, v);
    /* Right-handed: +90° about +y sends +x to −z. */
    ASSERT_NEAR(r.x, 0.0f, 1e-5);
    ASSERT_NEAR(r.y, 0.0f, 1e-5);
    ASSERT_NEAR(r.z, -1.0f, 1e-5);

    qn = nw_quat_f32_neg(q);
    r = nw_quat_f32_rotate(qn, v);
    ASSERT_NEAR(r.x, 0.0f, 1e-5);
    ASSERT_NEAR(r.y, 0.0f, 1e-5);
    ASSERT_NEAR(r.z, -1.0f, 1e-5);
    ASSERT(nw_quat_f32_same_rotation(q, qn, 1e-6f));

    {
        nw_quat_f32 id = nw_quat_f32_identity();
        nw_quat_f32 prod = nw_quat_f32_mul(q, nw_quat_f32_conj(q));
        ASSERT(nw_quat_f32_same_rotation(prod, id, 1e-5f));
    }
    ASSERT_EQ_STATUS(nw_quat_f32_normalize(nw_quat_f32_new(0, 0, 0, 0), &q),
                     NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_quat_f32_from_axis_angle(nw_vec3_f32_zero(), 1.0f, &q),
                     NW_INVALID_ARGUMENT);
    ASSERT_EQ_STATUS(nw_quat_f32_from_axis_angle(nw_vec3_f32_zero(), 0.0f, &q), NW_OK);
    ASSERT(quat_near_f32(q, nw_quat_f32_identity(), 0.0f));
    return 0;
}

static int test_so3_exp_log(void) {
    nw_vec3_f32 omegas[5];
    nw_quat_f32 q, q2;
    nw_vec3_f32 w, w2;
    size_t i;
    omegas[0] = nw_vec3_f32_zero();
    omegas[1] = nw_vec3_f32_new(1e-6f, -2e-6f, 3e-6f);
    omegas[2] = nw_vec3_f32_new(0.3f, -0.4f, 0.5f);
    omegas[3] = nw_vec3_f32_new(0.0f, (float)NW_PI * 0.5f, 0.0f);
    omegas[4] = nw_vec3_f32_new(0.0f, (float)NW_PI - 1e-3f, 0.0f);

    for (i = 0; i < 5; ++i) {
        ASSERT_EQ_STATUS(nw_so3_exp_f32(omegas[i], &q), NW_OK);
        ASSERT_EQ_STATUS(nw_so3_log_f32(q, &w), NW_OK);
        if (!vec3_near_f32(w, omegas[i], 1e-4f)) {
            printf("FAIL so3 roundtrip %zu got (%g,%g,%g) expect (%g,%g,%g)\n",
                   i, (double)w.x, (double)w.y, (double)w.z,
                   (double)omegas[i].x, (double)omegas[i].y, (double)omegas[i].z);
            return 1;
        }
        ASSERT_EQ_STATUS(nw_so3_log_f32(nw_quat_f32_neg(q), &w2), NW_OK);
        if (!vec3_near_f32(w2, w, 1e-5f)) {
            printf("FAIL so3 log cover %zu\n", i);
            return 1;
        }
    }

    /* 180°: Exp(Log(Exp(ω))) is the same rotation; axis sign may flip at π. */
    {
        nw_vec3_f32 pi_y = nw_vec3_f32_new(0.0f, (float)NW_PI, 0.0f);
        nw_vec3_f32 x = nw_vec3_f32_new(1, 0, 0);
        nw_vec3_f32 r1, r2;
        ASSERT_EQ_STATUS(nw_so3_exp_f32(pi_y, &q), NW_OK);
        ASSERT_EQ_STATUS(nw_so3_log_f32(q, &w), NW_OK);
        ASSERT_EQ_STATUS(nw_so3_exp_f32(w, &q2), NW_OK);
        r1 = nw_quat_f32_rotate(q, x);
        r2 = nw_quat_f32_rotate(q2, x);
        ASSERT(vec3_near_f32(r1, r2, 1e-5f));
        ASSERT_NEAR(nw_vec3_f32_norm(w), (float)NW_PI, 1e-4);
    }

    ASSERT_EQ_STATUS(nw_quat_f32_from_two_vectors(nw_vec3_f32_new(1, 0, 0),
                                                   nw_vec3_f32_new(0, 0, -1), &q),
                     NW_OK);
    {
        nw_vec3_f32 r = nw_quat_f32_rotate(q, nw_vec3_f32_new(1, 0, 0));
        ASSERT(vec3_near_f32(r, nw_vec3_f32_new(0, 0, -1), 1e-5f));
    }
    return 0;
}

static int test_slerp_and_plus(void) {
    nw_quat_f32 a, b, s, p;
    nw_vec3_f32 delta;
    ASSERT_EQ_STATUS(nw_quat_f32_from_axis_angle(nw_vec3_f32_new(0, 0, 1), 0.0f, &a), NW_OK);
    ASSERT_EQ_STATUS(nw_quat_f32_from_axis_angle(nw_vec3_f32_new(0, 0, 1), (float)NW_PI_2, &b),
                     NW_OK);
    ASSERT_EQ_STATUS(nw_quat_f32_slerp(a, b, 0.0f, &s), NW_OK);
    ASSERT(nw_quat_f32_same_rotation(s, a, 1e-5f));
    ASSERT_EQ_STATUS(nw_quat_f32_slerp(a, b, 1.0f, &s), NW_OK);
    ASSERT(nw_quat_f32_same_rotation(s, b, 1e-5f));
    ASSERT_EQ_STATUS(nw_quat_f32_slerp(a, nw_quat_f32_neg(b), 1.0f, &s), NW_OK);
    ASSERT(nw_quat_f32_same_rotation(s, b, 1e-5f));

    delta = nw_vec3_f32_new(0, 0, (float)NW_PI_2);
    ASSERT_EQ_STATUS(nw_quat_f32_plus(a, delta, &p), NW_OK);
    ASSERT(nw_quat_f32_same_rotation(p, b, 1e-5f));
    return 0;
}

static int test_rigid_se3(void) {
    nw_rigid_f32 T, Ti, identity, E, T2;
    nw_vec3_f32 w, v, omega, vel;
    nw_vec3_f32 p, q;
    T = nw_rigid_f32_make(nw_vec3_f32_new(1, 2, 3), nw_quat_f32_identity());
    p = nw_rigid_f32_transform_point(T, nw_vec3_f32_zero());
    ASSERT(vec3_near_f32(p, nw_vec3_f32_new(1, 2, 3), 1e-6f));
    Ti = nw_rigid_f32_inverse(T);
    q = nw_rigid_f32_transform_point(nw_rigid_f32_mul(Ti, T), nw_vec3_f32_new(4, 5, 6));
    ASSERT(vec3_near_f32(q, nw_vec3_f32_new(4, 5, 6), 1e-4f));

    omega = nw_vec3_f32_new(0.1f, -0.2f, 0.3f);
    vel = nw_vec3_f32_new(0.4f, 0.5f, -0.6f);
    ASSERT_EQ_STATUS(nw_se3_exp_f32(omega, vel, &E), NW_OK);
    ASSERT_EQ_STATUS(nw_se3_log_f32(E, &w, &v), NW_OK);
    ASSERT(vec3_near_f32(w, omega, 1e-4f));
    ASSERT(vec3_near_f32(v, vel, 1e-4f));

    identity = nw_rigid_f32_identity();
    ASSERT_EQ_STATUS(nw_rigid_f32_plus(identity, omega, vel, &T2), NW_OK);
    ASSERT(vec3_near_f32(T2.t, E.t, 1e-5f));
    ASSERT(nw_quat_f32_same_rotation(T2.q, E.q, 1e-5f));
    return 0;
}

static int test_aabb_sphere(void) {
    nw_vec3_f32 pts[2];
    nw_aabb_f32 box, other;
    nw_sphere_f32 s, t;
    pts[0] = nw_vec3_f32_new(0, 0, 0);
    pts[1] = nw_vec3_f32_new(1, 2, 3);
    ASSERT_EQ_STATUS(nw_aabb_f32_from_points(pts, 2, &box), NW_OK);
    ASSERT_NEAR(box.max.z, 3.0f, 1e-6);
    ASSERT(nw_aabb_f32_contains(box, nw_vec3_f32_new(0.5f, 1.0f, 1.5f)));
    ASSERT(!nw_aabb_f32_contains(box, nw_vec3_f32_new(-1, 0, 0)));
    other.min = nw_vec3_f32_new(0.5f, 0.5f, 0.5f);
    other.max = nw_vec3_f32_new(2, 2, 2);
    ASSERT(nw_aabb_f32_intersects(box, other));
    ASSERT_EQ_STATUS(nw_aabb_f32_from_points(NULL, 0, &box), NW_INVALID_ARGUMENT);

    s = nw_sphere_f32_make(nw_vec3_f32_new(0, 0, 0), 1.0f);
    t = nw_sphere_f32_make(nw_vec3_f32_new(1.5f, 0, 0), 0.6f);
    ASSERT(nw_sphere_f32_contains(s, nw_vec3_f32_new(0.5f, 0, 0)));
    ASSERT(nw_sphere_f32_intersects(s, t));
    t.c = nw_vec3_f32_new(3, 0, 0);
    ASSERT(!nw_sphere_f32_intersects(s, t));
    return 0;
}

static int test_f64_parity(void) {
    nw_quat_f64 q;
    nw_vec3_f64 r, w, w2;
    nw_rigid_f64 E;
    nw_vec3_f64 omega, vel, lo, lv;
    ASSERT_EQ_STATUS(nw_quat_f64_from_axis_angle(nw_vec3_f64_new(0, 1, 0), NW_PI_2, &q), NW_OK);
    r = nw_quat_f64_rotate(q, nw_vec3_f64_new(1, 0, 0));
    ASSERT_NEAR(r.x, 0.0, 1e-12);
    ASSERT_NEAR(r.y, 0.0, 1e-12);
    ASSERT_NEAR(r.z, -1.0, 1e-12);
    ASSERT(nw_quat_f64_same_rotation(q, nw_quat_f64_neg(q), 1e-14));

    w = nw_vec3_f64_new(1e-10, -2e-10, 3e-10);
    ASSERT_EQ_STATUS(nw_so3_exp_f64(w, &q), NW_OK);
    ASSERT_EQ_STATUS(nw_so3_log_f64(q, &w2), NW_OK);
    ASSERT_NEAR(w2.x, w.x, 1e-16);
    ASSERT_NEAR(w2.y, w.y, 1e-16);
    ASSERT_NEAR(w2.z, w.z, 1e-16);

    omega = nw_vec3_f64_new(0.2, -0.3, 0.4);
    vel = nw_vec3_f64_new(-0.5, 0.6, 0.7);
    ASSERT_EQ_STATUS(nw_se3_exp_f64(omega, vel, &E), NW_OK);
    ASSERT_EQ_STATUS(nw_se3_log_f64(E, &lo, &lv), NW_OK);
    ASSERT_NEAR(lo.x, omega.x, 1e-12);
    ASSERT_NEAR(lv.z, vel.z, 1e-12);

    ASSERT(offsetof(nw_quat_f32, y) == sizeof(float));
    ASSERT(offsetof(nw_quat_f32, z) == 2 * sizeof(float));
    ASSERT(offsetof(nw_quat_f32, w) == 3 * sizeof(float));
    ASSERT(offsetof(nw_vec3_f32, z) == 2 * sizeof(float));
    return 0;
}

static nw_quat_f32 quat_mul_ref_f32(nw_quat_f32 a, nw_quat_f32 b) {
    nw_quat_f32 r;
    r.x = a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y;
    r.y = a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x;
    r.z = a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w;
    r.w = a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z;
    return r;
}

static nw_vec3_f32 vec3_cross_ref_f32(nw_vec3_f32 a, nw_vec3_f32 b) {
    nw_vec3_f32 c;
    c.x = a.y * b.z - a.z * b.y;
    c.y = a.z * b.x - a.x * b.z;
    c.z = a.x * b.y - a.y * b.x;
    return c;
}

static int test_geom_isa(void) {
    nw_quat_f32 qa, qb, qm, qr;
    nw_vec3_f32 a, b, c, cref, r, rref;
    nw_quat_f64 qda, qdb, qdm;
    nw_vec3_f32 lone;
    nw_vec3_f64 ld;
    size_t i;

    qa = nw_quat_f32_new(0.1f, -0.2f, 0.3f, 0.9f);
    qb = nw_quat_f32_new(-0.4f, 0.5f, -0.1f, 0.7f);
    qm = nw_quat_f32_mul(qa, qb);
    qr = quat_mul_ref_f32(qa, qb);
    ASSERT(quat_near_f32(qm, qr, 1e-6f));
    ASSERT(quat_near_f32(nw_quat_f32_conj(qa),
                         nw_quat_f32_new(-qa.x, -qa.y, -qa.z, qa.w), 0.0f));
    ASSERT_NEAR(nw_quat_f32_dot(qa, qb),
                qa.x * qb.x + qa.y * qb.y + qa.z * qb.z + qa.w * qb.w, 1e-6);

    a = nw_vec3_f32_new(1.0f, -2.0f, 3.0f);
    b = nw_vec3_f32_new(4.0f, 0.5f, -1.0f);
    c = nw_vec3_f32_cross(a, b);
    cref = vec3_cross_ref_f32(a, b);
    ASSERT(vec3_near_f32(c, cref, 1e-6f));
    ASSERT_NEAR(nw_vec3_f32_dot(a, b), 1.0f * 4.0f + (-2.0f) * 0.5f + 3.0f * (-1.0f), 1e-6);
    ASSERT(vec3_near_f32(nw_vec3_f32_add(a, b), nw_vec3_f32_new(5.0f, -1.5f, 2.0f), 1e-6f));
    ASSERT(vec3_near_f32(nw_vec3_f32_min(a, b), nw_vec3_f32_new(1.0f, -2.0f, -1.0f), 0.0f));
    ASSERT(vec3_near_f32(nw_vec3_f32_max(a, b), nw_vec3_f32_new(4.0f, 0.5f, 3.0f), 0.0f));

    r = nw_quat_f32_rotate(qa, a);
    {
        nw_quat_f32 p = nw_quat_f32_new(a.x, a.y, a.z, 0.0f);
        nw_quat_f32 sandwich = quat_mul_ref_f32(quat_mul_ref_f32(qa, p),
                                                nw_quat_f32_new(-qa.x, -qa.y, -qa.z, qa.w));
        rref = nw_vec3_f32_new(sandwich.x, sandwich.y, sandwich.z);
    }
    ASSERT(vec3_near_f32(r, rref, 1e-5f));

    /* Last element of a 1-wide allocation: SIMD must not overread xyz. */
    lone = nw_vec3_f32_new(2.0f, 3.0f, 4.0f);
    c = nw_vec3_f32_cross(lone, a);
    cref = vec3_cross_ref_f32(lone, a);
    ASSERT(vec3_near_f32(c, cref, 1e-6f));
    ASSERT_NEAR(nw_vec3_f32_dot(lone, lone), 4.0f + 9.0f + 16.0f, 1e-6);

    qda = nw_quat_f64_new(0.1, -0.2, 0.3, 0.9);
    qdb = nw_quat_f64_new(-0.4, 0.5, -0.1, 0.7);
    qdm = nw_quat_f64_mul(qda, qdb);
    ASSERT_NEAR(qdm.x, qda.w * qdb.x + qda.x * qdb.w + qda.y * qdb.z - qda.z * qdb.y, 1e-12);
    ASSERT_NEAR(qdm.w, qda.w * qdb.w - qda.x * qdb.x - qda.y * qdb.y - qda.z * qdb.z, 1e-12);
    ld = nw_vec3_f64_new(1.0, -2.0, 3.0);
    ASSERT_NEAR(nw_vec3_f64_dot(ld, nw_vec3_f64_new(4.0, 0.5, -1.0)), 0.0, 1e-12);

    for (i = 0; i < 8; ++i) {
        nw_quat_f32 qn;
        qa.x = (float)((int)i - 3) * 0.1f;
        qa.y = (float)((int)i - 1) * -0.2f;
        qa.z = (float)i * 0.05f;
        qa.w = 1.0f;
        ASSERT_EQ_STATUS(nw_quat_f32_normalize(qa, &qn), NW_OK);
        r = nw_quat_f32_rotate(qn, a);
        ASSERT(isfinite(r.x) && isfinite(r.y) && isfinite(r.z));
    }
    return 0;
}

int test_geom(void) {
    if (test_vec3()) return 1;
    if (test_quat_rotate_and_cover()) return 1;
    if (test_geom_isa()) return 1;
    if (test_so3_exp_log()) return 1;
    if (test_slerp_and_plus()) return 1;
    if (test_rigid_se3()) return 1;
    if (test_aabb_sphere()) return 1;
    if (test_f64_parity()) return 1;
    printf("PASS test_geom\n");
    return 0;
}
