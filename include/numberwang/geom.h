/*
 * numberwang - geom.h
 * Fixed-size 3-vectors, unit quaternions, SO(3)/SE(3), bounding volumes.
 * https://github.com/StraylightRunMOO/numberwang.h
 *
 * License: MIT
 *
 * Conventions (D011):
 *   Right-handed. Active rotation: q rotates v as q ⊗ [v,0] ⊗ q*.
 *   Hamilton product. Storage xyzw (identity 0,0,0,1), matching Lagrange
 *   lg_quat_t / lg_vec3_t by field, not by pointer-cast ABI.
 *   Composition mul(a,b) applies b then a.
 *   Right / body-frame perturbation: q ⊕ δ = q ⊗ Exp(δ), T ⊕ ξ = T Exp(ξ).
 *   q and -q are the same rotation. so3_log returns the principal vector
 *   with ||ω|| ≤ π (canonical w ≥ 0). Small-angle Exp/Log use series.
 *   SIMD (D019): NEON/AVX2 vec3 and quat when the compiler already
 *   defines the ISA. Vec3 loads never overread the 12-byte struct.
 */

#ifndef NUMBERWANG_GEOM_H
#define NUMBERWANG_GEOM_H

#include "scalar.h"
#include "detail/isa.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NW_GEOM_PREC 32
#define NW_REAL float
#define NW_SFX f32
#define NW_SQRT sqrtf
#define NW_SIN sinf
#define NW_COS cosf
#define NW_ATAN2 atan2f
#define NW_ACOS acosf
#define NW_FABS fabsf
#define NW_EPS FLT_EPSILON
#define NW_SMALL (1e-4f)
#include "detail/geom_gen.h"

#define NW_GEOM_PREC 64
#define NW_REAL double
#define NW_SFX f64
#define NW_SQRT sqrt
#define NW_SIN sin
#define NW_COS cos
#define NW_ATAN2 atan2
#define NW_ACOS acos
#define NW_FABS fabs
#define NW_EPS DBL_EPSILON
#define NW_SMALL (1e-8)
#include "detail/geom_gen.h"

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_GEOM_H */
