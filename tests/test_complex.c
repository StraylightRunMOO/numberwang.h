#include <complex.h>
#include "numberwang/scalar.h"
#include <float.h>
#include <math.h>
#include <stdio.h>

#define CHECK(x) do { \
    if (!(x)) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
        return 1; \
    } \
} while (0)

int main(void) {
    nw_c64 a = nw_c64_make(3.0, 2.0);
    nw_c64 b = nw_c64_make(4.0, -5.0);
    nw_c64 z;
    nw_c32 f = nw_c32_make(3.0f, 4.0f);
    nw_c32 g;

    z = nw_c64_add(a, b);
    CHECK(z.re == 7.0 && z.im == -3.0);
    z = nw_c64_sub(a, b);
    CHECK(z.re == -1.0 && z.im == 7.0);
    CHECK(fabs(nw_c64_arg(nw_c64_make(0.0, 1.0)) - acos(-1.0) / 2.0) < 1e-15);
    z = nw_c64_sin(nw_c64_zero());
    CHECK(z.re == 0.0 && z.im == 0.0);
    z = nw_c64_cos(nw_c64_zero());
    CHECK(z.re == 1.0 && z.im == 0.0);
    z = nw_c64_pow(nw_c64_make(2.0, 0.0), nw_c64_make(3.0, 0.0));
    CHECK(fabs(z.re - 8.0) < 1e-13 && fabs(z.im) < 1e-13);
    z = nw_c64_mul(a, b);
    CHECK(z.re == 22.0 && z.im == -7.0);
    z = nw_c64_div(z, b);
    CHECK(fabs(z.re - a.re) < 1e-14 && fabs(z.im - a.im) < 1e-14);
    /* A finite self-quotient must not overflow intermediate products. */
    {
        double complex native = 1.0 + I;
        CHECK(creal(native) == 1.0 && cimag(native) == 1.0);
        z = nw_c64_make(DBL_MAX, DBL_MAX);
        z = nw_c64_div(z, z);
        CHECK(z.re == 1.0 && z.im == 0.0);
        z = nw_c64_make(DBL_MIN, DBL_MIN);
        z = nw_c64_div(z, z);
        CHECK(z.re == 1.0 && z.im == 0.0);
        z = nw_c64_div(nw_c64_make(DBL_MAX, DBL_MIN), nw_c64_make(1.0, 0.0));
        CHECK(z.re == DBL_MAX && z.im == DBL_MIN);
        z = nw_c64_div(nw_c64_make(0.0, DBL_MIN), nw_c64_make(DBL_MIN, 0.0));
        CHECK(z.re == 0.0 && z.im == 1.0);
        z = nw_c64_make(DBL_MAX, -DBL_MAX);
        z = nw_c64_div(z, nw_c64_make(DBL_MAX, DBL_MAX));
        CHECK(z.re == 0.0 && z.im == -1.0);
        g = nw_c32_make(FLT_MAX, FLT_MAX);
        g = nw_c32_div(g, g);
        CHECK(g.re == 1.0f && g.im == 0.0f);
        g = nw_c32_make(FLT_MIN, FLT_MIN);
        g = nw_c32_div(g, g);
        CHECK(g.re == 1.0f && g.im == 0.0f);
        g = nw_c32_div(nw_c32_make(FLT_MAX, FLT_MIN), nw_c32_make(1.0f, 0.0f));
        CHECK(g.re == FLT_MAX && g.im == FLT_MIN);
        g = nw_c32_div(nw_c32_make(FLT_MAX, 0.0f), nw_c32_make(FLT_MIN, 0.0f));
        CHECK(isinf(g.re) && g.re > 0.0f && g.im == 0.0f);
    }
    z = nw_c64_div(nw_c64_make(1e300, 1e300), nw_c64_make(1e300, 1e300));
    CHECK(fabs(z.re - 1.0) < 1e-14 && fabs(z.im) < 1e-14);
    CHECK(nw_c64_abs(nw_c64_make(DBL_MAX / 2, DBL_MAX / 2)) > DBL_MAX / 2);
    z = nw_c64_sqrt(nw_c64_make(-4.0, -0.0));
    CHECK(z.re == 0.0 && z.im == -2.0);
    z = nw_c64_log(nw_c64_make(-1.0, -0.0));
    CHECK(z.re == 0.0 && z.im < -3.0);
    z = nw_c64_conj(nw_c64_zero());
    CHECK(signbit(z.im));
    z = nw_c64_exp(nw_c64_make(0.0, acos(-1.0)));
    CHECK(fabs(z.re + 1.0) < 1e-15 && fabs(z.im) < 1e-15);
    CHECK(nw_c32_abs(f) == 5.0f);
    g = nw_c32_mul(f, nw_c32_conj(f));
    CHECK(g.re == 25.0f && g.im == 0.0f);
    puts("PASS test_complex");
    return 0;
}

