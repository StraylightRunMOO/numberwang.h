#ifndef NUMBERWANG_TEST_COMMON_H
#define NUMBERWANG_TEST_COMMON_H

#include <stdio.h>
#include <math.h>
#include <string.h>

#define ASSERT(cond) do { \
    if (!(cond)) { \
        printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

#define ASSERT_EQ_STATUS(got, expect) do { \
    nw_status _g = (got); \
    nw_status _e = (expect); \
    if (_g != _e) { \
        printf("FAIL %s:%d: status %s expected %s\n", \
               __FILE__, __LINE__, nw_status_string(_g), nw_status_string(_e)); \
        return 1; \
    } \
} while (0)

#define ASSERT_NEAR(a, b, eps) do { \
    double _a = (double)(a), _b = (double)(b), _e = (double)(eps); \
    if (!(fabs(_a - _b) <= _e)) { \
        printf("FAIL %s:%d: expected %g got %g (tol %g)\n", \
               __FILE__, __LINE__, _b, _a, _e); \
        return 1; \
    } \
} while (0)

int test_status(void);
int test_core(void);
int test_view(void);
int test_convert(void);
int test_quant(void);
int test_workspace(void);
int test_backend(void);
int test_blas(void);
int test_linalg(void);
int test_geom(void);
int test_ad(void);
int test_ode(void);
int test_funm(void);
int test_krylov(void);
int test_optim(void);
int test_isa(void);
int test_cuda(void);

#endif
