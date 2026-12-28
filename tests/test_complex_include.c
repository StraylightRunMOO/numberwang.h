/* Numberwang-first include order must retain C's standard imaginary unit. */
#include "numberwang/numberwang.h"
#include <complex.h>
int main(void) {
    double complex z = 1.0 + I;
    return creal(z) == 1.0 && cimag(z) == 1.0 ? 0 : 1;
}
