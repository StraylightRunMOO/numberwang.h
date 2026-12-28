#define MATHBITS_IMPLEMENTATION
#include "mathbits/complex_ops.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#define CHECK(x) do { if(!(x)) { fprintf(stderr,"%d: %s\n",__LINE__,#x); return 1; } } while(0)
int main(void)
{
    mb_complex64 a={3.0,2.0},b={4.0,-5.0},z;
    mb_complex32 f={3.0f,4.0f},g;
    z=mb_c64_add(a,b); CHECK(z.re==7.0 && z.im==-3.0);
    z=mb_c64_sub(a,b); CHECK(z.re==-1.0 && z.im==7.0);
    CHECK(fabs(mb_c64_arg((mb_complex64){0.0,1.0})-acos(-1.0)/2.0)<1e-15);
    z=mb_c64_sin((mb_complex64){0.0,0.0}); CHECK(z.re==0.0 && z.im==0.0);
    z=mb_c64_cos((mb_complex64){0.0,0.0}); CHECK(z.re==1.0 && z.im==0.0);
    z=mb_c64_pow((mb_complex64){2.0,0.0},(mb_complex64){3.0,0.0});
    CHECK(fabs(z.re-8.0)<1e-13 && fabs(z.im)<1e-13);
    z=mb_c64_mul(a,b); CHECK(z.re==22.0 && z.im==-7.0);
    z=mb_c64_div(z,b); CHECK(fabs(z.re-a.re)<1e-14 && fabs(z.im-a.im)<1e-14);
    z=mb_c64_div((mb_complex64){DBL_MAX,DBL_MAX},(mb_complex64){DBL_MAX,DBL_MAX});
    CHECK(z.re==1.0 && z.im==0.0);
    CHECK(mb_c64_abs((mb_complex64){DBL_MAX/2,DBL_MAX/2})>DBL_MAX/2);
    z=mb_c64_sqrt((mb_complex64){-4.0,-0.0}); CHECK(z.re==0.0 && z.im==-2.0);
    z=mb_c64_log((mb_complex64){-1.0,-0.0}); CHECK(z.re==0.0 && z.im< -3.0);
    z=mb_c64_conj((mb_complex64){0.0,0.0}); CHECK(signbit(z.im));
    z=mb_c64_exp((mb_complex64){0.0,acos(-1.0)}); CHECK(fabs(z.re+1.0)<1e-15 && fabs(z.im)<1e-15);
    CHECK(mb_c32_abs(f)==5.0f);
    g=mb_c32_mul(f,mb_c32_conj(f)); CHECK(g.re==25.0f && g.im==0.0f);
    puts("mathbits: complex arithmetic, branch cuts and range smoke tests passed");
    return 0;
}
