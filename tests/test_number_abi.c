#include "numberwang/number_abi.h"
#include "numberwang/numberwang.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"%s:%d: %s\n",__FILE__,__LINE__,#x); return 1; } } while (0)

int main(void) {
    mb_complex64 z = {3.0,-2.0};
    mb_complex32 w = {3.0f,-2.0f};
    mb_ratio64 q = {127u,50u,0u,{0}};
    mb_i128 s = {UINT64_MAX,UINT64_MAX};
    mb_u128 u = {0,1};
    double re_im[2];
    uint64_t words[2];
    mb_dtype k;
    static const size_t sizes[] = {0,1,1,1,2,2,4,4,8,8,16,16,2,2,4,8,8,16,24,8,4,4};

    CHECK(MATHBITS_NUMBER_ABI_VERSION == 1u);
    CHECK(offsetof(mb_complex64,im)==8 && sizeof(z)==16);
    CHECK(offsetof(mb_complex32,im)==4 && sizeof(w)==8);
    CHECK(sizeof(q)==24 && q.numerator==127u && q.denominator==50u);
    CHECK(q.reserved[0]==0u && q.reserved[6]==0u);
    CHECK(sizeof(s)==16 && sizeof(u)==16);
    memcpy(re_im,&z,sizeof(z));
    CHECK(re_im[0]==3.0 && re_im[1]==-2.0);
    memcpy(words,&u,sizeof(u));
    CHECK(words[0]==0 && words[1]==1);
    memcpy(words,&s,sizeof(s));
    CHECK(words[0]==UINT64_MAX && words[1]==UINT64_MAX);
    CHECK(z.re==3.0 && z.im==-2.0);
    for(k=0;k<(mb_dtype)(sizeof(sizes)/sizeof(sizes[0]));++k)
        CHECK(mb_dtype_size(k)==sizes[k]);
    CHECK(mb_dtype_size(UINT32_MAX)==0);
    CHECK(sizeof(nw_c32)==sizeof(mb_complex32));
    CHECK(sizeof(nw_c64)==sizeof(mb_complex64));
    puts("numberwang ABI v1: layout and stable dtype IDs passed");
    return 0;
}
