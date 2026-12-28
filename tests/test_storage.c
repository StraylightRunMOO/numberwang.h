#include "mathbits/storage.h"
#include <stdio.h>
#define CHECK(x) do {if(!(x)){fprintf(stderr,"%d: %s\n",__LINE__,#x);return 1;}}while(0)
int main(void)
{
    mb_storage_desc d={MB_DTYPE_F32,MB_STORAGE_CUSTOM,7,32,18,2};
    size_t n=77;
    CHECK(mb_storage_row_bytes(&d,64,&n)==MB_STORAGE_OK && n==36);
    CHECK(mb_storage_row_bytes(&d,63,&n)==MB_STORAGE_RANGE && n==36);
    CHECK(mb_storage_span(&d,64,3,40,&n)==MB_STORAGE_OK && n==116);
    CHECK(mb_storage_span(&d,64,3,39,&n)==MB_STORAGE_RANGE);
    CHECK(mb_storage_span(&d,64,SIZE_MAX,40,&n)==MB_STORAGE_RANGE);
    CHECK(mb_storage_native(MB_DTYPE_COMPLEX_F64,8,&d)==MB_STORAGE_OK);
    CHECK(mb_storage_row_bytes(&d,12,&n)==MB_STORAGE_OK && n==192);
    CHECK(mb_storage_row_bytes(&d,SIZE_MAX,&n)==MB_STORAGE_RANGE);
    CHECK(mb_storage_native(MB_DTYPE_INVALID,8,&d)==MB_STORAGE_INVALID);
    {
        unsigned char buf[16];mb_buffer_ref b={buf,1,sizeof buf,8,8,MB_MEMORY_SHARED};
        CHECK(mb_buffer_ref_valid(&b));
        b.length=9;CHECK(!mb_buffer_ref_valid(&b));
        b.length=0;b.offset=SIZE_MAX;CHECK(!mb_buffer_ref_valid(&b));
    }
    puts("storage: packed rows, strides, sizes and overflow passed");return 0;
}
