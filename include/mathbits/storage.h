/* Physical storage descriptions, separate from stable scalar ABI v1.
 * SPDX-License-Identifier: MIT. No allocator or device runtime dependency. */
#ifndef MATHBITS_STORAGE_H
#define MATHBITS_STORAGE_H
#include "number_abi.h"
typedef enum mb_storage_status {
    MB_STORAGE_OK=0, MB_STORAGE_INVALID, MB_STORAGE_RANGE, MB_STORAGE_UNSUPPORTED
} mb_storage_status;
enum { MB_STORAGE_NATIVE=0, MB_STORAGE_GGML=1, MB_STORAGE_CUSTOM=2 };
typedef struct mb_storage_desc {
    mb_dtype logical_dtype;
    uint32_t codec_namespace, codec_id;
    uint32_t block_elements, block_bytes;
    size_t base_alignment; /* power of two, applies to row/base address */
} mb_storage_desc;

/* Native descriptor uses ordinary scalar bytes. Caller supplies sufficient
 * alignment for the intended access type; 1 allows byte-only access.
 * These are checked native in-process descriptors, not wire formats.
 * Output unchanged on error; disjoint aligned objects; reentrant. */
static inline mb_storage_status mb_storage_native(mb_dtype dtype,size_t align,
                                                    mb_storage_desc *out)
{
    size_t n=mb_dtype_size(dtype);
    mb_storage_desc d;
    if(!out || !n || !align || (align&(align-1))) return MB_STORAGE_INVALID;
    d.logical_dtype=dtype;d.codec_namespace=MB_STORAGE_NATIVE;d.codec_id=0;
    d.block_elements=1;d.block_bytes=(uint32_t)n;d.base_alignment=align;
    *out=d;return MB_STORAGE_OK;
}
static inline int mb_storage_valid(const mb_storage_desc *d)
{
    if(!d || !mb_dtype_size(d->logical_dtype) || !d->block_elements ||
       !d->block_bytes || !d->base_alignment || (d->base_alignment&(d->base_alignment-1)))
        return 0;
    if(d->codec_namespace==MB_STORAGE_NATIVE)
        return d->codec_id==0 && d->block_elements==1 &&
               d->block_bytes==mb_dtype_size(d->logical_dtype);
    return d->codec_namespace==MB_STORAGE_GGML || d->codec_namespace==MB_STORAGE_CUSTOM;
}
/* Exact unpadded row bytes. Reject partial blocks; codec-specific padding
 * must be modeled explicitly by the caller, never inferred. */
static inline mb_storage_status mb_storage_row_bytes(const mb_storage_desc *d,
                                                       size_t elements,size_t *out)
{
    size_t n;
    if(!out || !mb_storage_valid(d)) return MB_STORAGE_INVALID;
    if(elements%d->block_elements) return MB_STORAGE_RANGE;
    n=elements/d->block_elements;
    if(n>SIZE_MAX/d->block_bytes) return MB_STORAGE_RANGE;
    *out=n*d->block_bytes;return MB_STORAGE_OK;
}
/* Required occupied byte span of rows, with explicit byte stride. Allows
 * zero rows or zero-element rows; no deref, no allocation. */
static inline mb_storage_status mb_storage_span(const mb_storage_desc *d,
                                                 size_t elements,size_t rows,
                                                 size_t stride,size_t *out)
{
    size_t row;
    mb_storage_status rc;
    if(!out) return MB_STORAGE_INVALID;
    rc=mb_storage_row_bytes(d,elements,&row);if(rc!=MB_STORAGE_OK) return rc;
    if(!rows || !row) {*out=0;return MB_STORAGE_OK;}
    if(stride<row || (rows>1 && stride%d->base_alignment)) return MB_STORAGE_RANGE;
    if(rows-1>(SIZE_MAX-row)/stride) return MB_STORAGE_RANGE;
    *out=(rows-1)*stride+row;return MB_STORAGE_OK;
}
/* Borrowed address space descriptor. Device/opaque handles are never
 * dereferenced by Mathbits; owner supplies physical memory pool identity
 * (0 means unknown). A reported device size is not an allocation promise. */
enum { MB_MEMORY_HOST=1, MB_MEMORY_DEVICE=2, MB_MEMORY_SHARED=3 };
typedef struct mb_buffer_ref {
    void *handle;
    uint64_t memory_pool_id;
    size_t capacity,offset,length;
    uint32_t kind;
} mb_buffer_ref;
static inline int mb_buffer_ref_valid(const mb_buffer_ref *b)
{
    return b && b->kind>=MB_MEMORY_HOST && b->kind<=MB_MEMORY_SHARED &&
           (b->handle || !b->capacity) && b->offset<=b->capacity &&
           b->length<=b->capacity-b->offset;
}
#endif
