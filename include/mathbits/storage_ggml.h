/* Optional GGML adapter; compile/link against the same pinned GGML build
 * as the consumer. GGML enum IDs are not Straylight ABI dtype IDs. */
#ifndef MATHBITS_STORAGE_GGML_H
#define MATHBITS_STORAGE_GGML_H
#include "storage.h"
#include "ggml.h"
/* Explicit initial allowlist. Query GGML's physical block widths; no
 * hard-coded packed layout, no assumption about backend op support.
 * alignment is supplied from the selected buffer type or by the caller.
 * Unsupported or removed enum values are rejected before calling GGML. */
static inline mb_storage_status mb_storage_from_ggml(enum ggml_type type,
                                                        size_t alignment,
                                                        mb_storage_desc *out)
{
    mb_storage_desc d;
    mb_dtype logical;
    int64_t block;
    size_t bytes;
    if(!out || !alignment || (alignment&(alignment-1))) return MB_STORAGE_INVALID;
    switch(type) {
    case GGML_TYPE_F32:logical=MB_DTYPE_F32;break;
    case GGML_TYPE_F16:logical=MB_DTYPE_F16;break;
    case GGML_TYPE_BF16:logical=MB_DTYPE_BF16;break;
    case GGML_TYPE_F64:logical=MB_DTYPE_F64;break;
    case GGML_TYPE_I8:logical=MB_DTYPE_I8;break;
    case GGML_TYPE_I16:logical=MB_DTYPE_I16;break;
    case GGML_TYPE_I32:logical=MB_DTYPE_I32;break;
    case GGML_TYPE_I64:logical=MB_DTYPE_I64;break;
    case GGML_TYPE_Q4_0:case GGML_TYPE_Q4_1:
    case GGML_TYPE_Q5_0:case GGML_TYPE_Q5_1:case GGML_TYPE_Q8_0:
    case GGML_TYPE_Q2_K:case GGML_TYPE_Q3_K:case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:case GGML_TYPE_Q6_K:case GGML_TYPE_Q8_K:
        logical=MB_DTYPE_F32;break;
    default:return MB_STORAGE_UNSUPPORTED;
    }
    block=ggml_blck_size(type);bytes=ggml_type_size(type);
    if(block<=0 || block>UINT32_MAX || !bytes || bytes>UINT32_MAX)
        return MB_STORAGE_RANGE;
    d.logical_dtype=logical;d.codec_namespace=MB_STORAGE_GGML;d.codec_id=(uint32_t)type;
    d.block_elements=(uint32_t)block;d.block_bytes=(uint32_t)bytes;d.base_alignment=alignment;
    *out=d;return MB_STORAGE_OK;
}
#endif
