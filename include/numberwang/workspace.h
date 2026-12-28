/*
 * numberwang - workspace.h
 * Caller-owned aligned bump arena. No implicit allocation.
 * https://github.com/StraylightRunMOO/numberwang.h
 *
 * License: MIT
 */

#ifndef NUMBERWANG_WORKSPACE_H
#define NUMBERWANG_WORKSPACE_H

#include "core.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    unsigned char *base;
    size_t cap;
    size_t used;
    size_t align;
} nw_workspace;

typedef struct {
    size_t bytes;
    size_t align;
} nw_workspace_need;

NW_INLINE nw_status nw_workspace_init(nw_workspace *ws, void *base, size_t cap, size_t align) {
    nw_workspace w;
    if (!ws) {
        return NW_INVALID_ARGUMENT;
    }
    if (align == 0) {
        align = NW_ALIGN;
    }
    if (!nw_is_pow2_size(align)) {
        return NW_INVALID_ARGUMENT;
    }
    if (cap != 0 && base == NULL) {
        return NW_INVALID_ARGUMENT;
    }
    if (cap == 0 && base != NULL) {
        return NW_INVALID_ARGUMENT;
    }
    w.base = (unsigned char *)base;
    w.cap = cap;
    w.used = 0;
    w.align = align;
    *ws = w;
    return NW_OK;
}

NW_INLINE void nw_workspace_reset(nw_workspace *ws) {
    if (ws) {
        ws->used = 0;
    }
}

NW_INLINE size_t nw_workspace_mark(const nw_workspace *ws) {
    return ws ? ws->used : 0;
}

NW_INLINE nw_status nw_workspace_rewind(nw_workspace *ws, size_t mark) {
    if (!ws) {
        return NW_INVALID_ARGUMENT;
    }
    if (mark > ws->used) {
        return NW_INVALID_ARGUMENT;
    }
    ws->used = mark;
    return NW_OK;
}

/*
 * Accumulate a reservation into a running query. Padding for add_align is
 * included. need_align is raised to the max alignment requested so far.
 */
NW_INLINE nw_status nw_workspace_reserve(size_t *bytes, size_t *need_align,
                                         size_t add_bytes, size_t add_align) {
    size_t aligned;
    size_t total;
    nw_status st;
    if (!bytes || !need_align) {
        return NW_INVALID_ARGUMENT;
    }
    if (add_align == 0) {
        add_align = 1;
    }
    if (!nw_is_pow2_size(add_align)) {
        return NW_INVALID_ARGUMENT;
    }
    if (*need_align == 0) {
        *need_align = 1;
    }
    if (*need_align < add_align) {
        *need_align = add_align;
    }
    st = nw_align_up_size(*bytes, add_align, &aligned);
    if (st != NW_OK) {
        return st;
    }
    st = nw_add_size(aligned, add_bytes, &total);
    if (st != NW_OK) {
        return st;
    }
    *bytes = total;
    return NW_OK;
}

NW_INLINE nw_status nw_workspace_alloc(nw_workspace *ws, size_t bytes, size_t align, void **ptr) {
    size_t aligned;
    size_t next;
    nw_status st;
    if (!ws || !ptr) {
        return NW_INVALID_ARGUMENT;
    }
    if (align == 0) {
        align = ws->align;
    }
    if (!nw_is_pow2_size(align)) {
        return NW_INVALID_ARGUMENT;
    }
    if (bytes == 0) {
        *ptr = NULL;
        return NW_OK;
    }
    if (ws->base == NULL) {
        return NW_INSUFFICIENT_WORKSPACE;
    }
    st = nw_align_up_size(ws->used, align, &aligned);
    if (st != NW_OK) {
        return st;
    }
    st = nw_add_size(aligned, bytes, &next);
    if (st != NW_OK) {
        return st;
    }
    if (next > ws->cap) {
        return NW_INSUFFICIENT_WORKSPACE;
    }
    *ptr = ws->base + aligned;
    ws->used = next;
    return NW_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_WORKSPACE_H */
