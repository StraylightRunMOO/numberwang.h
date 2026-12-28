/*
 * numberwang - view.h
 * Const and mutable vector/matrix views. Views never free memory.
 * https://github.com/StraylightRunMOO/numberwang.h
 *
 * License: MIT
 */

#ifndef NUMBERWANG_VIEW_H
#define NUMBERWANG_VIEW_H

#include "core.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NW_SCALAR float
#define NW_SFX f32
#include "detail/view_gen.h"

#define NW_SCALAR double
#define NW_SFX f64
#include "detail/view_gen.h"

#define NW_SCALAR nw_c32
#define NW_SFX c32
#include "detail/view_gen.h"

#define NW_SCALAR nw_c64
#define NW_SFX c64
#include "detail/view_gen.h"

#define NW_SCALAR nw_f16
#define NW_SFX f16
#include "detail/view_gen.h"

#define NW_SCALAR nw_bf16
#define NW_SFX bf16
#include "detail/view_gen.h"

#define NW_SCALAR nw_i8
#define NW_SFX i8
#include "detail/view_gen.h"

#define NW_SCALAR nw_u8
#define NW_SFX u8
#include "detail/view_gen.h"

#ifdef __cplusplus
}
#endif

#endif /* NUMBERWANG_VIEW_H */
